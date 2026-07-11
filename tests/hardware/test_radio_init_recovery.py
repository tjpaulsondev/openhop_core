"""
Warm-restart recovery tests for the SX1262 init path.

Reproduces the field failure where a repeater restart leaves the SX1262
un-initializable ("Something wrong, can't set to standby mode") until the
board is physically power-cycled.

Root cause chain (all modeled by FakeSX1262Chip below, per DS_SX1261-2):
  - Shutdown puts the chip in (cold) SLEEP; in sleep the BUSY line is held
    HIGH and the chip only wakes on a falling edge of NSS (§9.3 / §8.2.2).
  - Every SPI command in the driver is gated behind busyCheck(), so a
    sleeping chip can never receive the very command that would wake it.
  - The SX126x is also known to refuse the first command(s) right after a
    reset - RadioLib retries SetStandby for up to 1 s for exactly this
    reason (SX126x::begin / standby(wakeup=true)).

The fix mirrors RadioLib/meshtasticd: standby() first sends a NOP transfer
that bypasses the busy gate (NSS wake), the hardware reset failure is loud
instead of silent, and the init path retries standby until a deadline.

These tests drive the REAL SX126x driver and SX1262Radio wrapper against a
behavioral chip model injected through the module's set_gpio_manager() /
set_spi_transport() seams - nothing under test is mocked.
"""

import logging
import sys
import time

import pytest

from openhop_core.hardware.lora.LoRaRF.SX126x import SX126x
from openhop_core.hardware.sx1262_wrapper import SX1262Radio

# The LoRaRF package __init__ rebinds the submodule name to the class, so an
# `import ... as` would resolve to the class - fetch the module itself.
sx_module = sys.modules["openhop_core.hardware.lora.LoRaRF.SX126x"]

RESET_PIN = 18
BUSY_PIN = 20

# Fast busy timeout (ms) so wedged-chip paths fail in milliseconds, not the
# 5 s production default.
FAST_BUSY_TIMEOUT_MS = 20


# ---------------------------------------------------------------------------
# Behavioral chip model + fake GPIO / SPI wiring
# ---------------------------------------------------------------------------


class FakeSX1262Chip:
    """Minimal behavioral model of an SX1262 for init-path testing."""

    def __init__(self, asleep=False, refuse_first_standby=0, dead=False):
        self.mode = "SLEEP" if asleep else "STDBY_RC"
        self.refuse_remaining = refuse_first_standby
        self.refusing_busy = False  # BUSY latched high after a refused command
        self.dead = dead  # BUSY stuck high forever, ignores everything
        self.opcodes = []  # opcodes the chip actually accepted
        self.nss_wakes = 0
        self.reset_pulses = 0
        self._nrst_level = True

    @property
    def busy(self) -> bool:
        if self.dead:
            return True
        return self.mode == "SLEEP" or self.refusing_busy

    def nss_falling_edge(self):
        """Falling edge on NSS wakes a sleeping chip (DS §9.3)."""
        if self.dead:
            return
        if self.mode == "SLEEP":
            self.mode = "STDBY_RC"
            self.nss_wakes += 1
        # A fresh NSS transaction re-engages the command interface.
        self.refusing_busy = False

    def nrst_write(self, level: bool):
        """NRST low -> high pulse resets the chip into STDBY_RC."""
        if not self._nrst_level and level and not self.dead:
            self.mode = "STDBY_RC"
            self.refusing_busy = False
            self.reset_pulses += 1
        self._nrst_level = level

    def spi_transfer(self, buf):
        was_asleep = self.mode == "SLEEP"
        self.nss_falling_edge()
        if self.dead or was_asleep:
            # A sleeping chip is woken by the edge but misses the command
            # carried in the waking transfer.
            return [0] * len(buf)
        opcode = buf[0]
        self.opcodes.append(opcode)
        if opcode == 0x80:  # SetStandby
            if self.refuse_remaining > 0:
                self.refuse_remaining -= 1
                self.refusing_busy = True
            else:
                self.mode = "STDBY_RC" if buf[1] == 0x00 else "STDBY_XOSC"
        elif opcode == 0xC0:  # GetStatus
            status = {"STDBY_RC": 0x20, "STDBY_XOSC": 0x30}.get(self.mode, 0x00)
            return [0x00, status] + [0x00] * (len(buf) - 2)
        return [0] * len(buf)


class _FakeOutputPin:
    def __init__(self, chip, pin):
        self._chip = chip
        self._pin = pin

    def write(self, level: bool):
        if self._pin == RESET_PIN:
            self._chip.nrst_write(level)


class _FakeInputPin:
    def __init__(self, chip, pin):
        self._chip = chip
        self._pin = pin

    def read(self) -> bool:
        if self._pin == BUSY_PIN:
            return self._chip.busy
        return False


class FakeGPIOManager:
    """Duck-typed stand-in for GPIOPinManager (only what SX126x.py touches)."""

    def __init__(self, chip, unclaimable=()):
        self._chip = chip
        self._unclaimable = set(unclaimable)
        self._pins = {}

    def setup_output_pin(self, pin, initial_value=True) -> bool:
        if pin in self._unclaimable:
            return False
        self._pins[pin] = _FakeOutputPin(self._chip, pin)
        return True

    def setup_input_pin(self, pin) -> bool:
        if pin in self._unclaimable:
            return False
        self._pins[pin] = _FakeInputPin(self._chip, pin)
        return True

    def cleanup_all(self):
        self._pins.clear()


class FakeSPI:
    """Duck-typed spidev/transport: every xfer2 begins with an NSS falling edge."""

    def __init__(self, chip):
        self._chip = chip

    def open(self, bus, cs):
        pass

    def close(self):
        pass

    def xfer2(self, buf):
        return self._chip.spi_transfer(list(buf))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_module_globals():
    """Save/restore SX126x module-level spi + gpio manager and the wrapper singleton."""
    saved_spi = sx_module.spi
    saved_gpio = sx_module._gpio_manager
    saved_instance = SX1262Radio._active_instance
    SX1262Radio._active_instance = None
    yield
    sx_module.spi = saved_spi
    sx_module._gpio_manager = saved_gpio
    SX1262Radio._active_instance = saved_instance


def _wire_driver(chip, unclaimable=()):
    """Wire a real SX126x driver instance to the fake chip."""
    gpio = FakeGPIOManager(chip, unclaimable=unclaimable)
    sx_module.set_gpio_manager(gpio)
    sx_module.set_spi_transport(FakeSPI(chip))
    lora = SX126x()
    lora._reset = RESET_PIN
    lora._busy = BUSY_PIN
    lora._busyTimeout = FAST_BUSY_TIMEOUT_MS
    return lora


def _wire_wrapper(chip, unclaimable=()):
    """Real SX1262Radio wrapper + real SX126x driver against the fake chip."""
    lora = _wire_driver(chip, unclaimable=unclaimable)
    radio = SX1262Radio(radio_timing_delay=0.0)
    radio.lora = lora
    return radio


# ---------------------------------------------------------------------------
# Driver-level: NSS wake + loud failures
# ---------------------------------------------------------------------------


class TestDriverWakeAndVisibility:
    def test_standby_wakes_sleeping_chip_via_nss_edge(self):
        """standby() must recover a chip left in sleep (BUSY held high).

        Mirrors RadioLib SX126x::standby(), which always precedes SetStandby
        with a busy-bypass NOP transfer so the NSS falling edge wakes the chip.
        """
        chip = FakeSX1262Chip(asleep=True)
        lora = _wire_driver(chip)

        lora.standby(lora.STANDBY_RC)

        assert chip.mode == "STDBY_RC"
        assert chip.nss_wakes >= 1
        # The SetStandby command itself must have been accepted post-wake.
        assert 0x80 in chip.opcodes

    def test_reset_returns_false_and_warns_when_reset_pin_unavailable(self, caplog):
        """A skipped hardware reset must be loud, not silently 'successful'."""
        chip = FakeSX1262Chip()
        lora = _wire_driver(chip, unclaimable={RESET_PIN})

        with caplog.at_level(logging.WARNING):
            result = lora.reset()

        assert result is False
        assert any("reset" in r.message.lower() for r in caplog.records)
        assert chip.reset_pulses == 0

    def test_write_bytes_warns_when_command_dropped(self, caplog):
        """Silently swallowing SPI commands hid this bug for months - log it."""
        chip = FakeSX1262Chip(dead=True)
        lora = _wire_driver(chip)

        with caplog.at_level(logging.WARNING):
            lora.setStandby(lora.STANDBY_RC)

        assert 0x80 not in chip.opcodes  # command was indeed dropped
        assert any(
            "busy" in r.message.lower() and "0x80" in r.message.lower() for r in caplog.records
        )

    def test_get_status_returns_invalid_mode_instead_of_raising_when_busy(self):
        """getStatus()/getMode() on a wedged chip must not raise IndexError."""
        chip = FakeSX1262Chip(dead=True)
        lora = _wire_driver(chip)

        assert lora.getMode() != lora.STATUS_MODE_STDBY_RC  # and no exception


# ---------------------------------------------------------------------------
# Wrapper-level: _basic_radio_setup recovery behavior
# ---------------------------------------------------------------------------


class TestBasicRadioSetupRecovery:
    def test_normal_chip_initializes(self):
        """Regression guard: the happy path keeps working."""
        chip = FakeSX1262Chip()
        radio = _wire_wrapper(chip)

        assert radio._basic_radio_setup(use_busy_check=True) is True
        assert chip.mode == "STDBY_RC"
        assert 0x8A in chip.opcodes  # SetPacketType(LORA) reached

    def test_recovers_chip_left_in_sleep_when_reset_pin_unavailable(self):
        """The exact field wedge: chip asleep + NRST not togglable.

        Old code: reset() silently no-ops, SetStandby is busy-gated and
        dropped, init fails until physical power cycle. New code: the NSS
        wake in standby() recovers the chip without NRST.
        """
        chip = FakeSX1262Chip(asleep=True)
        radio = _wire_wrapper(chip, unclaimable={RESET_PIN})

        assert radio._basic_radio_setup(use_busy_check=True) is True
        assert chip.mode == "STDBY_RC"
        assert chip.nss_wakes >= 1

    def test_ineffective_reset_logs_actionable_diagnosis(self, caplog):
        """When the NRST pulse has no observable effect (field-diagnosed on a
        MeshAdv hat with a dead NRST trace), the warning must say the reset
        was ineffective and point at the wiring - not just that init is
        retrying."""
        chip = FakeSX1262Chip(asleep=True)
        radio = _wire_wrapper(chip, unclaimable={RESET_PIN})

        with caplog.at_level(logging.WARNING):
            assert radio._basic_radio_setup(use_busy_check=True) is True

        wrapper_warnings = [
            r.message for r in caplog.records if "SX1262" in r.name or "sx1262" in r.name
        ]
        assert any(
            "ineffective" in m.lower() and "wiring" in m.lower() for m in wrapper_warnings
        ), f"expected NRST-wiring diagnosis in warnings, got: {wrapper_warnings}"

    def test_retries_standby_when_chip_refuses_first_commands(self):
        """RadioLib: 'SX126x often refuses the first few commands after
        reset' - a single-shot SetStandby is not enough."""
        chip = FakeSX1262Chip(refuse_first_standby=2)
        radio = _wire_wrapper(chip)

        assert radio._basic_radio_setup(use_busy_check=True) is True
        assert chip.mode == "STDBY_RC"

    def test_retries_standby_getmode_verification_path(self):
        """Same retry behavior on the getMode() verification path
        (use_busy_check=False, non-Waveshare boards)."""
        chip = FakeSX1262Chip(refuse_first_standby=2)
        radio = _wire_wrapper(chip)

        assert radio._basic_radio_setup(use_busy_check=False) is True
        assert chip.mode == "STDBY_RC"

    def test_dead_chip_fails_cleanly_and_bounded(self):
        """A truly dead chip (BUSY stuck high) must fail with False - no
        exception - within the retry deadline + busy timeouts."""
        chip = FakeSX1262Chip(dead=True)
        radio = _wire_wrapper(chip)

        start = time.monotonic()
        assert radio._basic_radio_setup(use_busy_check=False) is False
        # 1 s retry deadline + a handful of fast busy timeouts; generous margin.
        assert time.monotonic() - start < 5.0

    def test_dead_chip_bounded_with_production_busy_timeout(self):
        """The retry deadline must be authoritative even with the driver's
        production 5 s busy timeout.

        Without clamping, every standby attempt blocks ~5 s in _writeBytes'
        busyCheck plus ~5 s in the verification busyCheck before the deadline
        is ever consulted (~10-15 s total). Init must bound each busy wait so
        a dead chip fails within the reset wait + one retry iteration.
        """
        chip = FakeSX1262Chip(dead=True)
        radio = _wire_wrapper(chip)
        radio.lora._busyTimeout = 5000  # production default, not the test-fast value

        start = time.monotonic()
        assert radio._basic_radio_setup(use_busy_check=True) is False
        elapsed = time.monotonic() - start
        # reset wait (<=1 s) + setStandby busy gate (<=1 s) + verify (<=1 s)
        # + deadline bookkeeping; anything near 10 s means the clamp is gone.
        assert elapsed < 4.5

        # The clamp must not leak: runtime commands keep the production timeout.
        assert radio.lora._busyTimeout == 5000
