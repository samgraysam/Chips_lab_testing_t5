"""
benchlib.py - shared helpers for the Team 5 buck-converter bench scripts.

Every test script imports this module for:
  * opening the VISA resource manager (Keysight IO Libraries by default),
  * a small instrument wrapper whose queries never crash a run: if an
    instrument doesn't understand a command, the query returns None and the
    instrument's error state is cleared,
  * reading and writing config/bench.json, which maps each bench role
    (supply, eload, scope, dmm, generator) to its VISA address,
  * the chip/board constants the analysis uses.

Nothing in this file turns an output on or changes a setpoint. Scripts that
do that call Inst.write() explicitly.
"""

import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO / "config" / "bench.json"
DATA_DIR = REPO / "data"

# ---------------------------------------------------------------------------
# Chip and board constants (from the CDR and the test-board schematic)
# ---------------------------------------------------------------------------
VDD_NOMINAL = 1.4          # V, bench VDD for switches + logic (on-chip LDO is a short)
L_HENRY = 2.2e-6           # power inductor
PWM_COUNTER_STEPS = 512    # 9-bit DPWM counter: fsw = PWM_CLK / 512
ADC_CLKS_PER_CONV = 22     # SAR conversion length in ADC_CLK cycles (PI update = ADC_CLK / 22)
ADC_BITS = 8               # code = floor(V * 256 / VDD)

# ---------------------------------------------------------------------------
# PyVISA import / resource manager
# ---------------------------------------------------------------------------
try:
    import pyvisa
    from pyvisa.errors import VisaIOError
except ImportError:  # pragma: no cover - reported to the user at runtime
    pyvisa = None

    class VisaIOError(Exception):
        abbreviation = "VISA_ERROR"


def open_rm(use_py_backend=False):
    """Return a pyvisa ResourceManager, or exit with an explanation."""
    if pyvisa is None:
        sys.exit("PyVISA is not installed. Run:  pip install pyvisa")
    try:
        return pyvisa.ResourceManager("@py" if use_py_backend else "")
    except (OSError, ValueError) as e:
        sys.exit(
            f"Could not load a VISA library: {e}\n"
            "-> Install Keysight IO Libraries Suite, or run with --py after "
            "'pip install pyvisa-py'. 'pyvisa-info' shows details."
        )


# ---------------------------------------------------------------------------
# Instrument classification from *IDN?
# ---------------------------------------------------------------------------
# (role, regex on the model string with '-' and spaces removed, upper case)
_ROLE_PATTERNS = [
    ("dmm",       r"^(EDU)?344\d\d|^3458|^DAQ97|^3497\d|^DMM\d|^DM30"),
    ("scope",     r"^(DSO|MSO)X?\d|^EDUX\d|^(MXR|EXR|UXR)\d|^(DPO|MDO|TBS|TDS)\d|^DS\d|^DHO\d"),
    ("supply",    r"^(EDU)?E?36\d\d|^E36\d|^N67\d\d|^N57\d\d|^N69\d\d|^N89\d\d|^DP\d|^223\d|^9130"),
    ("smu",       r"^B29\d\d"),
    ("eload",     r"^EL3\d|^N33\d\d|^N679\d|^606\d|^DL30|^85\d\d"),
    ("generator", r"^(EDU)?33[2356]\d\d|^3325|^811[56]\d|^DG\d|^AFG\d|^M9\d"),
]

# Output/channel counts we know; others are probed.
_SUPPLY_CHANNELS = {
    "E36441A": 4, "E36311A": 3, "E36312A": 3, "E36313A": 3, "EDU36311A": 3,
    "E3631A": 3, "E3646A": 2, "E3647A": 2, "E3648A": 2, "E3649A": 2,
    "E36234A": 2,
}


def parse_idn(idn):
    """Split a *IDN? reply into manufacturer, model, serial, firmware."""
    parts = [p.strip() for p in (idn or "").split(",")]
    parts += [""] * (4 - len(parts))
    return {"manufacturer": parts[0], "model": parts[1],
            "serial": parts[2], "firmware": parts[3]}


def classify(model):
    """Return the bench role for a model string, or 'unknown'."""
    m = re.sub(r"[\s\-]", "", (model or "").upper())
    for role, pattern in _ROLE_PATTERNS:
        if re.search(pattern, m):
            return role
    return "unknown"


def known_supply_channels(model):
    return _SUPPLY_CHANNELS.get(re.sub(r"[\s\-]", "", (model or "").upper()))


def trailing_digit_count(model, default):
    """InfiniiVision scopes and 33500/33600 generators encode the channel
    count in the last digit of the model number (MSOX4024G -> 4,
    33522B -> 2)."""
    m = re.search(r"(\d+)[A-Z]*$", re.sub(r"[\s\-]", "", (model or "").upper()))
    if not m:
        return default
    n = int(m.group(1)[-1])
    return n if 1 <= n <= 8 else default


# ---------------------------------------------------------------------------
# Number helpers
# ---------------------------------------------------------------------------
INVALID = 9.0e37  # Keysight "no valid result" value (9.9E+37)


def num(s):
    """Float from an instrument reply (first field), or None."""
    if s is None:
        return None
    s = s.strip().strip('"').split(",")[0]
    try:
        v = float(s)
    except ValueError:
        return None
    return None if abs(v) >= INVALID else v


def onoff(s):
    """'1'/'ON' -> True, '0'/'OFF' -> False, else None."""
    if s is None:
        return None
    s = s.strip().upper()
    if s in ("1", "ON", "+1"):
        return True
    if s in ("0", "OFF", "+0"):
        return False
    return None


def load_str(raw):
    """Generator output-load setting -> '50 ohm', 'High-Z', other value, or None."""
    if raw is None:
        return None
    r = raw.strip().upper()
    if r.startswith(("FIFT", "50")) or r in ("+5.0E+01", "5.0E+01", "+5.000000E+01"):
        return "50 ohm"
    if r.startswith(("ONEM", "INF")) or "E+37" in r:
        return "High-Z"
    v = num(raw)
    if v is not None and abs(v - 50) < 0.5:
        return "50 ohm"
    return raw.strip()


def eng(v, unit="", digits=4):
    """Format 1.234e6 -> '1.234 M<unit>'."""
    if v is None:
        return "?"
    if v == 0:
        return f"0 {unit}".strip()
    for factor, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""),
                           (1e-3, "m"), (1e-6, "u"), (1e-9, "n")):
        if abs(v) >= factor:
            return f"{v / factor:.{digits}g} {prefix}{unit}".strip()
    return f"{v:.3g} {unit}".strip()


# ---------------------------------------------------------------------------
# Instrument wrapper
# ---------------------------------------------------------------------------
class Inst:
    """Thin wrapper around a pyvisa resource.

    q(cmd)  -> stripped reply, or None if the instrument did not answer
               (usually an unsupported command). The instrument is cleared
               and *CLS is sent so the next query starts clean.
    write() -> sends a command (only used by scripts that change settings).
    Every command and reply is kept in self.log for the run's JSON file.
    """

    def __init__(self, rm, address, timeout_ms=3000):
        self.address = address
        self.log = []
        self.res = rm.open_resource(address)
        self.res.timeout = timeout_ms
        try:
            self.res.read_termination = "\n"
            self.res.write_termination = "\n"
        except Exception:  # noqa: BLE001 - some resource types lack these
            pass
        self.idn = None

    # -- basic I/O ---------------------------------------------------------
    def q(self, cmd, timeout_ms=None):
        old = self.res.timeout
        if timeout_ms:
            self.res.timeout = timeout_ms
        try:
            reply = self.res.query(cmd).strip()
            self.log.append([cmd, reply])
            return reply
        except VisaIOError as e:
            self.log.append([cmd, f"<no reply: {getattr(e, 'abbreviation', e)}>"])
            self._recover()
            return None
        except Exception as e:  # noqa: BLE001 - decode errors etc.
            self.log.append([cmd, f"<error: {e}>"])
            self._recover()
            return None
        finally:
            self.res.timeout = old

    def write(self, cmd):
        self.res.write(cmd)
        self.log.append([cmd, None])

    def _recover(self):
        try:
            self.res.clear()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.res.write("*CLS")
        except Exception:  # noqa: BLE001
            pass

    # -- conveniences --------------------------------------------------------
    def identify(self):
        """*IDN? with a fallback read termination. Returns the reply or None."""
        try:
            self.res.clear()
        except Exception:  # noqa: BLE001
            pass
        reply = self.q("*IDN?")
        if not reply:
            try:
                self.res.read_termination = "\r\n"
            except Exception:  # noqa: BLE001
                pass
            reply = self.q("*IDN?")
        self.idn = reply
        return reply

    def error_queue(self, limit=20):
        """Read and empty the SCPI error queue. Returns a list of non-zero errors."""
        errors = []
        for _ in range(limit):
            e = self.q("SYST:ERR?", timeout_ms=1500)
            if e is None or re.match(r"^[+-]?0\s*,", e) or e.startswith(("+0", "0")):
                break
            errors.append(e)
        return errors

    def to_local(self, scpi_local=False):
        """Give the front panel back to the user."""
        if scpi_local:
            try:
                self.res.write("SYST:LOC")
            except Exception:  # noqa: BLE001
                pass
        try:
            from pyvisa.constants import RENLineOperation
            self.res.control_ren(RENLineOperation.deassert_gtl)
        except Exception:  # noqa: BLE001 - not supported on every interface
            pass

    def close(self):
        try:
            self.res.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# config/bench.json
# ---------------------------------------------------------------------------
ROLES = ("supply", "eload", "scope", "dmm", "generator")


def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_config(cfg):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def run_stamp():
    return time.strftime("%Y%m%d_%H%M%S")
