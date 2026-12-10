"""
instruments.py - instrument drivers for the Team 5 bench, built on benchlib.Inst.

    Supply    Keysight E36441A    VDD on output 1, ADC test input on output 2
    Generator Keysight 33510B     CH1 = ADC_CLK, CH2 = PWM_CLK
    Scope     MSO-X 4024G         measurements with statistics, screenshots, raw waveforms
    DMM       Keysight 34461A     DC volts
    Eload     Keysight EL34143A   kept OFF in session 1

open_bench(sim=False) returns the drivers using the addresses in config/bench.json.
With sim=True no hardware is touched: every query gets a plausible canned
reply, so a script can be checked end to end ("dry run").
"""

import json
import random
import re
import struct
import time
from pathlib import Path

import benchlib as bl

# ---------------------------------------------------------------------------
# Simulator for dry runs
# ---------------------------------------------------------------------------
class _SimRes:
    def __init__(self, address):
        self.address = address
        self.timeout = 3000
        self.read_termination = "\n"
        self.write_termination = "\n"
        self._last = None

    def query(self, cmd):
        return _sim_reply(cmd) + "\n"

    def write(self, cmd):
        self._last = cmd
        m = re.match(r"\s*VOLT\s+([-+0-9.eE]+)\s*,\s*\(@(\d+)\)", cmd, re.I)
        if m:
            _SIM_V[m.group(2)] = float(m.group(1))

    def read_raw(self):
        if self._last and self._last.upper().startswith(":DISP"):
            body = b"\x89PNG\r\n\x1a\n" + b"\0" * 64
        else:  # 1000 WORD points of a square wave
            body = b"".join(struct.pack("<H", 50000 if (i // 40) % 2 else 10000) for i in range(1000))
        n = str(len(body))
        return b"#" + str(len(n)).encode() + n.encode() + body + b"\n"

    def clear(self):
        pass

    def control_ren(self, mode):
        pass

    def close(self):
        pass


_SIM_V = {}  # simulated supply set voltages by channel


def _sim_reply(cmd):
    c = cmd.strip().upper()
    ch = re.search(r"\(@(\d+)\)", c)
    ch = ch.group(1) if ch else "1"
    if c.startswith("MEAS:VOLT?") and ch != "1":
        return f"{_SIM_V.get(ch, 0.0) + random.uniform(-1e-3, 1e-3):.5f}"
    if c.startswith("MEAS:CURR?") and ch != "1":
        return f"{random.uniform(0, 2e-5):.6f}"
    if c == "*IDN?":
        return "SIMULATED,SIM,0,0"
    if "ERR?" in c:
        return '+0,"No error"'
    if c.startswith("MEAS:VOLT?"):
        return f"{1.4 + random.uniform(-1e-3, 1e-3):.5f}"
    if c.startswith("MEAS:CURR?"):
        return f"{0.012 + random.uniform(-1e-4, 1e-4):.6f}"
    if c.startswith("READ?"):
        return f"{1.3995 + random.uniform(-1e-4, 1e-4):.6f}"
    if c.startswith(":MEAS") and "RES" in c:
        d = random.uniform(20, 80)
        lo = 100 - d - 0.4
        return (f"Duty cycle(2),{lo:.3f},{lo-0.1:.3f},{lo+0.1:.3f},{lo:.3f},0.05,250,"
                f"Frequency(1),3.906E+04,3.906E+04,3.906E+04,3.906E+04,1.0,250,"
                f"Duty cycle(1),{d:.3f},{d-0.1:.3f},{d+0.1:.3f},{d:.3f},0.05,250")
    if c.startswith(":RST"):
        return "STOP"
    if c.startswith(":WAV") and "PRE" in c:
        return "1,0,1000,1,1.0E-08,-5.0E-06,0,2.5E-05,0,32768"
    if c == "*OPC?":
        return "1"
    return "0"


class _SimRM:
    visalib = "simulated (dry run)"

    def list_resources(self, q="?*"):
        return ()

    def open_resource(self, address):
        return _SimRes(address)

    def close(self):
        pass


# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------
class BenchError(RuntimeError):
    pass


class _Driver:
    role = "instrument"

    def __init__(self, rm, address, timeout_ms=5000):
        self.inst = bl.Inst(rm, address, timeout_ms=timeout_ms)
        self.address = address
        self.idn = self.inst.identify() or "?"

    def w(self, cmd):
        self.inst.write(cmd)

    def q(self, cmd, timeout_ms=None):
        return self.inst.q(cmd, timeout_ms=timeout_ms)

    def check(self, what):
        """Raise if the instrument reported an error for the last commands."""
        errs = self.inst.error_queue()
        if errs:
            raise BenchError(f"{self.role} error after {what}: {errs}")

    def block(self, cmd, timeout_ms=60000):
        """Send a query that returns an IEEE 488.2 definite-length block; return the bytes."""
        res = self.inst.res
        old = res.timeout
        res.timeout = timeout_ms
        try:
            res.write(cmd)
            raw = res.read_raw()
        finally:
            res.timeout = old
        if not raw.startswith(b"#"):
            raise BenchError(f"{self.role}: no block reply to {cmd}")
        nd = int(raw[1:2])
        n = int(raw[2:2 + nd])
        body = raw[2 + nd:2 + nd + n]
        while len(body) < n:  # some interfaces split long transfers
            more = res.read_raw()
            body += more
        return body[:n]

    def local(self):
        self.inst.to_local()

    def close(self):
        self.inst.close()


# ---------------------------------------------------------------------------
class Supply(_Driver):
    role = "supply"

    def setup(self, ch, volts, ilimit, ovp):
        s = f"(@{ch})"
        self.w(f"OUTP OFF,{s}")
        self.w(f"VOLT:PROT {ovp},{s}")
        self.w(f"CURR {ilimit},{s}")
        self.w(f"CURR:PROT:STAT ON,{s}")
        self.w(f"VOLT {volts},{s}")
        self.check(f"setting output {ch}")

    def set_volts(self, ch, volts):
        self.w(f"VOLT {volts},(@{ch})")

    def on(self, ch):
        self.w(f"OUTP ON,(@{ch})")

    def off(self, ch):
        self.w(f"OUTP OFF,(@{ch})")

    def read(self, ch):
        return (bl.num(self.q(f"MEAS:VOLT? (@{ch})")), bl.num(self.q(f"MEAS:CURR? (@{ch})")))


class Generator(_Driver):
    role = "generator"

    def setup_clock(self, ch, freq, high, low=0.0):
        """Square clock into a 50-ohm termination; output left OFF."""
        self.w(f"OUTP{ch} OFF")
        self.w(f"OUTP{ch}:LOAD 50")
        self.w(f"SOUR{ch}:FUNC SQU")
        self.w(f"SOUR{ch}:FUNC:SQU:DCYC 50")
        self.w(f"SOUR{ch}:FREQ {freq}")
        self.w(f"SOUR{ch}:VOLT:LOW {low}")
        self.w(f"SOUR{ch}:VOLT:HIGH {high}")
        self.check(f"setting CH{ch}")
        hi = bl.num(self.q(f"SOUR{ch}:VOLT:HIGH?"))
        if hi is None or hi > high + 0.02:
            raise BenchError(f"generator CH{ch} high level reads {hi} V, expected {high} V")

    def set_freq(self, ch, freq):
        self.w(f"SOUR{ch}:FREQ {freq}")
        self.check(f"setting CH{ch} frequency")

    def on(self, ch):
        self.w(f"OUTP{ch} ON")

    def off(self, ch):
        self.w(f"OUTP{ch} OFF")


class DMM(_Driver):
    role = "dmm"

    def setup_dcv(self, rng=10, nplc=10):
        self.w(f"CONF:VOLT:DC {rng}")
        self.w(f"VOLT:DC:NPLC {nplc}")
        self.w("VOLT:DC:IMP:AUTO ON")
        self.check("DC volts setup")

    def read(self):
        return bl.num(self.q("READ?", timeout_ms=10000))


class Eload(_Driver):
    role = "eload"

    def off(self):
        self.w("INP OFF")


class Scope(_Driver):
    role = "scope"

    def channel(self, ch, label, v_div=0.5, offset=0.7, coupling="DC", probe=10, bwl=False, on=True):
        p = f":CHANnel{ch}"
        self.w(f"{p}:DISPlay {1 if on else 0}")
        if not on:
            return
        self.w(f"{p}:PROBe {probe}")
        self.w(f"{p}:IMPedance ONEMeg")
        self.w(f"{p}:COUPling {coupling}")
        self.w(f"{p}:SCALe {v_div}")
        self.w(f"{p}:OFFSet {offset}")
        self.w(f"{p}:BWLimit {1 if bwl else 0}")
        self.w(f'{p}:LABel "{label[:10]}"')
        self.w(":DISPlay:LABel 1")

    def high_res(self):
        """High-resolution acquisition (averages adjacent samples: less noise, more bits)."""
        self.w(":ACQuire:TYPE HRESolution")
        self.check("setting high-resolution mode")

    def timebase(self, s_div, position=0.0):
        self.w(f":TIMebase:SCALe {s_div}")
        self.w(f":TIMebase:POSition {position}")

    def trigger(self, ch, level=0.7, slope="POSitive", sweep="AUTO"):
        self.w(":TRIGger:MODE EDGE")
        self.w(f":TRIGger:EDGE:SOURce CHANnel{ch}")
        self.w(f":TRIGger:EDGE:LEVel {level}")
        self.w(f":TRIGger:EDGE:SLOPe {slope}")
        self.w(f":TRIGger:SWEep {sweep}")

    def run(self):
        self.w(":RUN")

    # -- measurements with statistics --------------------------------------
    def setup_meas(self, ch=1, ch2=None):
        self.w(":MEASure:CLEar")
        self.w(":MEASure:STATistics ON")
        self.w(f":MEASure:DUTYcycle CHANnel{ch}")
        self.w(f":MEASure:FREQuency CHANnel{ch}")
        if ch2:
            self.w(f":MEASure:DUTYcycle CHANnel{ch2}")
        self.check("measurement setup")

    def stats(self, n_min=100, timeout=30.0):
        """Reset statistics, wait for n_min measurements, return
        {name: (mean, std, count)}: duty (%, first channel), dutyN (%, channel N), freq (Hz)."""
        self.w(":MEASure:STATistics:RESet")
        t0 = time.time()
        out = {}
        while time.time() - t0 < timeout:
            time.sleep(0.5)
            out = self._parse(self.q(":MEASure:RESults?", timeout_ms=5000))
            counts = [v[2] for v in out.values() if v[2] is not None]
            if counts and min(counts) >= n_min:
                break
        return out

    @staticmethod
    def _parse(reply):
        def isnum(t):
            try:
                float(t)
                return True
            except ValueError:
                return False
        out = {}
        if not reply:
            return out
        toks = [t.strip() for t in reply.split(",")]
        i = 0
        while i < len(toks):
            label = toks[i]
            j = i + 1
            vals = []
            while j < len(toks) and isnum(toks[j]):
                vals.append(bl.num(toks[j]))  # 9.9E+37 (no valid result) -> None
                j += 1
            low = label.lower()
            m = re.search(r"\((\d)\)", label)
            chn = m.group(1) if m else "1"
            key = ("duty" if "duty" in low else "freq" if "freq" in low
                   else "vavg" if ("aver" in low or "avg" in low) else low)
            if key in ("duty", "freq", "vavg") and chn != "1":
                key += chn
            if len(vals) >= 6:  # current, min, max, mean, std dev, count
                out[key] = (vals[3], vals[4], int(vals[5]) if vals[5] is not None else None)
            elif vals:
                out[key] = (vals[0], None, None)
            i = j if j > i + 1 else i + 1
        return out

    # -- captures -------------------------------------------------------------
    def screenshot(self, path):
        self.w(":HARDcopy:INKSaver OFF")
        Path(path).write_bytes(self.block(":DISPlay:DATA? PNG,COLor", timeout_ms=30000))

    def save_waveforms(self, channels, prefix):
        """After an acquisition has stopped: save each channel as raw WORD data
        (<prefix>_CHn.bin) plus its preamble (<prefix>_CHn.json)."""
        self.w(":WAVeform:POINts:MODE RAW")
        self.w(":WAVeform:FORMat WORD")
        self.w(":WAVeform:BYTeorder LSBFirst")
        self.w(":WAVeform:UNSigned 1")
        for ch in channels:
            self.w(f":WAVeform:SOURce CHANnel{ch}")
            self.w(":WAVeform:POINts MAX")
            pre = self.q(":WAVeform:PREamble?")
            data = self.block(":WAVeform:DATA?", timeout_ms=120000)
            Path(f"{prefix}_CH{ch}.bin").write_bytes(data)
            f = [bl.num(x) for x in (pre or "").split(",")]
            meta = {"preamble_raw": pre, "points": len(data) // 2}
            if len(f) >= 10:
                meta.update({"x_increment": f[4], "x_origin": f[5], "x_reference": f[6],
                             "y_increment": f[7], "y_origin": f[8], "y_reference": f[9]})
            Path(f"{prefix}_CH{ch}.json").write_text(json.dumps(meta, indent=1))

    def digitize(self, channels, timeout=30.0):
        """Single acquisition of the given channels (blocks until done)."""
        self.w(":DIGitize " + ",".join(f"CHANnel{c}" for c in channels))
        self.q("*OPC?", timeout_ms=int(timeout * 1000))

    def arm_single(self):
        self.w(":SINGle")

    def wait_stopped(self, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = (self.q(":RSTate?") or "").upper()
            if st.startswith("STOP"):
                return True
            time.sleep(0.25)
        return False


# ---------------------------------------------------------------------------
def open_bench(roles=("supply", "generator", "scope", "dmm", "eload"), sim=False, use_py=False):
    cfg = bl.load_config()
    rm = _SimRM() if sim else bl.open_rm(use_py)
    cls = {"supply": Supply, "generator": Generator, "scope": Scope, "dmm": DMM, "eload": Eload}
    bench = {}
    for role in roles:
        entry = cfg.get(role)
        addr = entry.get("address") if isinstance(entry, dict) else entry
        if not addr and not sim:
            raise BenchError(f"No address for {role} in config/bench.json. Run bench_survey.py first.")
        drv = cls[role](rm, addr or f"SIM::{role}")
        if not sim and drv.idn == "?":
            raise BenchError(f"{role} at {addr} did not answer *IDN?. Is it on and connected?")
        bench[role] = drv
    return rm, bench
