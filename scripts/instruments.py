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
        self.role = address.split("::", 1)[1] if address.startswith("SIM::") else "?"
        self.timeout = 3000
        self.read_termination = "\n"
        self.write_termination = "\n"
        self._last = None

    def query(self, cmd):
        if _SIM_BUCK["on"]:
            r = _sim_buck_reply(cmd, self.role)
            if r is not None:
                return r + "\n"
        return _sim_reply(cmd) + "\n"

    def write(self, cmd):
        self._last = cmd
        if self.role == "eload":
            m = re.match(r"\s*(?:SOUR\w*:)?CURR\w*\s+([-+0-9.eE]+)\s*$", cmd, re.I)
            if m:
                _SIM_BUCK["iload"] = float(m.group(1))
            if re.match(r"\s*INP\w*\s+(ON|1)\s*$", cmd, re.I):
                _SIM_BUCK["eload_on"] = True
            elif re.match(r"\s*INP\w*\s+(OFF|0)\s*$", cmd, re.I):
                _SIM_BUCK["eload_on"] = False
        if re.match(r"\s*:DIG", cmd, re.I):
            _SIM_DPWM["seed"] = random.random()
        m3 = re.match(r"\s*:WGEN\d?:VOLT\w*:(HIGH|LOW)\s+([-+0-9.eE]+)", cmd, re.I)
        if m3:
            _SIM_DPWM.setdefault("wg_lohi", {})[m3.group(1).upper()] = float(m3.group(2))
        if re.match(r"\s*:WGEN\d?:OUTP\w*\s+(ON|1)\s*$", cmd, re.I):
            d = _SIM_DPWM.get("wg_lohi", {})
            _SIM_DPWM["wgen"] = (d.get("LOW", 0.0), d.get("HIGH", 0.0))
        elif re.match(r"\s*:WGEN\d?:OUTP\w*\s+(OFF|0)\s*$", cmd, re.I):
            _SIM_DPWM["wgen"] = None
        m2 = re.match(r"\s*:WAV\w*:SOUR\w*\s+CHAN\w*(\d)", cmd, re.I)
        if m2:
            _SIM_DPWM["src"] = int(m2.group(1))
        m = re.match(r"\s*VOLT\s+([-+0-9.eE]+)\s*,\s*\(@(\d+)\)", cmd, re.I)
        if m:
            _SIM_V[m.group(2)] = float(m.group(1))

    def read_raw(self):
        if self._last and self._last.upper().startswith(":DISP"):
            body = b"\x89PNG\r\n\x1a\n" + b"\0" * 64
        elif _SIM_BUCK["on"] and self._last and "DATA" in self._last.upper():
            body = _sim_buck_wave(_SIM_DPWM["src"])
        elif _SIM_DPWM["on"] and self._last and "DATA" in self._last.upper():
            body = _sim_dpwm_wave(_SIM_DPWM["src"])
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
# Dry-run model of the chip for Test 2: ADC code from the voltage on supply output 2,
# Kp 64 / setpoint 255, so c = 255 - code; HI on c - 1 counts, LO off c + 2 counts.
_SIM_DPWM = {"on": False, "src": 1, "periods": 50, "spc": 8, "kp": 128, "win": (0.45, 0.80),
             "wgen": None, "swap": False}


def _sim_dpwm_wave(ch):
    """Dry-run chip: ADC codes 0..255 across the input window 'win', Kp / setpoint 255 law,
    HI_PWM on c - 1 counts (2.8 V, bootstrapped), LO_PWM off c + 2 counts. 'swap' puts HI on CH2."""
    import math
    n, spc, kp = _SIM_DPWM["periods"], _SIM_DPWM["spc"], _SIM_DPWM["kp"]
    a, b = _SIM_DPWM["win"]
    if _SIM_DPWM["swap"]:
        ch = 3 - ch
    hi2, hi1, lo = struct.pack("<H", int(2.8 / 5e-5)), struct.pack("<H", int(1.4 / 5e-5)), struct.pack("<H", 0)
    rng = random.Random(_SIM_DPWM.get("seed", 0))   # same seed for both channels of one acquisition
    wg = _SIM_DPWM["wgen"]
    if wg:   # the density triangle seen from a random moment
        ph = rng.random()
        tri = lambda q: 2 * q if q < 0.5 else 2 - 2 * q
        rate = _SIM_DPWM.get("wg_freq", 1597.0) * 25.6e-6
    out = []
    for p in range(n):
        v = wg[0] + (wg[1] - wg[0]) * tri((ph + p * rate) % 1.0) if wg else _SIM_V.get("2", 0.0)
        x = (v - a) / (b - a) * 256
        code = min(max(math.floor(x + rng.gauss(0, 0.25) + 0.3 * math.sin(x / 8)), 0), 255)
        c = min(math.floor(kp * (255 - code) / 64), 511)
        if ch == 1:   # HI_PWM: low 1 count, high c - 1
            on = max(c - 1, 0)
            out.append(lo * (spc * min(c, 1)) + hi2 * (spc * on) + lo * (spc * (512 - min(c, 1) - on)))
        else:         # LO_PWM off c + 2 counts
            off = min(c + 2, 512)
            out.append(lo * (spc * off) + hi1 * (spc * (512 - off)))
    return b"".join(out)


# Dry-run model of the power stage for Test 3: Kp 128 / code 0, so HI_PWM is on 2*SP - 1 counts
# while 'running'; inductor, capacitor bank and switch resistances as on the board.
_SIM_BUCK = {"on": False, "running": False, "sp": 0, "iload": 0.0, "eload_on": False,
             "vdd": 1.40, "L": 44.2e-6, "C": 61e-6, "esr": 0.079, "rhs": 0.35, "rls": 0.22,
             "dcr": 0.12, "pts": 100000, "window": 250e-6}


def _sim_buck_state():
    b = _SIM_BUCK
    on = max(2 * b["sp"] - 1, 0) if b["running"] else 0
    d = on / 512
    fsw = 20e6 / 512
    di = b["vdd"] * d * (1 - d) / (b["L"] * fsw)
    reff = d * b["rhs"] + (1 - d) * b["rls"] + b["dcr"]
    i0 = b["iload"] if b["eload_on"] else 0.0
    vout = d * b["vdd"] - i0 * reff - (3 / 512) * 0.7 * (i0 > di / 2) + (3 / 512) * 0.7 * (i0 < di / 2) * (1 - 2 * i0 / max(di, 1e-9))
    vout = max(vout, 0.0)
    i = i0 if vout > 0.06 else i0 * vout / 0.06     # the e-load cannot sink near 0 V
    loss = (i ** 2 + di ** 2 / 12) * reff + 1.5e-3
    iin = (vout * i + loss) / b["vdd"] + 0.6e-3
    return on, d, di, vout, i, iin


def _sim_buck_reply(cmd, role):
    c = cmd.strip().upper()
    on, d, di, vout, i, iin = _sim_buck_state()
    if role == "supply" and c.startswith("MEAS:CURR?") and "(@1)" in c:
        return f"{iin + random.uniform(-2e-4, 2e-4):.6f}"
    if role == "supply" and c.startswith("MEAS:VOLT?") and "(@1)" in c:
        return f"{_SIM_BUCK['vdd'] - 0.002 * iin + random.uniform(-2e-4, 2e-4):.5f}"
    if role == "dmm" and c.startswith("READ?"):
        return f"{vout + random.uniform(-3e-5, 3e-5):.6f}"
    if role == "eload" and c.startswith("CURR:RANG?"):
        return "6.12"
    if role == "eload" and c.startswith("CURR?"):
        return "0"
    if role == "eload" and c.startswith("MEAS:VOLT"):
        return f"{max(vout - 0.004 * i, 0):.5f}"
    if role == "eload" and c.startswith("MEAS:CURR"):
        return f"{i + random.uniform(-2e-4, 2e-4):.5f}"
    if role == "scope" and c.startswith(":WAV") and "PRE" in c:
        n = _SIM_BUCK["pts"]
        return f"1,0,{n},1,{_SIM_BUCK['window']/n:.6E},0,0,1.0E-04,-2.0,0"
    return None


def _sim_buck_wave(ch):
    import numpy as np
    b = _SIM_BUCK
    on, d, di, vout, i, iin = _sim_buck_state()
    n = b["pts"]
    rng = np.random.default_rng(int(_SIM_DPWM.get("seed", 0) * 1e9))
    t = np.arange(n) * b["window"] / n
    cnt = (t / 50e-9 + rng.uniform(0, 512)) % 512
    hs = (cnt >= 1) & (cnt < 1 + on)
    ls = (cnt >= on + 3) if on else (cnt >= 2)
    ph = cnt / 512                                   # ripple: rises during HS, falls during LS
    tri = np.where(ph < d, ph / max(d, 1e-9), (1 - ph) / max(1 - d, 1e-9)) - 0.5
    il = i + di * tri
    vdd = b["vdd"] - 0.03 * il * hs
    vsw = np.where(hs, vdd - il * b["rhs"], np.where(ls, -il * b["rls"], np.where(il > 0, -0.7, vdd + 0.7)))
    if ch == 1:
        v = np.where(hs, vsw + 1.3, 0.0)
    elif ch == 2:
        v = vsw
    elif ch == 3:
        ic = il - i
        q = np.cumsum(ic) * (b["window"] / n)
        v = b["esr"] * ic + (q - q.mean()) / b["C"]
        v = v - v.mean()
    else:
        v = vdd
    v = v + rng.normal(0, 4e-4, n)
    return np.clip(np.rint((v + 2.0) / 1e-4), 0, 65535).astype("<u2").tobytes()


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
        if _SIM_DPWM["on"] and _SIM_DPWM.get("dmm_on_adc", True):
            return f"{_SIM_V.get('2', 0.0) + random.uniform(-2e-5, 2e-5):.6f}"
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
        if _SIM_DPWM["on"]:
            n = _SIM_DPWM["periods"] * 512 * _SIM_DPWM["spc"]
            return f"1,0,{n},1,{50e-9/_SIM_DPWM['spc']:.6E},0,0,5.0E-05,0,0"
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

    def setup(self, ch, volts, ilimit, ovp, ocp=True):
        """ocp=True: over-current protection turns the output off at the limit.
        ocp=False: the output only limits its current (constant-current mode)."""
        s = f"(@{ch})"
        self.w(f"OUTP OFF,{s}")
        self.w(f"OUTP:PROT:CLE {s}")          # a tripped protection keeps the output off until cleared
        self.w(f"VOLT:PROT {ovp},{s}")
        self.w(f"CURR {ilimit},{s}")
        self.w(f"CURR:PROT:STAT {'ON' if ocp else 'OFF'},{s}")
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

    def tripped(self, ch):
        """Which protection (if any) has turned the output off."""
        out = []
        for name, cmd in (("over-current", f"CURR:PROT:TRIP? (@{ch})"), ("over-voltage", f"VOLT:PROT:TRIP? (@{ch})")):
            r = self.q(cmd)
            if r is not None and bl.num(r):
                out.append(name)
        return out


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

    def _try(self, cmd):
        self.w(cmd)
        return self.inst.error_queue()

    def setup_cc(self, i_max):
        """Constant current on the lowest range that covers i_max; input left OFF.
        Each command is checked on its own, with a fallback, and the failing command is named."""
        self.w("INP OFF")
        self.inst.error_queue()                       # clear anything left from before
        e = self._try("FUNC CURR")
        if e:
            raise BenchError(f"eload: FUNC CURR -> {e}")
        e = self._try(f"CURR:RANG {i_max}")
        if e:
            print(f"  e-load: CURR:RANG {i_max} -> {e}; using CURR:RANG MIN")
            e2 = self._try("CURR:RANG MIN")
            if e2:
                print(f"  e-load: CURR:RANG MIN -> {e2}; leaving the range as it is")
        self.i_min = bl.num(self.q("CURR? MIN")) or 0.0
        e = self._try("CURR MIN")
        if e:
            raise BenchError(f"eload: CURR MIN -> {e}")
        rng = bl.num(self.q("CURR:RANG?"))
        print(f"  e-load: CC mode, range {rng} A, lowest setting {self.i_min} A")
        if rng is not None and rng < i_max:
            raise BenchError(f"eload range {rng} A is below the {i_max} A the test needs")

    def set_current(self, amps):
        e = self._try(f"CURR {max(amps, getattr(self, 'i_min', 0.0))}")
        if e:
            raise BenchError(f"eload: CURR {amps} -> {e}")

    def on(self):
        self.w("INP ON")

    def read(self):
        return bl.num(self.q("MEAS:VOLT?")), bl.num(self.q("MEAS:CURR?"))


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

    def fetch(self, ch, points=None):
        """After an acquisition has stopped: one channel's raw WORD data and its scaling.
        points=None asks for every raw point; a number asks the scope to decimate to about that many."""
        self.w(":WAVeform:POINts:MODE RAW")
        self.w(":WAVeform:FORMat WORD")
        self.w(":WAVeform:BYTeorder LSBFirst")
        self.w(":WAVeform:UNSigned 1")
        self.w(f":WAVeform:SOURce CHANnel{ch}")
        self.w(f":WAVeform:POINts {points or 'MAX'}")
        pre = self.q(":WAVeform:PREamble?")
        data = self.block(":WAVeform:DATA?", timeout_ms=120000)
        f = [bl.num(x) for x in (pre or "").split(",")]
        meta = {"preamble_raw": pre, "points": len(data) // 2}
        if len(f) >= 10:
            meta.update({"x_increment": f[4], "x_origin": f[5], "x_reference": f[6],
                         "y_increment": f[7], "y_origin": f[8], "y_reference": f[9]})
        return data, meta

    def save_waveforms(self, channels, prefix, fetched=None):
        """After an acquisition has stopped: save each channel as raw WORD data
        (<prefix>_CHn.bin) plus its preamble (<prefix>_CHn.json)."""
        for ch in channels:
            data, meta = (fetched or {}).get(ch) or self.fetch(ch)
            Path(f"{prefix}_CH{ch}.bin").write_bytes(data)
            Path(f"{prefix}_CH{ch}.json").write_text(json.dumps(meta, indent=1))

    # -- built-in WaveGen (single-WaveGen models answer to :WGEN, dual to :WGEN1) --
    def _wgen(self):
        if not hasattr(self, "_wg"):
            self._wg = ":WGEN1" if self.q(":WGEN1:OUTPut?", timeout_ms=3000) is not None else ":WGEN"
        return self._wg

    def wgen_triangle(self, low, high, freq):
        """Triangle (ramp, 50 % symmetry) from low to high volts into a high-impedance load."""
        g = self._wgen()
        self.w(f"{g}:OUTPut OFF")
        self.w(f"{g}:OUTPut:LOAD ONEMeg")
        self.w(f"{g}:FUNCtion RAMP")
        self.w(f"{g}:FUNCtion:RAMP:SYMMetry 50")
        self.w(f"{g}:FREQuency {freq}")
        self.w(f"{g}:VOLTage:LOW {low}")
        self.w(f"{g}:VOLTage:HIGH {high}")
        self.check("WaveGen triangle setup")
        lo, hi = bl.num(self.q(f"{g}:VOLTage:LOW?")), bl.num(self.q(f"{g}:VOLTage:HIGH?"))
        if hi is not None and hi > high + 0.01:
            raise BenchError(f"WaveGen high level reads {hi} V, above the {high} V asked for")
        return lo, hi

    def wgen_on(self):
        self.w(f"{self._wgen()}:OUTPut ON")

    def wgen_off(self):
        self.w(f"{self._wgen()}:OUTPut OFF")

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
        drv = cls[role](rm, f"SIM::{role}" if sim else addr)
        if not sim and drv.idn == "?":
            raise BenchError(f"{role} at {addr} did not answer *IDN?. Is it on and connected?")
        bench[role] = drv
    return rm, bench
