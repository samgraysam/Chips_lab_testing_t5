r"""
test2_adc.py - Test 2: SAR ADC offset, gain, DNL and INL, read through the duty cycle.

Readout. The ADC's 8-bit code has no pins, so it is read through the controller.
Test 1 measured the law exactly:
    c = min(floor(Kp x (setpoint - code) / 64), 511)
    HI_PWM on for c - 1 counts, LO_PWM off for c + 2 counts (of 512).
With Ki = 0, setpoint = 255 and Kp = 128 (default; any Kp >= 64 works) every
code gives its own duty: c = 2 x (255 - code). Each switching period is turned
into one code:
    HI_PWM on  -> c = HI on-counts + 1
    HI_PWM off -> c = LO off-counts - 2   (codes next to 255)
    code = 255 - c x 64 / Kp
The script finds which scope channel is HI_PWM by its 2.8 V bootstrapped swing,
so swapped probes are handled.

Stages (adaptive: time goes where the code changes)
  1 check    0 V and 0.6 V: the supply reaches ADC_IN_CHIP and the code moves.
  2 coarse   up from 0 V at the first ADC_CLK (5 MHz). The step adapts to the
             slope: 20 mV while the code sits still, down to 4 mV where it moves
             fast (about 6 codes per step). Stops once code 255 holds for two
             points. Gives the transfer curve, the window and rough offset/gain.
  3 fine     at each ADC_CLK, 2 mV steps (the supply's own resolution) across the
             linear range (code width near the ideal LSB: gain, offset, INL) and
             6 mV outside it, where the code is compressed. --full-fine for 2 mV
             throughout. (Bench 12/10: linear only from about 0.43 to 0.67 V;
             below, the code flattens at ~66; above, it races to 255 by ~0.77 V.)
  4 density  (--density) DNL and INL by the code-density method: the scope's
             WaveGen sweeps a 1597 Hz triangle across the linear range (+/- 10 mV)
             into a HIGH-IMPEDANCE input (the buffer input). Each capture
             of 50 switching periods samples the whole range about twice, and the
             code of every period is counted. 100 hits per code: DNL to about
             0.1 LSB and INL to about 0.4 LSB. About 13 min per clock;
             --density-clocks 5e6 runs it at one clock only.

Upsets are paused, not avoided:
  shoot-through  HI_PWM and LO_PWM on together in a capture. The script looks
                 again: if it has cleared by itself (brief, VDD held up), it logs
                 it and repeats the point. If it persists, or VDD current passes
                 100 mA or VDD droops, the chip has latched: the script powers
                 everything down in the safe order, waits for you, powers back
                 up, asks you to restore the GUI settings, and repeats the point.
  freeze         the same code with no noise while the input moves: the script
                 pauses for a reset (or a power cycle, typed p) and repeats.
Every event is logged with its input voltage for the report.

ADC_CLK: 5 and 20 MHz. At 1 MHz the ADC froze at random (the duty stopped following
the input until the clock frequency was changed), so 1 MHz is not used.

Chip GUI v3.5 (Board over USB), once: OE ON, ADC_CLK Off/External, PROG_CLK
1 MHz, PROG_LOAD 10 us, OFF_EN LOW, PID_FRZ HIGH, SW0 down/up, Kp 128 / Ki 0 /
setpoint 255 (Send, then PROG_LOAD), PID_FRZ LOW.
Board: inductor OUT, e-load off, JP7 IN, JP8 open, JP9 OPEN, JP1-JP6 fitted.
    Supply output 1 to J1/J2. Supply output 2 (+) into the ADC input path, (-) to
    ground: straight onto ADC_IN_CHIP only if nothing else drives that node,
    otherwise into the buffer input. DMM on ADC_IN_CHIP (one VDD reading first).
    Generator CH1 -> J11 (ADC_CLK), CH2 -> J9 (PWM_CLK 20 MHz).
    Scope: HI_PWM and LO_PWM on CH1 and CH2 (either way round), CH3 ADC_IN_CHIP,
    CH4 ADC_CLK. For --density: scope Gen Out into the buffer input instead of
    supply output 2 (the script asks you to move it).

Run:   python scripts\test2_adc.py --dry-run --density
       python scripts\test2_adc.py --density
Data:  data\test2\<date_time>\ ; analyze_test2.py makes Figure 9 and the zip.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchlib as bl  # noqa: E402
import instruments as ins  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("numpy is needed: python -m pip install numpy matplotlib")

# ---------------- settings ----------------
VDD = 1.40
I_LIMIT, I_ABORT, OVP = 0.150, 0.100, 1.60   # VDD: 100 mA or a droop = latched (shoot-through)
VDD_CH, ADC_CH = 1, 2
ADC_ILIM = 0.100            # A limit on the ADC input output
ADC_OVP = 1.50              # V: the ADC input never goes above VDD
ADC_I_MAX = 0.005           # A: a chip input draws ~0; more = something else drives the node
PWM_CLK = 20e6              # Hz -> fsw 39.06 kHz, 1 count = 50 ns
ADC_CLKS = [5e6, 20e6]      # 1 MHz freezes the ADC at random (bench, 12/10)
KI, SP = 0, 255
CHECK_HIGH = 0.6            # V: second check point
COARSE_MAX, COARSE_MIN = 0.020, 0.004   # V: adaptive coarse step limits
COARSE_CODES = 6            # target codes per coarse step where the code moves
FINE_STEP = 0.002           # V: the E36441A output lands about every 2 mV
MID_STEP = 0.006            # V across the middle of the window (INL shape)
END_SPAN = 0.012            # V each side of the bottom and top transitions at FINE_STEP
WINDOW_PAD = 0.015          # V below where the codes start to move
TOP_PAD = 0.010             # V above where the code reaches 255
OVERLAP_MAX = 0.002         # fraction of a capture with HI_PWM and LO_PWM both on = shoot-through
PERIODS = 50                # switching periods per DC point
DENSITY_HITS = 100          # target periods per code in the density test
DENSITY_FREQ = 1597.0       # Hz triangle: ~2 sweeps of the range per 50-period capture (stratified).
                            # The ratio to the 39.06 kHz switching matters: 1597 Hz checked in
                            # simulation (3907 Hz aliases badly)
SETTLE_S = 0.05
SAVE_EVERY = 32
V_DIV = {1: 2.0, 2: 1.0, 3: 0.5, 4: 1.0}
OFFSET = {1: -4.6, 2: -0.3, 3: 0.85, 4: 3.7}
LABELS = {1: "PWM A", 2: "PWM B", 3: "ADC_IN_CHIP", 4: "ADC_CLK"}


def fmt(x, scale=1, unit="", nd=3):
    return "?" if x is None else f"{x*scale:.{nd}f} {unit}".strip()


class Stop(Exception):
    pass


class Latched(Exception):
    """The chip is stuck in shoot-through (VDD current high or VDD drooped)."""


class Overlap(Exception):
    def __init__(self, frac, vh, vl):
        super().__init__(f"HI_PWM and LO_PWM both on for {frac*100:.2f} % of the capture")
        self.frac, self.vh, self.vl = frac, vh, vl


def ask(prompt, dry, keys="Enter = done | q = stop"):
    print("\n" + "=" * 70)
    print(prompt)
    print(keys)
    if dry:
        print("> (dry run: Enter)")
        return ""
    a = input("> ").strip().lower()
    if a == "q":
        raise Stop()
    return a


def to_volts(data, meta):
    raw = np.frombuffer(data[: (len(data) // 2) * 2], dtype="<u2").astype(float)
    return (raw - meta["y_reference"]) * meta["y_increment"] + meta["y_origin"], meta["x_increment"]


def on_counts(v, dt):
    """On-time in counts for each whole switching period (windows need no alignment)."""
    spp = (512 / PWM_CLK) / dt
    n = int(len(v) // spp)
    if n < 1:
        return np.array([]), spp
    lo, hi = np.percentile(v, [2, 98])
    thr = (lo + hi) / 2 if hi - lo > 0.3 else 0.7
    idx = (np.arange(int(n * spp)) // spp).astype(int)
    frac = np.bincount(idx, weights=(v[: len(idx)] > thr).astype(float), minlength=n) / np.bincount(idx, minlength=n)
    return frac * 512, spp


class Run:
    FIELDS = ["stage", "n", "adc_clk", "v_set", "v_in", "v_supply2", "i_supply2", "periods",
              "samples_per_count", "overlap", "code_mean", "code_std", "hist", "files", "time"]

    def __init__(self, args):
        self.args, self.dry = args, args.dry_run
        if self.dry:
            ins._SIM_DPWM.update(on=True, periods=PERIODS, spc=4, kp=args.kp, swap=True)
        self.out = bl.DATA_DIR / "test2" / (bl.run_stamp() + ("_dry" if self.dry else ""))
        self.out.mkdir(parents=True, exist_ok=True)
        self.rm, self.b = ins.open_bench(("supply", "generator", "scope", "dmm", "eload"), sim=self.dry)
        self.sup, self.gen, self.sc, self.dmm = (self.b["supply"], self.b["generator"],
                                                  self.b["scope"], self.b["dmm"])
        self.points = self.out / "points.csv"
        self.adc_on = self.wg_on = False
        self.source = "supply"          # what drives the ADC input: supply output 2 or the WaveGen
        self.clk = args.clocks[0]
        self.vdd_dmm = None
        self.hi_ch = None
        self.n = 0
        self.window = tuple(args.window) if args.window else None
        self.marks = None               # (V where codes start moving, V where 255 is reached)
        self.linear = None              # (V, V) where the code width is near the ideal LSB
        self.last_overlap = 0.0
        self.last_vin = None
        self.counts = {"freeze": 0, "overlap_cleared": 0, "latched": 0}
        print(f"Saving to {self.out}")

    def write_meta(self):
        meta = {"test": "test2_adc", "dry_run": self.dry,
                "settings": {"VDD": VDD, "VDD_dmm": self.vdd_dmm, "PWM_CLK": PWM_CLK, "ADC_CLKS": self.args.clocks,
                             "KP": self.args.kp, "KI": KI, "SP": SP, "PERIODS": PERIODS,
                             "window": self.window, "marks": self.marks, "linear": self.linear,
                             "hi_channel": self.hi_ch},
                "events": self.counts,
                "readout": "c = HI on + 1 (HI on) or LO off - 2 (HI off); code = 255 - c * 64 / Kp",
                "instruments": {k: v.idn for k, v in self.b.items()}}
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))

    def log(self, row):
        new = not self.points.exists()
        with open(self.points, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, restval="", extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def event(self, kind, extra=None):
        self.log({"stage": kind, "n": self.n, "adc_clk": self.clk, "v_in": self.last_vin,
                  "overlap": extra, "time": time.time()})
        self.write_meta()

    # ---------------- safety ----------------
    def vdd_state(self):
        v, i = self.sup.read(VDD_CH)
        bad = (i is not None and i > I_ABORT) or (v is not None and abs(v - VDD) > 0.05)
        return v, i, bad

    def guard(self, in_sweep=True):
        v, i, bad = self.vdd_state()
        if bad:
            msg = f"VDD {fmt(v, 1, 'V', 3)}, {fmt(i, 1e3, 'mA', 1)}"
            if in_sweep:
                raise Latched(msg)
            raise ins.BenchError(msg + f" (expected {VDD} V, under {I_ABORT*1e3:.0f} mA)")
        if self.adc_on and not self.args.allow_current:
            vs, i2 = self.sup.read(ADC_CH)
            if i2 is not None and abs(i2) > ADC_I_MAX:
                raise ins.BenchError(
                    f"the ADC input source carries {i2*1e3:.1f} mA at {fmt(vs, 1, 'V', 3)}. A chip input draws "
                    "almost nothing, so something else is driving that node (most likely the buffer output). "
                    "Feed the buffer input instead, or disconnect the buffer output from ADC_IN_CHIP.")

    def adc_start(self):
        v, _, _ = self.vdd_state()
        if not self.dry and (v is None or abs(v - VDD) > 0.05):
            raise ins.BenchError("VDD is not on: the ADC input is not driven (it would back-power the chip)")
        self.sup.setup(ADC_CH, 0.0, ADC_ILIM, ADC_OVP)
        self.sup.on(ADC_CH)
        self.adc_on = True

    def set_input(self, volts):
        self.sup.set_volts(ADC_CH, min(max(volts, 0.0), VDD))   # never above VDD

    def all_off(self):
        """Safe order: clocks, then the ADC input, then VDD."""
        for f in (lambda: self.gen.off(2), lambda: self.gen.off(1)):
            f()
        if self.wg_on:
            self.sc.wgen_off()
            self.wg_on = False
        if self.adc_on:
            self.sup.set_volts(ADC_CH, 0.0)
            self.sup.off(ADC_CH)
            self.adc_on = False
        self.sup.off(VDD_CH)

    def all_on(self):
        """Safe order: VDD, then the ADC input source, then clocks."""
        self.sup.setup(VDD_CH, VDD, I_LIMIT, OVP)
        self.sup.on(VDD_CH)
        time.sleep(1.0)
        self.guard(in_sweep=False)
        if self.source == "supply":
            self.adc_start()
        self.gen.set_freq(1, self.clk)
        self.gen.on(1)
        self.gen.on(2)
        time.sleep(0.5)
        if self.source == "wgen":
            self.sc.wgen_on()
            self.wg_on = True
            time.sleep(0.5)
        self.guard(in_sweep=False)

    def shutdown(self, power_off):
        print("\nShutting down: PWM_CLK off, ADC_CLK off, WaveGen off, ADC input to 0 V"
              + (" and off, VDD off" if power_off else ""))
        steps = [lambda: self.gen.off(2), lambda: self.gen.off(1)]
        if self.wg_on:
            steps.append(self.sc.wgen_off)
        if self.adc_on:
            steps.append(lambda: self.sup.set_volts(ADC_CH, 0.0))
            if power_off:
                steps.append(lambda: self.sup.off(ADC_CH))
        if power_off:
            steps.append(lambda: self.sup.off(VDD_CH))
        steps.append(self.sc.run)
        for f in steps:
            try:
                f()
            except Exception as e:  # noqa: BLE001
                print("  warning:", e)
        for d in self.b.values():
            d.local()
            d.close()

    # ---------------- upsets ----------------
    def power_cycle(self, reason):
        self.counts["latched"] += 1
        print(f"\n  LATCHED ({reason}) at input {fmt(self.last_vin, 1, 'V', 4)}: powering down in the safe order.")
        self.event("latched")
        self.all_off()
        ask("Everything is off (clocks, ADC input, VDD). Reset whatever else you need to (PYNQ, board).", self.dry,
            "Enter = power back up | q = stop")
        self.all_on()
        print(f"  Power is back: VDD on, {'ADC input at 0 V' if self.source == 'supply' else 'WaveGen on'}, "
              f"ADC_CLK {self.clk/1e6:g} MHz, PWM_CLK on.")
        self.gui_restore()

    def gui_restore(self):
        ask("Put the chip back in its test state in the GUI:\n"
            "  1. Logic level OE ON.  ADC_CLK: Off / External.  OFF_EN LOW.\n"
            "  2. PID_FRZ HIGH.  PYNQ SW0 down, then up.\n"
            f"  3. Kp = {self.args.kp}, Ki = {KI}, Setpoint = {SP}: 'Send to shift register', then 'PROG_LOAD'.\n"
            "  4. PID_FRZ LOW.", self.dry, "Enter = restored; the script repeats the point | q = stop")

    def on_overlap(self, e):
        """Shoot-through in a capture: cleared by itself, or latched?"""
        k = self.counts["overlap_cleared"] + self.counts["latched"] + 1
        np.save(self.out / f"shoot_through_{k}_hi.npy", e.vh.astype(np.float32))
        np.save(self.out / f"shoot_through_{k}_lo.npy", e.vl.astype(np.float32))
        time.sleep(0.3)
        _, _, bad = self.vdd_state()
        again = 0.0 if bad else self.overlap_now()
        if bad or again > OVERLAP_MAX:
            self.power_cycle(f"{e}; still {again*100:.2f} % on a second look" if not bad else f"{e}; VDD out of range")
        else:
            self.counts["overlap_cleared"] += 1
            print(f"  shoot-through ({e}) at {fmt(self.last_vin, 1, 'V', 4)} cleared by itself; repeating the point")
            self.event("overlap_cleared", e.frac)

    def overlap_now(self):
        self.sc.digitize([1, 2, 3, 4])
        v1, _ = to_volts(*self.sc.fetch(1))
        v2, _ = to_volts(*self.sc.fetch(2))
        vh, vl = (v1, v2) if (self.hi_ch or 1) == 1 else (v2, v1)
        return self.overlap_of(vh, vl)

    @staticmethod
    def overlap_of(vh, vl):
        th = (np.percentile(vh, 2) + np.percentile(vh, 98)) / 2
        tl = (np.percentile(vl, 2) + np.percentile(vl, 98)) / 2
        return float(np.mean((vh > max(th, 0.7)) & (vl > max(tl, 0.7))))

    def recover_freeze(self, stage):
        self.counts["freeze"] += 1
        print(f"\n  FROZEN ({stage}): every period shows the same code with no noise while the input moves.")
        self.clk_check()
        self.event("frozen")
        a = ask("The conversion / PI loop has stopped updating. Look at CH4 (ADC_CLK) and CH3 (ADC_IN_CHIP) first.\n"
                "Then reset: PID_FRZ HIGH, SW0 down/up, program Kp/Ki/setpoint again, PID_FRZ LOW.", self.dry,
                "Enter = reset done, repeat the points | p = power cycle instead | q = stop")
        if a == "p":
            self.power_cycle("freeze, power cycle asked")

    # ---------------- setup ----------------
    def power_up(self):
        print("\n--- Power-up ---")
        if not self.dry:
            print("Board: inductor out, JP7 IN, JP8 open, JP9 OPEN. Supply output 2 into the ADC input path\n"
                  "(straight onto ADC_IN_CHIP only if nothing else drives that node; otherwise the buffer input).")
            if input("Hookup checked against the list at the top of this script? (y/n) ").strip().lower() != "y":
                raise Stop()
        self.b["eload"].off()
        for ch in (1, 2):
            self.gen.off(ch)
        self.gen.setup_clock(1, self.clk, VDD)
        self.gen.setup_clock(2, PWM_CLK, VDD)
        self.dmm.setup_dcv()
        self.gen.off(1)
        self.gen.off(2)
        self.all_on()
        if self.dry:
            ins._SIM_DPWM["dmm_on_adc"] = False
        ask("Put the DMM on the 1.4V test point (VDD) for one reading.", self.dry)
        self.vdd_dmm = self.dmm.read()
        if self.dry:
            ins._SIM_DPWM["dmm_on_adc"] = True
        print(f"VDD (DMM) = {fmt(self.vdd_dmm, 1, 'V', 5)}")
        ask("Now move the DMM to the ADC_IN_CHIP test point and leave it there.", self.dry)
        self.write_meta()

    def scope_view(self):
        sc = self.sc
        sc.high_res()
        for ch in (1, 2, 3, 4):
            sc.channel(ch, LABELS[ch], v_div=V_DIV[ch], offset=OFFSET[ch])
        sc.timebase(PERIODS * (512 / PWM_CLK) / 10)
        sc.trigger(2, 0.7, "NEGative", "AUTO")
        sc.run()

    def gui_setup(self):
        ask("Set up the GUI (v3.5, Board over USB):\n"
            "  1. Logic level OE ON.  ADC_CLK: Off / External.  PROG_CLK 1 MHz.  PROG_LOAD period 10 us.\n"
            "  2. OFF_EN LOW (the on-chip ADC drives the controller).\n"
            "  3. PID_FRZ HIGH.  PYNQ SW0 down, then up.\n"
            f"  4. Kp = {self.args.kp}, Ki = {KI}, Setpoint = {SP}: 'Send to shift register', then 'PROG_LOAD'.\n"
            "  5. PID_FRZ LOW  <- the duty stays frozen if this is missed.\n"
            "Nothing else changes in the GUI unless the script asks.", self.dry)

    def clk_check(self):
        """ADC_CLK on CH4 should swing 0 to VDD."""
        top = bl.num(self.sc.q(":MEASure:VMAX? CHANnel4", timeout_ms=5000))
        f = bl.num(self.sc.q(":MEASure:FREQuency? CHANnel4", timeout_ms=5000))
        if top is None or top > 1e30:
            print("  ADC_CLK (CH4): no reading. Is the probe on ADC_CLK?")
            return
        print(f"  ADC_CLK (CH4): high level {top:.2f} V, {fmt(f, 1e-6, 'MHz', 3)}")
        if top > VDD + 0.25:
            print("  WARNING: ADC_CLK goes above VDD (generator's 50-ohm setting into an unterminated input?).")

    # ---------------- readout ----------------
    def capture_codes(self, min_periods, max_captures=20, save_tag=None):
        codes, spc = [], 0.0
        for k in range(max_captures):
            self.sc.digitize([1, 2, 3, 4])   # all four, so ADC_IN_CHIP and ADC_CLK stay on screen
            d1, m1 = self.sc.fetch(1)
            d2, m2 = self.sc.fetch(2)
            v1, dt = to_volts(d1, m1)
            v2, _ = to_volts(d2, m2)
            if self.hi_ch is None:   # HI_PWM is the bootstrapped one: about 2.8 V high
                p1, p2 = np.percentile(v1, 99), np.percentile(v2, 99)
                self.hi_ch = 1 if p1 >= p2 else 2
                if max(p1, p2) < 2.0:
                    print(f"  note: neither PWM trace goes above 2 V ({p1:.2f}, {p2:.2f} V); "
                          f"taking CH{self.hi_ch} as HI_PWM")
                print(f"  HI_PWM is on CH{self.hi_ch}, LO_PWM on CH{3 - self.hi_ch}")
                self.write_meta()
            vh, vl = (v1, v2) if self.hi_ch == 1 else (v2, v1)
            both = self.overlap_of(vh, vl)
            self.last_overlap = max(self.last_overlap, both)
            if both > OVERLAP_MAX:
                raise Overlap(both, vh, vl)
            h, spp = on_counts(vh, dt)
            lo_on, _ = on_counts(vl, dt)
            n = min(len(h), len(lo_on))
            h, lo_off = h[:n], 512 - lo_on[:n]
            c = np.where(h >= 0.5, h + 1, np.clip(lo_off - 2, 0, None))
            codes.append(np.clip(np.rint(SP - c * 64 / self.args.kp), 0, 255).astype(int))
            spc = spp / 512
            if save_tag and k == 0:
                self.sc.save_waveforms([1, 2], str(self.out / save_tag), fetched={1: (d1, m1), 2: (d2, m2)})
                self.sc.screenshot(self.out / f"{save_tag}.png")
            if sum(len(x) for x in codes) >= min_periods:
                break
        return (np.concatenate(codes) if codes else np.array([], int)), spc

    def code_width(self, v):
        """Input change per code near v, from the coarse scan (V); None if unknown."""
        cv = getattr(self, "coarse_curve", None)
        if cv is None or len(cv[0]) < 3:
            return None
        x, y = cv
        j = np.searchsorted(x, v)
        lo, hi = max(j - 2, 0), min(j + 2, len(x) - 1)
        dy = abs(y[hi] - y[lo])
        return (x[hi] - x[lo]) / dy if dy > 0.5 else None

    def frozen(self, recent):
        """The same single code with no noise while the input moved by 4 code widths (6 to 50 mV).
        Codes 0 and 255 are excepted: the ends of the range sit still."""
        if not recent or (recent[-1]["code_std"] or 0) != 0 or recent[-1]["code_mean"] in (0.0, 255.0, None):
            return False
        run = []
        for r in reversed(recent):
            if r["hist"] != recent[-1]["hist"] or (r["code_std"] or 0) != 0:
                break
            run.append(r)
        vs = [r["v_in"] for r in run if r["v_in"] is not None]
        if len(vs) < 3:
            return False
        w = self.code_width(float(np.mean(vs)))
        need = 0.05 if w is None else min(max(4 * w, 0.006), 0.05)
        return max(vs) - min(vs) >= need

    def measure(self, volts, stage, save=False):
        """One DC point. Shoot-through and latch-ups are handled here and the point repeated."""
        for attempt in range(4):
            try:
                return self._measure(volts, stage, save)
            except Overlap as e:
                self.on_overlap(e)
            except Latched as e:
                self.power_cycle(str(e))
        print(f"  point at {volts:.4f} V skipped after 4 tries")
        self.event("skipped")
        return None

    def _measure(self, volts, stage, save):
        self.set_input(volts)
        time.sleep(SETTLE_S)
        vin = self.dmm.read()
        self.last_vin = vin
        self.n += 1
        tag = f"{stage}_{self.clk/1e6:g}MHz_{self.n:04d}" if save else None
        self.last_overlap = 0.0
        codes, spc = self.capture_codes(PERIODS, save_tag=tag)
        self.guard()
        hist = np.bincount(codes, minlength=256)
        vs, i2 = self.sup.read(ADC_CH) if (stage == "check" or self.n % 25 == 0) else (None, None)
        row = {"stage": stage, "n": self.n, "adc_clk": self.clk, "v_set": volts, "v_in": vin,
               "v_supply2": vs, "i_supply2": i2, "periods": int(codes.size), "samples_per_count": spc,
               "overlap": self.last_overlap,
               "code_mean": float(codes.mean()) if codes.size else None,
               "code_std": float(codes.std()) if codes.size else None,
               "hist": ";".join(f"{k}:{hist[k]}" for k in np.nonzero(hist)[0]),
               "files": tag or "", "time": time.time()}
        self.log(row)
        return row

    def sweep_points(self, volts_list, stage, stop_at_top=3, report_every=20, t0=None):
        """Measure a list of inputs with freeze recovery; stop after code 255 holds stop_at_top points."""
        out, recent, top_hits = [], [], 0
        t0 = t0 or time.time()
        for i, v in enumerate(volts_list):
            r = self.measure(float(v), stage, save=(i % SAVE_EVERY == 0))
            if r is None:
                continue
            recent.append(r)
            if self.frozen(recent):
                self.recover_freeze(stage)
                for vv in [x["v_set"] for x in recent[-4:]]:
                    rr = self.measure(float(vv), stage)
                    if rr:
                        out.append(rr)
                recent = []
                continue
            out.append(r)
            if i % report_every == 0 or i == len(volts_list) - 1:
                eta = (time.time() - t0) / (i + 1) * (len(volts_list) - i - 1)
                print(f"  {i+1:4d}/{len(volts_list)}  input {fmt(r['v_in'], 1, 'V', 4)}  code "
                      f"{fmt(r['code_mean'], 1, '', 2)} (+/- {fmt(r['code_std'], 1, '', 2)})   {eta/60:.1f} min left")
            top_hits = top_hits + 1 if (r["code_mean"] or 0) >= 254.5 else 0
            if stop_at_top and top_hits >= stop_at_top:
                print(f"  code 255 held for {stop_at_top} points at {fmt(r['v_in'], 1, 'V', 4)}: done")
                break
        return out

    # ---------------- stages ----------------
    def check(self):
        print(f"\n--- Check: 0 V and {CHECK_HIGH} V ---")
        rows = []
        for volts in (0.0, CHECK_HIGH):
            r = self.measure(volts, "check", save=True)
            if r is None:
                raise ins.BenchError("the check point could not be measured")
            rows.append(r)
            print(f"  set {volts:.3f} V | supply output 2 {fmt(r['v_supply2'], 1, 'V', 4)}, "
                  f"{fmt(r['i_supply2'], 1e3, 'mA', 2)} | DMM {fmt(r['v_in'], 1, 'V', 4)} | code "
                  f"{fmt(r['code_mean'], 1, '', 2)} | {r['periods']} periods, {r['samples_per_count']:.0f} samples/count")
        self.guard(in_sweep=False)   # stops if the ADC input source carries current
        if rows[0]["v_in"] is not None and rows[1]["v_in"] is not None and \
                abs(rows[1]["v_in"] - rows[0]["v_in"]) < CHECK_HIGH / 2:
            raise ins.BenchError("the DMM barely moved: supply output 2 is not reaching ADC_IN_CHIP "
                                 "(or the DMM is elsewhere)")
        if rows[0]["code_mean"] == rows[1]["code_mean"] and rows[0]["code_std"] == 0:
            print("  WARNING: the code did not move at all. Is PID_FRZ LOW and OFF_EN LOW?")
            if not self.dry and input("Continue anyway? (y/n) ").strip().lower() != "y":
                raise Stop()

    def coarse(self):
        self.clk = self.args.clocks[0]
        print(f"\n--- Coarse scan from 0 V, adaptive {COARSE_MIN*1e3:.0f}-{COARSE_MAX*1e3:.0f} mV steps, "
              f"ADC_CLK {self.clk/1e6:g} MHz, until code 255 holds ---")
        self.gen.set_freq(1, self.clk)
        v, step, prev, res, recent, top_hits = 0.0, COARSE_MAX, None, [], [], 0
        while v <= VDD + 1e-9:
            r = self.measure(v, "coarse", save=(len(res) % SAVE_EVERY == 0))
            if r is None:
                v += step
                continue
            recent.append(r)
            if self.frozen(recent):
                self.recover_freeze("coarse")
                recent, prev = [], None
                continue
            res.append(r)
            if prev is not None and r["v_in"] is not None and prev["v_in"] is not None:
                dv = max(r["v_in"] - prev["v_in"], 1e-4)
                slope = abs(r["code_mean"] - prev["code_mean"]) / dv          # codes per volt
                step = COARSE_MAX if slope < 1e-3 else float(np.clip(COARSE_CODES / slope, COARSE_MIN, COARSE_MAX))
            prev = r
            print(f"  input {fmt(r['v_in'], 1, 'V', 4)}  code {fmt(r['code_mean'], 1, '', 1)}  next step "
                  f"{step*1e3:.0f} mV")
            top_hits = top_hits + 1 if (r["code_mean"] or 0) >= 254.5 else 0
            if top_hits >= 2:
                print(f"  code 255 held at {fmt(r['v_in'], 1, 'V', 3)}: coarse scan done ({len(res)} points)")
                break
            v += step
        self.set_input(0.0)
        vv = np.array([x["v_in"] if x["v_in"] is not None else x["v_set"] for x in res])
        cc = np.array([x["code_mean"] for x in res], dtype=float)
        self.coarse_curve = (vv, cc)
        if len(res) < 5:
            raise ins.BenchError("too few coarse points to find the window")
        lo_c, hi_c = float(np.median(cc[:3])), float(cc.max())
        if hi_c - lo_c < 3:
            raise ins.BenchError(f"the code only went from {lo_c:.0f} to {hi_c:.0f}; nothing to sweep finely")
        start = vv[np.nonzero(cc > lo_c + 0.5)[0][0]]
        top = vv[np.nonzero(cc >= hi_c - 0.5)[0][0]]
        self.marks = (float(start), float(top))
        # linear range: local code width within 30 % of the ideal LSB (bench: about 0.43 to 0.67 V)
        lsb = (self.vdd_dmm or VDD) / 256
        w = np.full(len(vv), np.nan)
        for i in range(1, len(vv) - 1):
            dc = cc[i + 1] - cc[i - 1]
            if dc > 0.5:
                w[i] = (vv[i + 1] - vv[i - 1]) / dc
        good = np.nonzero(np.isfinite(w) & (np.abs(w / lsb - 1) < 0.3))[0]
        self.linear = (float(vv[good[0]]), float(vv[good[-1]])) if good.size >= 3 else self.marks
        print(f"  linear range (code width near {lsb*1e3:.2f} mV): about {self.linear[0]:.3f} to {self.linear[1]:.3f} V")
        self.window = (float(max(0.0, start - WINDOW_PAD)), float(min(VDD, top + TOP_PAD)))
        print(f"  code {lo_c:.0f} at 0 V" + (f" (codes below {lo_c:.0f} never appear)" if lo_c > 0.5 else "") +
              f"; codes move from about {start:.3f} V and reach {hi_c:.0f} by {top:.3f} V")
        self.write_meta()

    def fine_points(self):
        a, b = self.window
        if self.args.full_fine or not self.linear:
            return np.arange(a, b + 1e-9, FINE_STEP)
        l0, l1 = self.linear[0] - END_SPAN, self.linear[1] + END_SPAN
        pts = list(np.arange(a, l0, MID_STEP))                  # compressed bottom: shape only
        pts += list(np.arange(l0, l1, FINE_STEP))               # linear range: gain, offset, INL
        pts += list(np.arange(l1, b + 1e-9, MID_STEP))          # compressed top: shape only
        return np.unique(np.round(pts, 4))

    def fine(self, clk):
        self.clk = clk
        pts = self.fine_points()
        print(f"\n--- Fine sweep {pts[0]:.3f} to {pts[-1]:.3f} V ({len(pts)} points: "
              f"{'2 mV throughout' if self.args.full_fine or not self.linear else '2 mV across the linear range, 6 mV outside'}),"
              f" ADC_CLK {clk/1e6:g} MHz ---")
        self.gen.set_freq(1, clk)
        time.sleep(0.3)
        self.sweep_points(pts, "fine")
        self.set_input(self.window[0])

    def density_window(self):
        if self.linear:
            return (max(0.0, self.linear[0] - 0.010), min(VDD, self.linear[1] + 0.010))
        return self.window

    def density_setup(self):
        a, b = self.density_window()
        self.set_input(0.0)
        self.sup.off(ADC_CH)
        self.adc_on = False
        ask("Code-density test. Supply output 2 is now OFF.\n"
            "  1. Disconnect supply output 2 from the ADC input path.\n"
            "  2. Connect the scope's Gen Out (WaveGen) to the BUFFER INPUT (high impedance), ground to ground.\n"
            f"     The script sets a {DENSITY_FREQ:g} Hz triangle from {a:.3f} to {b:.3f} V.", self.dry)
        lo, hi = self.sc.wgen_triangle(a, b, DENSITY_FREQ)
        self.sc.wgen_on()
        self.wg_on = True
        self.source = "wgen"
        time.sleep(1.0)
        print(f"  WaveGen on: {fmt(lo, 1, 'V', 3)} to {fmt(hi, 1, 'V', 3)}; DMM average "
              f"{fmt(self.dmm.read(), 1, 'V', 3)} (should sit near the middle)")

    def density(self, clk):
        self.clk = clk
        a, b = self.density_window()
        print(f"\n--- Code density, triangle {a:.3f} to {b:.3f} V, ADC_CLK {clk/1e6:g} MHz ---")
        self.gen.set_freq(1, clk)
        target = self.args.density_hits * 256 * 1.15
        hist = np.zeros(256, int)
        t0, k, spc = time.time(), 0, 0.0
        while hist.sum() < target:
            try:
                self.last_overlap = 0.0
                codes, spc = self.capture_codes(PERIODS, max_captures=1,
                                                save_tag=f"density_{clk/1e6:g}MHz" if k == 0 else None)
                if k % 5 == 0:
                    self.guard()
            except Overlap as e:
                self.on_overlap(e)
                continue
            except Latched as e:
                self.power_cycle(str(e))
                continue
            k += 1
            # a live ADC sees the triangle sweep the range twice per capture; a frozen one shows one code
            if codes.size and codes.min() == codes.max() and codes[0] not in (0, 255):
                print(f"  capture {k}: every period is code {codes[0]}: frozen. Capture discarded.")
                self.recover_freeze(f"density_{clk/1e6:g}MHz")
                continue
            hist += np.bincount(codes, minlength=256)
            if k % 50 == 0:
                done = hist.sum() / target
                eta = (time.time() - t0) * (1 - done) / max(done, 1e-6)
                print(f"  {hist.sum():6d} periods; codes 1-254 have at least {hist[1:255].min()} hits; "
                      f"{eta/60:.0f} min left")
        self.log({"stage": "density", "n": self.n, "adc_clk": clk, "periods": int(hist.sum()),
                  "samples_per_count": spc, "hist": ";".join(f"{i}:{hist[i]}" for i in np.nonzero(hist)[0]),
                  "time": time.time()})
        print(f"  done: {hist.sum()} periods in {(time.time()-t0)/60:.1f} min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no instruments: simulated chip and bench")
    ap.add_argument("--clocks", type=float, nargs="+", default=ADC_CLKS,
                    help="ADC_CLK values in Hz (default 5e6 2e7; the first is used for the check and coarse scan)")
    ap.add_argument("--kp", type=int, default=128, help="Kp programmed in the GUI (64 or more; default 128)")
    ap.add_argument("--window", type=float, nargs=2, metavar=("V_LOW", "V_HIGH"),
                    help="skip the coarse scan and use this input range (fine sweep then 2 mV throughout)")
    ap.add_argument("--full-fine", action="store_true", help="2 mV steps across the whole window")
    ap.add_argument("--no-fine", action="store_true", help="skip the fine DC sweep")
    ap.add_argument("--density", action="store_true", help="add the code-density test (WaveGen into the buffer input)")
    ap.add_argument("--density-clocks", type=float, nargs="+", help="ADC_CLK values for density (default: --clocks)")
    ap.add_argument("--density-hits", type=int, default=DENSITY_HITS, help="hits per code for --density (default 100)")
    ap.add_argument("--allow-current", action="store_true", help="do not stop when the ADC input source carries current")
    ap.add_argument("--no-analyze", action="store_true")
    args = ap.parse_args()
    if args.kp < 64:
        sys.exit("Kp must be 64 or more so that every code has its own duty count")

    run = Run(args)
    power_off = True
    try:
        run.power_up()
        run.scope_view()
        ask("Check the scope: PWM traces on CH1 and CH2 (either way round), ADC_IN_CHIP on CH3, ADC_CLK on CH4,\n"
            f"about {PERIODS} switching periods across the screen. Keep every trace on screen.", run.dry)
        run.gui_setup()
        run.clk_check()
        run.check()
        if not run.window:
            run.coarse()
        if not args.no_fine:
            for clk in args.clocks:
                run.fine(clk)
        if args.density:
            run.density_setup()
            for clk in (args.density_clocks or args.clocks):
                run.density(clk)
        print("\nAll stages done. Events: " + ", ".join(f"{k} {v}" for k, v in run.counts.items()))
        run.write_meta()
        if not run.dry:
            power_off = input("Turn VDD off now? (Y/n) ").strip().lower() != "n"
    except Stop:
        print("\nStopped by user.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except ins.BenchError as e:
        print(f"\nSTOPPED: {e}")
    finally:
        run.shutdown(power_off)
        print(f"Data in {run.out}")
    if not args.no_analyze and run.points.exists():
        print("\nProcessing the data (Figure 9 and numbers)...")
        try:
            import analyze_test2
            analyze_test2.analyze(run.out)
        except Exception as e:  # noqa: BLE001
            print(f"Analysis failed ({e}). The data is safe; run: python scripts\\analyze_test2.py \"{run.out}\"")


if __name__ == "__main__":
    main()
