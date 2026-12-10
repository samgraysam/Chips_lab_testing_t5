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

Stages
  1 check    0 V and 0.6 V; stops if the ADC input source carries current (something
             else on the board is driving the node) or the DMM does not follow.
  2 coarse   up from 0 V in 10 mV steps at the first ADC_CLK (5 MHz) until the code reaches
             255 (bench: about 0.45 to 0.8 V): the window, plus rough offset and gain.
  3 fine     that window in 2 mV steps (the E36441A output lands about every
             2 mV), at each ADC_CLK. Transitions from per-period
             code histograms: offset, gain, INL, and DNL as far as the steps allow.
  4 density  (--density) DNL and INL by the code-density method: the scope's
             WaveGen sweeps a 1597 Hz triangle a little past both ends of the
             window into a HIGH-IMPEDANCE input (the buffer input). Each capture
             of 50 switching periods samples the whole range about twice, and the
             code of every period is counted. 100 hits per code: DNL to about
             0.1 LSB and INL to about 0.4 LSB; --density-hits 300 for ~0.25 LSB.

Shoot-through guard: inputs near 0.8 V (code 255) have turned HI and LO on together.
The coarse scan stops two points after code 255, the fine sweep three, the triangle
top sits 4 mV above code 255, VDD is limited to 150 mA (stop at 100 mA), and every
capture is checked for HI_PWM and LO_PWM on together: if seen, the input is taken
straight back down and the stage ends.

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

Run:   python scripts\test2_adc.py --dry-run
       python scripts\test2_adc.py [--density] [--window 0.43 0.82] [--kp 128]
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
I_LIMIT, I_ABORT, OVP = 0.150, 0.100, 1.60   # tighter than Test 1: inputs near 0.8 V have made HI and LO
                                              # turn on together (shoot-through / latch-up), bench 12/10
VDD_CH, ADC_CH = 1, 2
ADC_ILIM = 0.100            # A limit on the ADC input output
ADC_OVP = 1.50              # V: the ADC input never goes above VDD
ADC_I_MAX = 0.005           # A: a chip input draws ~0; more = something else drives the node
PWM_CLK = 20e6              # Hz -> fsw 39.06 kHz, 1 count = 50 ns
ADC_CLKS = [5e6, 20e6]      # 1 MHz freezes the ADC at random (bench, 12/10); 5 MHz clears and avoids it
KI, SP = 0, 255
COARSE_STEP = 0.010         # V (only finds the window; the fine sweep does the work)
FINE_STEP = 0.002           # V: the E36441A output lands about every 2 mV, so finer asks just repeat
WINDOW_PAD = 0.015          # V below where the codes start to move
CHECK_HIGH = 0.6            # V: second check point, below the region that has caused shoot-through
TOP_PAD = 0.004             # V above where the code reaches 255: keep time at the top short
OVERLAP_MAX = 0.002         # fraction of a capture with HI_PWM and LO_PWM both on = shoot-through
PERIODS = 50                # switching periods per DC point
DENSITY_HITS = 100          # target periods per code in the density test
DENSITY_FREQ = 1597.0       # Hz triangle: ~2 sweeps of the range per 50-period capture, so every
                            # capture samples the whole range (stratified). The ratio to the 39.06 kHz
                            # switching matters: 1597 Hz checked in simulation (3907 Hz aliases badly)
SETTLE_S = 0.05
SAVE_EVERY = 32
GUARD_EVERY = 25
V_DIV = {1: 2.0, 2: 1.0, 3: 0.5, 4: 1.0}
OFFSET = {1: -4.6, 2: -0.3, 3: 0.85, 4: 3.7}
LABELS = {1: "PWM A", 2: "PWM B", 3: "ADC_IN_CHIP", 4: "ADC_CLK"}


def fmt(x, scale=1, unit="", nd=3):
    return "?" if x is None else f"{x*scale:.{nd}f} {unit}".strip()


class Stop(Exception):
    pass


class TopReached(Exception):
    """Shoot-through seen or the top of the range reached: end this stage's upward sweep."""


def ask(prompt, dry):
    print("\n" + "=" * 70)
    print(prompt)
    print("Enter = done | q = stop")
    if dry:
        print("> (dry run: Enter)")
        return
    if input("> ").strip().lower() == "q":
        raise Stop()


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
        self.vdd_dmm = None
        self.hi_ch = None
        self.n = 0
        self.window = tuple(args.window) if args.window else None
        self.last_overlap = 0.0
        print(f"Saving to {self.out}")

    def write_meta(self):
        meta = {"test": "test2_adc", "dry_run": self.dry,
                "settings": {"VDD": VDD, "VDD_dmm": self.vdd_dmm, "PWM_CLK": PWM_CLK, "ADC_CLKS": self.args.clocks,
                             "KP": self.args.kp, "KI": KI, "SP": SP, "PERIODS": PERIODS,
                             "window": self.window, "hi_channel": self.hi_ch},
                "readout": "c = HI on + 1 (HI on) or LO off - 2 (HI off); code = 255 - c * 64 / Kp",
                "instruments": {k: v.idn for k, v in self.b.items()}}
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))

    # ---------------- safety ----------------
    def guard(self):
        v, i = self.sup.read(VDD_CH)
        if i is not None and i > I_ABORT:
            raise ins.BenchError(f"supply current {i*1e3:.1f} mA is above {I_ABORT*1e3:.0f} mA")
        if v is not None and abs(v - VDD) > 0.05:
            raise ins.BenchError(f"VDD reads {v:.3f} V, expected {VDD} V")
        if self.adc_on and not self.args.allow_current:
            vs, i2 = self.sup.read(ADC_CH)
            if i2 is not None and abs(i2) > ADC_I_MAX:
                raise ins.BenchError(
                    f"the ADC input source carries {i2*1e3:.1f} mA at {fmt(vs, 1, 'V', 3)}. A chip input draws "
                    "almost nothing, so something else is driving that node (most likely the buffer output). "
                    "Feed the buffer input instead, or disconnect the buffer output from ADC_IN_CHIP.")

    def adc_start(self):
        v, _ = self.sup.read(VDD_CH)
        if not self.dry and (v is None or abs(v - VDD) > 0.05):
            raise ins.BenchError("VDD is not on: the ADC input is not driven (it would back-power the chip)")
        self.sup.setup(ADC_CH, 0.0, ADC_ILIM, ADC_OVP)
        self.sup.on(ADC_CH)
        self.adc_on = True

    def set_input(self, volts):
        self.sup.set_volts(ADC_CH, min(max(volts, 0.0), VDD))   # never above VDD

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
        self.gen.setup_clock(1, self.args.clocks[0], VDD)
        self.gen.setup_clock(2, PWM_CLK, VDD)
        self.dmm.setup_dcv()
        self.sup.setup(VDD_CH, VDD, I_LIMIT, OVP)
        self.sup.on(VDD_CH)
        time.sleep(1.0)
        self.guard()
        self.adc_start()
        self.gen.on(1)
        self.gen.on(2)
        time.sleep(0.5)
        self.guard()
        if self.dry:
            ins._SIM_DPWM["dmm_on_adc"] = False
        ask("Put the DMM on the 1.4V test point (VDD) for one reading.", self.dry)
        self.vdd_dmm = self.dmm.read()
        if self.dry:
            ins._SIM_DPWM["dmm_on_adc"] = True
        print(f"VDD (DMM) = {fmt(self.vdd_dmm, 1, 'V', 5)}")
        ask("Now move the DMM to the ADC_IN_CHIP test point and leave it there.", self.dry)
        self.write_meta()

    def scope_view(self, periods=PERIODS):
        sc = self.sc
        sc.high_res()
        for ch in (1, 2, 3, 4):
            sc.channel(ch, LABELS[ch], v_div=V_DIV[ch], offset=OFFSET[ch])
        sc.timebase(periods * (512 / PWM_CLK) / 10)
        sc.trigger(2, 0.7, "NEGative", "AUTO")
        sc.run()

    def gui_setup(self):
        ask("Set up the GUI (v3.5, Board over USB):\n"
            "  1. Logic level OE ON.  ADC_CLK: Off / External.  PROG_CLK 1 MHz.  PROG_LOAD period 10 us.\n"
            "  2. OFF_EN LOW (the on-chip ADC drives the controller).\n"
            "  3. PID_FRZ HIGH.  PYNQ SW0 down, then up.\n"
            f"  4. Kp = {self.args.kp}, Ki = {KI}, Setpoint = {SP}: 'Send to shift register', then 'PROG_LOAD'.\n"
            "  5. PID_FRZ LOW  <- the duty stays frozen if this is missed.\n"
            "Nothing else changes in the GUI for the rest of the test.", self.dry)

    # ---------------- readout ----------------
    def shoot_through(self, frac, vh, vl):
        """HI_PWM and LO_PWM on together: take the input straight back down and end the stage."""
        if self.adc_on:
            self.set_input(self.window[0] if self.window else 0.0)
        if self.wg_on:
            self.sc.wgen_off()
            self.wg_on = False
        print(f"\n  SHOOT-THROUGH: HI_PWM and LO_PWM both on for {frac*100:.2f} % of the capture at input "
              f"{fmt(getattr(self, 'last_vin', None), 1, 'V', 4)}. Input taken back down.")
        self.overlaps = getattr(self, "overlaps", 0) + 1
        self.log({"stage": "shoot_through", "n": self.n, "adc_clk": None, "v_set": None,
                  "v_in": getattr(self, "last_vin", None), "v_supply2": None, "i_supply2": None,
                  "periods": 0, "samples_per_count": None, "code_mean": None, "code_std": frac,
                  "hist": "", "files": "", "time": time.time()})
        np.save(self.out / f"shoot_through_{self.overlaps}_hi.npy", vh.astype(np.float32))
        np.save(self.out / f"shoot_through_{self.overlaps}_lo.npy", vl.astype(np.float32))
        self.guard()
        raise TopReached()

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
            th = (np.percentile(vh, 2) + np.percentile(vh, 98)) / 2
            tl = (np.percentile(vl, 2) + np.percentile(vl, 98)) / 2
            both = float(np.mean((vh > max(th, 0.7)) & (vl > max(tl, 0.7))))
            self.last_overlap = max(self.last_overlap, both)
            if both > OVERLAP_MAX:
                self.shoot_through(both, vh, vl)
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

    FIELDS = ["stage", "n", "adc_clk", "v_set", "v_in", "v_supply2", "i_supply2", "periods",
              "samples_per_count", "overlap", "code_mean", "code_std", "hist", "files", "time"]

    def log(self, row):
        new = not self.points.exists()
        with open(self.points, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, restval="", extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def clk_check(self):
        """ADC_CLK on CH4 should swing 0 to VDD. A generator set for a 50 ohm load into an
        unterminated input doubles the swing and drives the pin above VDD."""
        top = bl.num(self.sc.q(":MEASure:VMAX? CHANnel4", timeout_ms=5000))
        f = bl.num(self.sc.q(":MEASure:FREQuency? CHANnel4", timeout_ms=5000))
        if top is None or top > 1e30:
            print("  ADC_CLK (CH4): no reading. Is the probe on ADC_CLK?")
            return
        print(f"  ADC_CLK (CH4): high level {top:.2f} V, {fmt(f, 1e-6, 'MHz', 3)}")
        if top > VDD + 0.25:
            print("  WARNING: ADC_CLK goes above VDD. The input is not 50-ohm terminated, so the generator's\n"
                  "  50-ohm setting doubles the swing. Stop (q) and tell Claude; the clock level must be fixed first.")

    def code_width(self, v):
        """Input change per code near v, from the coarse scan (V); None if unknown."""
        cv = getattr(self, "coarse_curve", None)
        if cv is None:
            return None
        x, y = cv
        j = np.searchsorted(x, v)
        lo, hi = max(j - 3, 0), min(j + 3, len(x) - 1)
        dy = abs(y[hi] - y[lo])
        return (x[hi] - x[lo]) / dy if dy > 0.5 else None

    def frozen(self, recent):
        """The loop has stopped updating: the same single code with no noise at all while the input
        moved by 4 code widths (from the coarse scan; 50 mV if unknown, at least 6 mV).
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

    def recover(self, stage):
        print("\n  The duty has frozen: every period shows the same code with no noise while the input moves.")
        self.clk_check()
        ask("The chip's conversion / PI loop has stopped updating. Before recovering, look at the scope:\n"
            "  - CH4 ADC_CLK: still switching? Note its high level.\n"
            "  - CH3 ADC_IN_CHIP: following the input?\n"
            "Then recover it the usual way: PID_FRZ HIGH, SW0 down/up, program Kp/Ki/setpoint again, PID_FRZ LOW.\n"
            "Enter = recovered (the script repeats the last points) | q = stop and send the run", self.dry)
        self.freezes = getattr(self, "freezes", 0) + 1
        print(f"  (freeze number {self.freezes} this run)")
        self.log({"stage": f"frozen_{stage}", "n": self.n, "adc_clk": None, "v_set": None,
                  "v_in": getattr(self, "last_vin", None),
                  "v_supply2": None, "i_supply2": None, "periods": 0, "samples_per_count": None,
                  "code_mean": None, "code_std": None, "hist": "", "files": "", "time": time.time()})

    def measure(self, volts, adc_clk, stage, save=False):
        self.set_input(volts)
        time.sleep(SETTLE_S)
        vin = self.dmm.read()
        self.last_vin = vin
        self.n += 1
        tag = f"{stage}_{adc_clk/1e6:g}MHz_{self.n:04d}" if save else None
        self.last_overlap = 0.0
        codes, spc = self.capture_codes(PERIODS, save_tag=tag)
        self.guard()   # VDD current every point: shoot-through draws far more than the chip
        hist = np.bincount(codes, minlength=256)
        vs, i2 = self.sup.read(ADC_CH) if (stage == "check" or self.n % GUARD_EVERY == 0) else (None, None)
        row = {"stage": stage, "n": self.n, "adc_clk": adc_clk, "v_set": volts, "v_in": vin,
               "v_supply2": vs, "i_supply2": i2, "periods": int(codes.size), "samples_per_count": spc,
               "overlap": self.last_overlap,
               "code_mean": float(codes.mean()) if codes.size else None,
               "code_std": float(codes.std()) if codes.size else None,
               "hist": ";".join(f"{k}:{hist[k]}" for k in np.nonzero(hist)[0]),
               "files": tag or "", "time": time.time()}
        self.log(row)
        return row

    # ---------------- stages ----------------
    def check(self):
        print(f"\n--- Check: 0 V and {CHECK_HIGH} V ---")
        rows = []
        for volts in (0.0, CHECK_HIGH):
            r = self.measure(volts, self.args.clocks[0], "check", save=True)
            rows.append(r)
            print(f"  set {volts:.3f} V | supply output 2 {fmt(r['v_supply2'], 1, 'V', 4)}, "
                  f"{fmt(r['i_supply2'], 1e3, 'mA', 2)} | DMM {fmt(r['v_in'], 1, 'V', 4)} | code "
                  f"{fmt(r['code_mean'], 1, '', 2)} | {r['periods']} periods, {r['samples_per_count']:.0f} samples/count")
        self.guard()   # stops if the ADC input source carries current
        if rows[0]["v_in"] is not None and rows[1]["v_in"] is not None and abs(rows[1]["v_in"] - rows[0]["v_in"]) < CHECK_HIGH / 2:
            raise ins.BenchError("the DMM barely moved between 0 V and VDD: supply output 2 is not reaching "
                                 "ADC_IN_CHIP (or the DMM is elsewhere)")
        if rows[0]["code_mean"] == rows[1]["code_mean"] and rows[0]["code_std"] == 0:
            print("  WARNING: the code did not move at all between 0 V and VDD. Is PID_FRZ LOW and OFF_EN LOW?")
            if not self.dry and input("Continue anyway? (y/n) ").strip().lower() != "y":
                raise Stop()

    def coarse(self):
        clk = self.args.clocks[0]
        print(f"\n--- Coarse scan from 0 V in {COARSE_STEP*1e3:.0f} mV steps, ADC_CLK {clk/1e6:g} MHz, "
              "stopping once the code reaches 255 ---")
        self.gen.set_freq(1, clk)
        vs = np.arange(0.0, VDD + 1e-9, COARSE_STEP)
        res, recent, top_hits = [], [], 0
        try:
            for i, v in enumerate(vs):
                r = self.measure(float(v), clk, "coarse", save=(i % SAVE_EVERY == 0))
                recent.append(r)
                if self.frozen(recent):
                    self.recover("coarse")
                    for vv in [x["v_set"] for x in recent[-4:]]:   # repeat the frozen points
                        r = self.measure(float(vv), clk, "coarse")
                    recent = [r]
                res.append((r["v_in"] if r["v_in"] is not None else v, r["code_mean"]))
                if i % 10 == 0:
                    print(f"  input {fmt(r['v_in'], 1, 'V', 4)}  code {fmt(r['code_mean'], 1, '', 1)}")
                top_hits = top_hits + 1 if (r["code_mean"] or 0) >= 254.5 else 0
                if top_hits >= 2:
                    print(f"  code 255 reached at {fmt(r['v_in'], 1, 'V', 3)}: stopping here")
                    break
        except TopReached:
            print("  coarse scan ended by shoot-through")
        finally:
            self.set_input(0.0)
        v = np.array([a for a, _ in res])
        c = np.array([b if b is not None else np.nan for _, b in res])
        ok = np.isfinite(c)
        self.coarse_curve = (v[ok], c[ok])
        if ok.sum() < 5:
            raise ins.BenchError("too few coarse points to find the window")
        lo_c, hi_c = np.nanmedian(c[ok][:3]), float(np.nanmax(c[ok]))
        if hi_c - lo_c < 3:
            raise ins.BenchError(f"the code only went from {lo_c:.0f} to {hi_c:.0f}; nothing to sweep finely")
        start = np.nonzero(ok & (c > lo_c + 0.5))[0][0]
        top = np.nonzero(ok & (c >= hi_c - 0.5))[0][0]
        print(f"  code {lo_c:.0f} at 0 V, {hi_c:.0f} at the top" +
              (f"; codes below {lo_c:.0f} never appear" if lo_c > 0.5 else ""))
        lo = max(0.0, v[start] - WINDOW_PAD)
        hi = min(VDD, v[top] + TOP_PAD)
        self.window = (float(lo), float(hi))
        print(f"  codes move from {v[start]:.3f} V and reach {hi_c:.0f} at {v[top]:.3f} V: fine window "
              f"{lo:.3f} to {hi:.3f} V (about {(v[top] - v[start]) / max(hi_c - lo_c, 1) * 1e3:.2f} mV per code)")
        self.write_meta()

    def fine(self, clk):
        a, b = self.window
        print(f"\n--- Fine sweep {a:.3f} to {b:.3f} V, ADC_CLK {clk/1e6:g} MHz ---")
        self.gen.set_freq(1, clk)
        time.sleep(0.3)
        vs = np.arange(a, b + 1e-9, self.args.fine_step)
        t0, seen, recent, top_hits = time.time(), [], [], 0
        try:
            for i, v in enumerate(vs):
                r = self.measure(float(v), clk, "fine", save=(i % SAVE_EVERY == 0))
                recent.append(r)
                if self.frozen(recent):
                    self.recover("fine")
                    for vv in [x["v_set"] for x in recent[-4:]]:   # repeat the frozen points
                        r = self.measure(float(vv), clk, "fine")
                    recent = [r]
                seen.append(r["v_in"])
                if i == 40:
                    d = np.diff([x for x in seen if x is not None])
                    moved = d[np.abs(d) > 2e-5]
                    if moved.size:
                        print(f"  the input actually moves in steps of about {np.median(np.abs(moved))*1e3:.2f} mV "
                              f"({np.mean(np.abs(d) <= 2e-5)*100:.0f} % of requested steps land on the same value)")
                if i % 25 == 0 or i == len(vs) - 1:
                    eta = (time.time() - t0) / (i + 1) * (len(vs) - i - 1)
                    print(f"  {i+1:4d}/{len(vs)}  input {fmt(r['v_in'], 1, 'V', 4)}  code {fmt(r['code_mean'], 1, '', 2)}"
                          f" (+/- {fmt(r['code_std'], 1, '', 2)})   {eta/60:.0f} min left")
                top_hits = top_hits + 1 if (r["code_mean"] or 0) >= 254.5 else 0
                if top_hits >= 3:
                    print(f"  code 255 held for 3 points at {fmt(r['v_in'], 1, 'V', 4)}: stopping this sweep")
                    break
        except TopReached:
            print("  fine sweep ended by shoot-through")
        finally:
            self.set_input(a)

    def density_setup(self):
        a, b = self.window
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
        time.sleep(1.0)
        print(f"  WaveGen on: {fmt(lo, 1, 'V', 3)} to {fmt(hi, 1, 'V', 3)}; DMM average "
              f"{fmt(self.dmm.read(), 1, 'V', 3)} (should sit near the middle)")

    def density(self, clk):
        a, b = self.window
        print(f"\n--- Code density, triangle {a:.3f} to {b:.3f} V, ADC_CLK {clk/1e6:g} MHz ---")
        self.gen.set_freq(1, clk)
        target = self.args.density_hits * 256 * 1.15
        hist = np.zeros(256, int)
        t0, k, spc = time.time(), 0, 0.0
        while hist.sum() < target:
            try:
                codes, spc = self.capture_codes(PERIODS, max_captures=1,
                                                save_tag=f"density_{clk/1e6:g}MHz" if k == 0 else None)
            except TopReached:
                print("  code-density stage ended by shoot-through (WaveGen off); data so far is kept")
                break
            k += 1
            # a live ADC sees the triangle sweep the range twice per capture; a frozen one shows one code
            if codes.size and codes.min() == codes.max() and codes[0] not in (0, 255):
                print(f"  capture {k}: every period is code {codes[0]}: frozen, {(time.time()-t0)/60:.1f} min "
                      f"into this stage. Capture discarded.")
                self.recover(f"density_{clk/1e6:g}MHz")
                continue
            hist += np.bincount(codes, minlength=256)
            if k % 50 == 0:
                done = hist.sum() / target
                eta = (time.time() - t0) * (1 - done) / max(done, 1e-6)
                print(f"  {hist.sum():6d} periods; codes 1-254 have at least {hist[1:255].min()} hits; "
                      f"{eta/60:.0f} min left")
            if k % 5 == 0:
                self.guard()
        self.log({"stage": "density", "n": self.n, "adc_clk": clk, "v_set": None, "v_in": None,
                  "v_supply2": None, "i_supply2": None, "periods": int(hist.sum()), "samples_per_count": spc,
                  "code_mean": None, "code_std": None,
                  "hist": ";".join(f"{i}:{hist[i]}" for i in np.nonzero(hist)[0]),
                  "files": "", "time": time.time()})
        print(f"  done: {hist.sum()} periods in {(time.time()-t0)/60:.1f} min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no instruments: simulated chip and bench")
    ap.add_argument("--clocks", type=float, nargs="+", default=ADC_CLKS, help="ADC_CLK values in Hz (default 5e6 2e7; the first is used for the check and coarse scan)")
    ap.add_argument("--kp", type=int, default=128, help="Kp programmed in the GUI (64 or more; default 128)")
    ap.add_argument("--window", type=float, nargs=2, metavar=("V_LOW", "V_HIGH"),
                    help="skip the coarse scan and use this input range")
    ap.add_argument("--fine-step", type=float, default=FINE_STEP, help="fine step in V (default 0.002)")
    ap.add_argument("--density", action="store_true", help="add the code-density test (WaveGen into the buffer input)")
    ap.add_argument("--density-hits", type=int, default=DENSITY_HITS, help="hits per code for --density (default 100)")
    ap.add_argument("--no-fine", action="store_true", help="skip the fine DC sweep")
    ap.add_argument("--allow-current", action="store_true", help="do not stop when the ADC input source carries current")
    ap.add_argument("--no-analyze", action="store_true")
    args = ap.parse_args()
    if args.kp < 64:
        sys.exit("Kp must be 64 or more so that every code has its own duty count")
    if args.dry_run:
        args.fine_step = max(args.fine_step, 0.002)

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
            for clk in args.clocks:
                if not run.wg_on:
                    print("WaveGen is off after a shoot-through: skipping the remaining density runs")
                    break
                run.density(clk)
        print("\nAll stages done.")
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
