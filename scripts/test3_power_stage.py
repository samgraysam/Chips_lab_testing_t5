r"""
test3_power_stage.py - Test 3: power stage open loop. VOUT against duty and load,
switch resistance (high and low side), efficiency, output ripple.

Chip state. OFF_EN HIGH and OFF_DATA low, so the controller sees code 0 and,
with Ki = 0 and Kp = 128, the Test 1 law gives
    c = 2 x SP,   HI_PWM on 2 x SP - 1 counts of 512,   D = (2 SP - 1) / 512
PWM_CLK 20 MHz -> fsw = 39.06 kHz. ADC_CLK 5 MHz (keeps the PI updating; the
ADC itself is not used).

Why the order matters. The output filter (44.2 uH, ~105 uF at 1 kHz) has
sqrt(L/C) = 0.65 ohm and little damping, so a duty step of dV draws a peak
inductor current of up to dV / 0.65 ohm. A reset drops the duty to 0 and the
release jumps it straight back (0 -> 90 % would be ~2 A). So:
  * the freeze / reset / program sequence runs ONCE, before PWM_CLK starts;
  * after that each duty point is only "new setpoint, Send, PROG_LOAD"
    (no reset, no freeze; Ki = 0 keeps the integrator at zero);
  * the ladder never steps by more than 20 % (0.28 V, ~0.4 A peak):
        10 -> 30 -> 50 -> 70 -> 90 -> 80 -> 60 -> 40 -> 20 %   then 0
    Neighbouring duties come from opposite legs, so drift shows as a zig-zag.

At each duty the e-load steps 0, 25, 50, 100, 150, 200, 300, 400, 500 mA
(--max-load). Raising the load stops early at a duty if VOUT falls below half
of D x VDD or 80 mV, if the e-load cannot sink the current asked for, or if
the chip dissipates more than --max-loss (0.5 W). Per point: DMM VOUT, supply
V and I, e-load V and I, and one scope capture (about 10 periods) reduced to
HI_PWM duty, VSW plateaus (high side on / low side on), VDD at the board while
the high side conducts, bootstrapped gate level and VOUT ripple. Raw waveforms
and a screenshot are saved at 0 mA, 200 mA and the top load of every duty.

Upsets are paused, not avoided: if VDD drops (supply in current limit or its
over-current protection tripped) the script powers down in the safe order,
waits for you, restarts the converter the same gentle way, walks the ladder
back up in 20 % steps and repeats the point.

Board: 44.2 uH inductor fitted (W7-W8 wire in), e-load on J5 (+) / J6 (-),
    JP9 open, OFF_DATA low (JP7 in, or supply output 2 left at 0 V).
    Supply output 1 to J1/J2 (VDD 1.40 V, 1 A current limit, no over-current trip).
    DMM on the VOUT test point.
--wire-out-start: power up with the W7-W8 wire out, and fit it when the script
    asks (PWM_CLK running, duty frozen at 0: the low side holds VSW at 0 V and VOUT
    is 0 V, so nothing flows). Use it if the high side is on at power-up.
    Generator CH1 -> J11 (ADC_CLK 5 MHz), CH2 -> J9 (PWM_CLK 20 MHz).
    Scope: CH1 HI_PWM, CH2 VSW, CH3 VOUT (AC-coupled by the script), CH4 the
    1.4V test point (VDD at the board). Spring ground tips at the nearest black
    test point.
GUI v3.5: OE ON, ADC_CLK Off/External, PROG_CLK 1 MHz, PROG_LOAD 10 us, OFF_EN HIGH.
    The script asks for each step.

Run:   python scripts\test3_power_stage.py --dry-run
       python scripts\test3_power_stage.py
Data:  data\test3\<date_time>\ ; analyze_test3.py makes Figure 10 and the zip.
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
I_LIMIT, OVP = 1.0, 1.60        # VDD output: ~0.5 A at 90 % / 500 mA; a latch pulls it into the limit
VDD_DROP = 0.030                # V below VDD at the supply = current limit / latched
NOLOAD_I_MAX = 0.10             # A into VDD at no load: more means shoot-through
VDD_CH, AUX_CH = 1, 2
PWM_CLK, ADC_CLK = 20e6, 5e6
KP, KI = 128, 0
LADDER = [26, 77, 128, 179, 230, 205, 154, 102, 51]   # SP: 10 30 50 70 90 80 60 40 20 %
MAX_SP_STEP = 52                # about 20 % of duty per GUI step at most
LOADS = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
SAVE_LOADS = (0.0, 0.20)        # plus the top load reached at each duty
MAX_LOSS = 0.5                  # W dissipated in the chip before raising the load stops
V_MIN = 0.080                   # V: below this the e-load stops regulating
SETTLE_S = 0.7
L_H, Z0 = 44.2e-6, 0.65         # inductor; sqrt(L/C) of the output filter
DUTY_TOL = 2.0                  # counts: GUI step check
VOUT_TOL = 0.10                 # V at no load against D x VDD
PTS = 100000                    # points per channel fetched (250 us window)
V_DIV = {1: 0.5, 2: 0.25, 3: 0.010, 4: 0.050}
OFFSET = {1: 1.4, 2: 0.6, 3: 0.0, 4: 1.40}
COUPLING = {1: "DC", 2: "DC", 3: "AC", 4: "DC"}
LABELS = {1: "HI_PWM", 2: "VSW", 3: "VOUT ac", 4: "VDD"}
BOARD = {"L_uH": 44.2, "L_Rs_40kHz_mohm": 168, "L_DCR_mohm": 120,
         "C_bank": {"1kHz_1.4V": [105e-6, 0.179], "20Hz_1.4V": [123e-6, 12.4],
                    "40kHz_1.4V": [61e-6, 0.0789], "40kHz_0.2V": [62e-6, 0.0788]}}


def duty_of(sp):
    return max(2 * sp - 1, 0) / 512


def fmt(x, scale=1, unit="", nd=3):
    return "?" if x is None else f"{x*scale:.{nd}f} {unit}".strip()


class Stop(Exception):
    pass


class Latched(Exception):
    pass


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


def reduce_capture(v1, v2, v3, v4, dt):
    """One capture -> numbers. Windows come from the HI_PWM edges: high side on = HI_PWM high
    minus 3 counts at each end; low side on = from 3 counts after HI_PWM falls to 4 counts
    before it rises (clear of both dead times and the ringing)."""
    cs = (1 / PWM_CLK) / dt                       # samples per count
    out = {"periods": 0}
    p2, p98 = np.percentile(v1, [2, 98])
    out["ripple_pp"] = float(np.percentile(v3, 99.9) - np.percentile(v3, 0.1))
    out["vdd_board"] = float(v4.mean())
    if p98 - p2 < 0.5:                            # not switching
        out["duty_meas"] = 0.0 if p98 < 0.7 else 512.0
        return out
    hi = v1 > (p2 + p98) / 2
    rise = np.flatnonzero(~hi[:-1] & hi[1:]) + 1
    fall = np.flatnonzero(hi[:-1] & ~hi[1:]) + 1
    hs, ls = np.zeros(len(v1), bool), np.zeros(len(v1), bool)
    widths, segs = [], []
    spp = int(512 * cs)
    for r in rise:
        f = fall[fall > r]
        if not f.size:
            break
        f = f[0]
        r2 = rise[rise > f]
        widths.append((f - r) / cs)
        a, b = int(r + 3 * cs), int(f - 3 * cs)
        if b > a:
            hs[a:b] = True
        if r2.size:
            a, b = int(f + 3 * cs), int(r2[0] - 4 * cs)
            if b > a:
                ls[a:b] = True
        if r + spp <= len(v3):
            segs.append(v3[r:r + spp])
    out["periods"] = len(widths)
    out["duty_meas"] = float(np.median(widths)) if widths else None
    if hs.any():
        out["vsw_high"] = float(v2[hs].mean())
        out["vdd_hs"] = float(v4[hs].mean())
        out["hi_gate"] = float(v1[hs].mean())
    if ls.any():
        out["vsw_low"] = float(v2[ls].mean())
    if len(segs) >= 2:      # period-averaged VOUT, 0.5 us smoothing removes the switching-edge spikes
        fold = np.mean(segs, axis=0)
        w = max(int(0.5e-6 / dt), 1)
        ext = np.concatenate([fold[-w:], fold, fold[:w]])
        sm = np.convolve(ext, np.ones(w) / w, mode="same")[w:-w]
        out["ripple_fold_pp"] = float(sm.max() - sm.min())
        out["ripple_spike"] = float(np.max(np.abs(fold - sm)))
    return out


class Run:
    FIELDS = ["stage", "n", "step", "sp", "duty_set", "duty_meas", "i_set", "i_load", "v_eload", "vout",
              "vdd_sup", "i_in", "p_in", "p_out", "eff", "loss", "vdd_board", "vdd_hs", "vsw_high", "vsw_low",
              "hi_gate", "ripple_pp", "ripple_fold_pp", "ripple_spike", "periods", "note", "files", "time"]

    def __init__(self, args):
        self.args, self.dry = args, args.dry_run
        if self.dry:
            ins._SIM_BUCK.update(on=True, running=False, sp=0, iload=0.0, eload_on=False, pts=args.pts)
        self.out = bl.DATA_DIR / "test3" / (bl.run_stamp() + ("_dry" if self.dry else ""))
        self.out.mkdir(parents=True, exist_ok=True)
        self.rm, self.b = ins.open_bench(("supply", "generator", "scope", "dmm", "eload"), sim=self.dry)
        self.sup, self.gen, self.sc = self.b["supply"], self.b["generator"], self.b["scope"]
        self.dmm, self.el = self.b["dmm"], self.b["eload"]
        self.points = self.out / "points.csv"
        self.loads = [x for x in args.loads if x <= args.max_load + 1e-9]
        self.n = 0
        self.step = 0
        self.sp = 0                 # setpoint now in the chip
        self.running = False        # PWM_CLK on and the duty released
        self.vdd_on = False
        self.eload_on = False
        self.counts = {"latched": 0, "precheck_warning": 0, "gui_redo": 0}
        print(f"Saving to {self.out}")

    # ---------------- bookkeeping ----------------
    def write_meta(self):
        meta = {"test": "test3_power_stage", "dry_run": self.dry,
                "settings": {"VDD": VDD, "PWM_CLK": PWM_CLK, "ADC_CLK": ADC_CLK, "KP": KP, "KI": KI,
                             "ladder": self.args.sps, "loads": self.loads, "max_loss": self.args.max_loss,
                             "duty_law": "HI_PWM on 2*SP-1 counts of 512", "I_LIMIT": I_LIMIT},
                "board": BOARD, "events": self.counts,
                "instruments": {k: v.idn for k, v in self.b.items()}}
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))

    def log(self, row):
        new = not self.points.exists()
        with open(self.points, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, restval="", extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def event(self, kind, note=""):
        self.log({"stage": kind, "n": self.n, "step": self.step, "sp": self.sp, "note": note, "time": time.time()})
        self.write_meta()

    def gui_sp(self, sp, why=""):
        if self.dry:
            ins._SIM_BUCK["sp"] = sp
        ask(f"GUI: Setpoint = {sp}  (Kp {KP} and Ki {KI} stay as they are)  ->  'Send to shift register', "
            f"then 'PROG_LOAD'.\n  No reset and no PID_FRZ.  Duty goes from {duty_of(self.sp)*100:.1f} % to "
            f"{duty_of(sp)*100:.1f} %{why}.", self.dry)
        self.sp = sp

    # ---------------- instruments ----------------
    def supply_avg(self, n=3):
        vs, is_ = [], []
        for _ in range(n):
            v, i = self.sup.read(VDD_CH)
            if v is not None:
                vs.append(v)
            if i is not None:
                is_.append(i)
        return (float(np.mean(vs)) if vs else None), (float(np.mean(is_)) if is_ else None)

    def eload_set(self, amps):
        if amps <= 0:                       # input off; the setting is left alone
            if self.eload_on:
                self.el.off()
                self.eload_on = False
            return
        self.el.set_current(amps)
        if not self.eload_on:
            self.el.on()
            self.eload_on = True

    def capture(self, save_tag=None):
        self.sc.digitize([1, 2, 3, 4])
        fetched = {ch: self.sc.fetch(ch, self.args.pts) for ch in (1, 2, 3, 4)}
        vs = [to_volts(*fetched[ch]) for ch in (1, 2, 3, 4)]
        res = reduce_capture(vs[0][0], vs[1][0], vs[2][0], vs[3][0], vs[0][1])
        if save_tag:
            self.sc.save_waveforms([1, 2, 3, 4], str(self.out / save_tag), fetched=fetched)
            self.sc.screenshot(self.out / f"{save_tag}.png")
        return res

    def scope_view(self):
        sc = self.sc
        sc.high_res()
        for ch in (1, 2, 3, 4):
            sc.channel(ch, LABELS[ch], v_div=V_DIV[ch], offset=OFFSET[ch], coupling=COUPLING[ch], bwl=(ch == 3))
        sc.timebase(25e-6)                     # 250 us: about 10 switching periods
        sc.trigger(1, 1.4, "POSitive", "AUTO")
        sc.run()

    # ---------------- safety ----------------
    def guard(self, i_set=0.0, v=None, i=None):
        if v is None:
            v, i = self.supply_avg(1)
        if v is None or v < VDD - VDD_DROP:
            raise Latched(f"VDD at the supply {fmt(v, 1, 'V', 3)} (current limit or protection tripped), "
                          f"{fmt(i, 1e3, 'mA', 0)}")
        if i is not None and i > 0.95 * I_LIMIT:
            raise Latched(f"VDD current {i*1e3:.0f} mA, at the {I_LIMIT*1e3:.0f} mA limit")
        if i_set == 0 and i is not None and i > NOLOAD_I_MAX and self.running:
            raise Latched(f"VDD current {i*1e3:.0f} mA with no load (shoot-through?)")

    def vsw_avg(self):
        r = self.sc.q(":MEASure:VAVerage? CHANnel2", timeout_ms=5000)
        v = bl.num(r)
        return None if (v is None or abs(v) > 1e30) else v

    def vout_precheck(self, when):
        v = self.dmm.read()
        print(f"  VOUT {when}: {fmt(v, 1, 'V', 4)}")
        if v is not None and v > 0.10:
            self.counts["precheck_warning"] += 1
            self.event("precheck_warning", f"VOUT {v:.3f} V {when}")
            ask(f"VOUT is {v:.3f} V {when}: the high side looks ON while PWM_CLK is off.\n"
                f"When the low side turns on, the output caps discharge through the inductor:\n"
                f"peak about {v/Z0:.1f} A (undamped). Safer: stop now (q) and rerun with --wire-out-start\n"
                f"(the script has you fit the wire once the low side holds VSW at 0 V).", self.dry,
                "c = continue anyway | q = stop")
        return v

    def all_off(self):
        """Safe order: e-load, PWM_CLK, ADC_CLK, VDD."""
        for f in (lambda: self.eload_set(0), lambda: self.gen.off(2), lambda: self.gen.off(1),
                  lambda: self.sup.off(VDD_CH)):
            try:
                f()
            except Exception as e:  # noqa: BLE001
                print("  warning:", e)
        self.running = self.vdd_on = False
        if self.dry:
            ins._SIM_BUCK.update(running=False, sp=0)

    # ---------------- converter start ----------------
    def vdd_up(self):
        """VDD on with current limiting only (no over-current trip): charging the board at power-up
        tripped the protection on 12/11. Stops with the reason if VDD does not come up."""
        self.sup.setup(VDD_CH, VDD, I_LIMIT, OVP, ocp=False)
        self.sup.on(VDD_CH)
        self.vdd_on = True
        for _ in range(6):                     # 1.5 s at most: a short would sit in the limit
            time.sleep(0.25)
            v, i = self.supply_avg(1)
            if v is not None and v > VDD - VDD_DROP and (i is None or i < 0.95 * I_LIMIT):
                print(f"  VDD up: {v:.3f} V, {fmt(i, 1e3, 'mA', 1)}")
                return
        trips = self.sup.tripped(VDD_CH)
        self.sup.off(VDD_CH)
        self.vdd_on = False
        raise ins.BenchError(
            f"VDD did not come up: {fmt(v, 1, 'V', 3)}, {fmt(i, 1e3, 'mA', 0)}"
            + (f", {' and '.join(trips)} protection tripped" if trips else ", no protection tripped (in current limit)")
            + ". With PWM_CLK off, a high side stuck on charges VOUT through the inductor at power-up. "
              "Rerun with --wire-out-start (inductor wire out until the low side holds VSW at 0 V).")

    def start_converter(self, first_sp):
        """VDD, ADC_CLK, GUI program with PID_FRZ held, PWM_CLK (duty 0), release -> first duty."""
        if self.args.wire_out_start:
            ask("Remove the W7-W8 wire (inductor out) before VDD comes on.", self.dry)
        self.vdd_up()
        self.guard()
        self.gen.on(1)
        time.sleep(0.3)
        if self.args.wire_out_start:
            print(f"  VSW with VDD and ADC_CLK on, PWM_CLK off: {fmt(self.vsw_avg(), 1, 'V', 3)} "
                  "(about VDD = high side on, about 0 V = low side on)")
        else:
            self.vout_precheck("with VDD and ADC_CLK on, PWM_CLK off")
        ask("GUI (v3.5, Board over USB):\n"
            "  1. Logic level OE ON.  ADC_CLK: Off / External.  PROG_CLK 1 MHz.  PROG_LOAD period 10 us.\n"
            "  2. OFF_EN HIGH (OFF_DATA low -> code 0).\n"
            "  3. PID_FRZ HIGH.  PYNQ SW0 down, then up.\n"
            f"  4. Kp = {KP}, Ki = {KI}, Setpoint = {first_sp}: 'Send to shift register', then 'PROG_LOAD'.\n"
            "  5. LEAVE PID_FRZ HIGH for now (PWM_CLK is still off).", self.dry)
        self.sp = first_sp
        if self.args.wire_out_start:
            print(f"  VSW after the reset, PWM_CLK still off: {fmt(self.vsw_avg(), 1, 'V', 3)}")
        else:
            self.vout_precheck("after the reset and programming, PWM_CLK still off")
        self.gen.on(2)
        time.sleep(0.5)
        r = self.capture()
        vout = self.dmm.read()
        print(f"  PWM_CLK on, frozen: HI_PWM on {fmt(r.get('duty_meas'), 1, 'counts', 1)}, VOUT {fmt(vout, 1, 'V', 4)}")
        if (r.get("duty_meas") or 0) > 1.5:
            ask("HI_PWM is switching although PID_FRZ should be HIGH. Check PID_FRZ in the GUI.\n"
                "If the duty is small (under 20 %) it is safe to carry on.", self.dry, "c = continue | q = stop")
        if self.args.wire_out_start:
            vsw = self.vsw_avg()
            print(f"  VSW with PWM_CLK on, frozen: {fmt(vsw, 1, 'V', 3)}")
            if vsw is not None and vsw > 0.1:
                ask(f"VSW averages {vsw:.2f} V, not about 0 V: the low side is not holding the switch node low.\n"
                    "Fitting the wire now would charge VOUT through the inductor.", self.dry,
                    "c = fit it anyway | q = stop")
            ask("Fit the W7-W8 wire now. The low side holds VSW at 0 V and VOUT is at 0 V, so no current flows.",
                self.dry)
        if self.dry:
            ins._SIM_BUCK.update(running=True, sp=first_sp)
        ask(f"GUI: PID_FRZ LOW.  The duty steps from 0 to {duty_of(first_sp)*100:.1f} %.", self.dry)
        self.running = True
        time.sleep(0.5)
        self.guard()
        self.verify(first_sp)

    def verify(self, sp):
        """Check that the GUI step took: HI_PWM duty count and the no-load VOUT."""
        while True:
            time.sleep(0.4)
            r = self.capture()
            vout = self.dmm.read()
            want = 2 * sp - 1
            got = r.get("duty_meas")
            vin = r.get("vdd_board") or VDD
            ok_d = got is not None and abs(got - want) <= DUTY_TOL
            ok_v = vout is not None and (self.eload_on or abs(vout - duty_of(sp) * vin) <= VOUT_TOL)
            print(f"  SP {sp}: HI_PWM on {fmt(got, 1, '', 1)} counts (expected {want}), VOUT {fmt(vout, 1, 'V', 4)} "
                  f"(D x VDD = {duty_of(sp)*vin:.3f} V)")
            if ok_d and ok_v:
                return
            self.counts["gui_redo"] += 1
            self.event("gui_mismatch", f"duty {got} vs {want}, VOUT {vout}")
            a = ask("That does not match. Check the GUI fields (Kp 128, Ki 0, the setpoint) and send again.\n"
                    "If programming while running does not take, use PID_FRZ HIGH -> Send + PROG_LOAD -> PID_FRZ LOW\n"
                    "(still no reset).", self.dry, "Enter = sent again, check | c = carry on anyway | q = stop")
            if a == "c" or self.dry:
                return

    def climb_to(self, target):
        """After a restart at the first setpoint: walk up/down to target in steps of <= 20 %."""
        while self.sp != target:
            nxt = self.sp + int(np.clip(target - self.sp, -MAX_SP_STEP, MAX_SP_STEP))
            self.gui_sp(nxt, " (walking back to the point)")
            self.guard()
            self.verify(nxt)

    def power_cycle(self, reason, target_sp):
        self.counts["latched"] += 1
        print(f"\n  LATCHED ({reason}) at SP {self.sp}: powering down in the safe order.")
        self.event("latched", reason)
        self.all_off()
        ask("Everything is off (e-load, clocks, VDD). Reset whatever else you need to (PYNQ, board)."
            + (" The script will ask you to take the W7-W8 wire out before power-up." if self.args.wire_out_start else ""),
            self.dry, "Enter = power back up | q = stop")
        self.start_converter(self.args.sps[0])
        self.climb_to(target_sp)

    # ---------------- measurement ----------------
    def measure(self, sp, i_set, save=False):
        for attempt in range(3):
            try:
                return self._measure(sp, i_set, save)
            except Latched as e:
                self.power_cycle(str(e), sp)
        print(f"  point SP {sp}, {i_set*1e3:.0f} mA skipped after 3 tries")
        self.event("skipped", f"{i_set}")
        return None

    def _measure(self, sp, i_set, save):
        self.eload_set(i_set)
        time.sleep(SETTLE_S)
        vout = self.dmm.read()
        v_in, i_in = self.supply_avg(3)
        self.guard(i_set, v_in, i_in)
        v_el, i_el = self.el.read() if (self.eload_on or self.dry) else (None, 0.0)
        if not self.eload_on:
            i_el = 0.0
        self.n += 1
        tag = f"d{duty_of(sp)*100:04.1f}_i{i_set*1e3:03.0f}mA_{self.n:03d}" if save else None
        r = self.capture(tag)
        self.guard(i_set)
        p_in = v_in * i_in if (v_in is not None and i_in is not None) else None
        p_out = vout * i_el if (vout is not None and i_el is not None) else None
        row = {"stage": "point", "n": self.n, "step": self.step, "sp": sp, "duty_set": 2 * sp - 1,
               "i_set": i_set, "i_load": i_el, "v_eload": v_el, "vout": vout, "vdd_sup": v_in, "i_in": i_in,
               "p_in": p_in, "p_out": p_out,
               "eff": (p_out / p_in) if (p_in and p_out is not None and i_set > 0) else None,
               "loss": (p_in - p_out) if (p_in is not None and p_out is not None) else None,
               "files": tag or "", "time": time.time()}
        row.update({k: r.get(k) for k in ("duty_meas", "vdd_board", "vdd_hs", "vsw_high", "vsw_low", "hi_gate",
                                          "ripple_pp", "ripple_fold_pp", "ripple_spike", "periods")})
        notes = []
        if i_set > 0 and i_el is not None and abs(i_el - i_set) > max(0.005, 0.03 * i_set):
            notes.append("eload_short")
        if vout is not None and i_set > 0 and (vout < V_MIN or vout < 0.5 * duty_of(sp) * VDD):
            notes.append("droop_limit")
        if row["loss"] is not None and row["loss"] > self.args.max_loss:
            notes.append("loss_limit")
        row["note"] = ";".join(notes)
        self.log(row)
        return row

    def duty_point(self, sp):
        """All loads at one duty, lowest first; raising stops at the first limit."""
        top = None
        rows = []
        for k, i_set in enumerate(self.loads):
            save = any(abs(i_set - s) < 1e-9 for s in SAVE_LOADS) or k == len(self.loads) - 1
            r = self.measure(sp, i_set, save)
            if r is None:
                continue
            rows.append(r)
            top = r
            print(f"    {i_set*1e3:5.0f} mA: VOUT {fmt(r['vout'], 1, 'V', 4)}  in {fmt(r['i_in'], 1e3, 'mA', 1)}  "
                  f"eff {fmt(r['eff'], 100, '%', 1)}  loss {fmt(r['loss'], 1e3, 'mW', 1)}  "
                  f"HS {fmt(r['vsw_high'], 1, 'V', 3)} / LS {fmt(r['vsw_low'], 1e3, 'mV', 1)}  "
                  f"ripple {fmt(r['ripple_fold_pp'], 1e3, 'mV', 1)}" + (f"  [{r['note']}]" if r["note"] else ""))
            if r["note"]:
                print(f"    raising the load stops at this duty ({r['note']})")
                if not r["files"]:   # keep the waveforms of the top point
                    tag = f"d{duty_of(sp)*100:04.1f}_i{i_set*1e3:03.0f}mA_top"
                    self.capture(tag)
                break
        self.eload_set(0)
        return rows, top

    def end_converter(self):
        """Duty to 0 through the GUI, then clocks and VDD off."""
        self.eload_set(0)
        if self.running and not self.dry:
            try:
                ask(f"Wind the output down: GUI Setpoint = 0 (Kp {KP}, Ki {KI}) -> 'Send to shift register', "
                    f"then 'PROG_LOAD'.\n(Stopping the clocks with the duty high could leave a switch on with the "
                    f"output charged.)", self.dry, "Enter = done (or to skip) | q = skip")
            except Stop:
                pass
            time.sleep(0.5)
            print(f"  VOUT {fmt(self.dmm.read(), 1, 'V', 4)}")
        if self.dry:
            ins._SIM_BUCK.update(sp=0)

    def shutdown(self, power_off):
        print("\nShutting down: e-load off, PWM_CLK off, ADC_CLK off" + (", VDD off" if power_off else ""))
        steps = [lambda: self.eload_set(0), lambda: self.gen.off(2), lambda: self.gen.off(1)]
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

    # ---------------- top level ----------------
    def setup(self):
        print("\n--- Setup ---")
        if not self.dry:
            print("Board: 44.2 uH inductor in (W7-W8 wire in), e-load on J5/J6, JP9 open, OFF_DATA low.\n"
                  "DMM on VOUT. Scope CH1 HI_PWM, CH2 VSW, CH3 VOUT, CH4 1.4V test point.")
            if input("Hookup checked against the list at the top of this script? (y/n) ").strip().lower() != "y":
                raise Stop()
        self.el.off()
        self.el.setup_cc(max(self.loads))
        for ch in (1, 2):
            self.gen.off(ch)
        self.gen.setup_clock(1, ADC_CLK, VDD)
        self.gen.setup_clock(2, PWM_CLK, VDD)
        self.gen.off(1)
        self.gen.off(2)
        self.dmm.setup_dcv()
        self.scope_view()
        self.write_meta()

    def ladder(self):
        t0 = time.time()
        for k, sp in enumerate(self.args.sps):
            self.step = k
            if k > 0:
                if abs(sp - self.sp) > MAX_SP_STEP:
                    self.climb_to(sp)
                else:
                    self.gui_sp(sp)
                    self.guard()
                    self.verify(sp)
            print(f"\n--- Duty {duty_of(sp)*100:.1f} % (SP {sp}), step {k+1}/{len(self.args.sps)} ---")
            self.duty_point(sp)
            left = (time.time() - t0) / (k + 1) * (len(self.args.sps) - k - 1)
            print(f"  about {left/60:.0f} min left")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no instruments: simulated chip and bench")
    ap.add_argument("--sps", type=int, nargs="+", default=LADDER,
                    help="setpoints in order (default 26 77 128 179 230 205 154 102 51 = 10,30,...,90,80,...,20 %%)")
    ap.add_argument("--loads", type=float, nargs="+", default=LOADS, help="e-load currents in A, ascending")
    ap.add_argument("--max-load", type=float, default=0.5, help="A (default 0.5)")
    ap.add_argument("--max-loss", type=float, default=MAX_LOSS, help="W in the chip before raising the load stops")
    ap.add_argument("--pts", type=int, default=PTS, help="scope points per channel (default 100000)")
    ap.add_argument("--wire-out-start", action="store_true",
                    help="power up with the W7-W8 wire out; fit it once PWM_CLK runs with the duty frozen at 0")
    ap.add_argument("--no-analyze", action="store_true")
    args = ap.parse_args()
    if any(abs(b - a) > MAX_SP_STEP for a, b in zip(args.sps, args.sps[1:])):
        print("note: some ladder steps are bigger than 20 %; the script inserts intermediate setpoints")
    if duty_of(args.sps[0]) > 0.15:
        sys.exit("start the ladder at 15 % duty or less (the first step comes from 0)")
    if max(args.sps) > 240:
        sys.exit("keep SP at 240 or below (duty under ~94 %): the bootstrap needs the low side to switch")

    run = Run(args)
    power_off = True
    try:
        run.setup()
        run.start_converter(args.sps[0])
        ask("Check the scope: HI_PWM (CH1) and VSW (CH2) switching at about 39 kHz, VOUT ripple on CH3 (AC,\n"
            "10 mV/div), VDD on CH4 near the centre. Keep every trace on screen.", run.dry)
        run.ladder()
        run.end_converter()
        print("\nAll duties done. Events: " + ", ".join(f"{k} {v}" for k, v in run.counts.items()))
        run.write_meta()
    except Stop:
        print("\nStopped by user.")
        run.end_converter()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        try:
            run.end_converter()
        except Exception:  # noqa: BLE001
            pass
    except (ins.BenchError, Latched) as e:
        print(f"\nSTOPPED: {e}")
        run.end_converter()
    finally:
        run.shutdown(power_off)
        print(f"Data in {run.out}")
    if not args.no_analyze and run.points.exists():
        print("\nProcessing the data (Figure 10 and numbers)...")
        try:
            import analyze_test3
            analyze_test3.analyze(run.out)
        except Exception as e:  # noqa: BLE001
            print(f"Analysis failed ({e}). The data is safe; run: python scripts\\analyze_test3.py \"{run.out}\"")


if __name__ == "__main__":
    main()
