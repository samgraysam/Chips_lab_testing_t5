r"""
test2_adc.py - Test 2: SAR ADC transfer curve, DNL and INL, read through the duty cycle.

The ADC's 8-bit code has no pins, so it is read through the controller. Test 1
measured the controller law exactly:
    c = min(floor(Kp x (setpoint - code) / 64), 511)
    HI_PWM on for c - 1 counts, LO_PWM off for c + 2 counts (of 512).
With Kp = 64, Ki = 0, setpoint = 255 the /64 cancels, so c = 255 - code and
every code has its own duty count. LO_PWM switches for every code (off 2 to
257 counts), so it is the readout:
    code = 255 - (LO off-time in counts - 2)
HI_PWM is a cross-check (it is off for codes 254 and 255).

The script steps supply output 2 across the ADC input (0 V to VDD), reads the
true input with the DMM, takes one raw scope capture of about 50 switching
periods per point and turns every period into a code. Near a transition the
code flickers between two values; the fraction of periods at the upper code
locates the transition to a fraction of an LSB. The sweep runs at ADC_CLK =
1 MHz and again at 20 MHz. The GUI is set once at the start.

Chip GUI v3.5 (Board over USB), once at the start:
    Logic level OE ON, ADC_CLK "Off / External", PROG_CLK 1 MHz,
    PROG_LOAD period 10 us, OFF_EN LOW (the ADC drives the controller).
    PID_FRZ HIGH, SW0 down/up, program Kp 64 / Ki 0 / setpoint 255
    (Send to shift register, then PROG_LOAD), PID_FRZ LOW.
Board:
    inductor OUT, e-load disconnected, JP8 open (generator drives ADC_CLK),
    JP7 FITTED (the GUI holds OFF_DATA low; the ADC ignores it with OFF_EN low),
    JP9 OPEN (VOUT divider off the ADC input), JP1-JP6 fitted.
    Supply output 1 to J1 and J2 (VDD 1.4 V).
    Supply output 2 (+) straight to the ADC_IN_CHIP test point, (-) to ground.
    Generator CH1 -> J11 (ADC_CLK), CH2 -> J9 (PWM_CLK 20 MHz).
    DMM on ADC_IN_CHIP (the script asks for one VDD reading first).
Scope:
    CH1 HI_PWM, CH2 LO_PWM, CH3 ADC_IN_CHIP, CH4 ADC_CLK.

Run:
    python scripts\test2_adc.py --dry-run      (no instruments, simulated chip)
    python scripts\test2_adc.py
Data: data\test2\<date_time>\ (points.csv, run.json, raw captures every 32nd
point, screenshots), then scripts\analyze_test2.py makes Figure 9 and zips
the run to data\test2\<date_time>.zip, the file to send back.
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
I_LIMIT, I_ABORT, OVP = 0.400, 0.380, 1.60
VDD_CH, ADC_CH = 1, 2
ADC_ILIM = 0.100            # A on the ADC input output
ADC_OVP = 1.50              # V: the ADC input never goes above VDD
PWM_CLK = 20e6              # Hz -> fsw 39.06 kHz, 1 count = 50 ns
ADC_CLKS = [1e6, 20e6]      # one full sweep each
KP, KI, SP = 64, 0, 255
STEP_LSB = 0.25             # input step in LSB (1 LSB = VDD / 256 = 5.47 mV)
PERIODS = 50                # switching periods per capture
SETTLE_S = 0.05             # after each input step
SAVE_EVERY = 32             # raw waveforms + screenshot every Nth point
GUARD_EVERY = 25            # VDD / current check every Nth point
V_DIV = {1: 2.0, 2: 1.0, 3: 0.5, 4: 1.0}
OFFSET = {1: -4.6, 2: -0.3, 3: 0.85, 4: 3.7}   # V at screen centre (CH3: 0-1.4 V in the band below LO_PWM)
LABELS = {1: "HI_PWM", 2: "LO_PWM", 3: "ADC_IN_CHIP", 4: "ADC_CLK"}


def fmt(x, scale=1, unit="", nd=3):
    return "?" if x is None else f"{x*scale:.{nd}f} {unit}".strip()


class Stop(Exception):
    pass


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
    v = (raw - meta["y_reference"]) * meta["y_increment"] + meta["y_origin"]
    return v, meta["x_increment"]


def counts_per_period(v, dt, high=True):
    """On-time (high=True) or off-time in counts for each whole switching period. A window one
    period long holds exactly one on-time, so windows need no alignment to the edges."""
    period = 512 / PWM_CLK
    spp = period / dt
    n = int(len(v) // spp)
    if n < 1:
        return np.array([]), spp
    lo, hi = np.percentile(v, [2, 98])
    thr = (lo + hi) / 2 if hi - lo > 0.3 else 0.7
    idx = (np.arange(int(n * spp)) // spp).astype(int)
    frac = np.bincount(idx, weights=(v[: len(idx)] > thr).astype(float), minlength=n) / np.bincount(idx, minlength=n)
    on = frac * 512
    return (on if high else 512 - on), spp


class Run:
    def __init__(self, args):
        self.args, self.dry = args, args.dry_run
        if self.dry:  # simulated chip: fewer, shorter captures so a dry run takes a minute
            ins._SIM_DPWM.update(on=True, periods=10, spc=8)
            if args.step_lsb is None:
                args.step_lsb = 2.0
        if args.step_lsb is None:
            args.step_lsb = STEP_LSB
        self.out = bl.DATA_DIR / "test2" / (bl.run_stamp() + ("_dry" if self.dry else ""))
        self.out.mkdir(parents=True, exist_ok=True)
        self.rm, self.b = ins.open_bench(("supply", "generator", "scope", "dmm", "eload"), sim=self.dry)
        self.sup, self.gen, self.sc, self.dmm = (self.b["supply"], self.b["generator"],
                                                  self.b["scope"], self.b["dmm"])
        self.points = self.out / "points.csv"
        self.adc_on = False
        self.vdd_dmm = None
        self.n = 0
        print(f"Saving to {self.out}")

    def write_meta(self):
        meta = {"test": "test2_adc", "dry_run": self.dry,
                "settings": {"VDD": VDD, "VDD_dmm": self.vdd_dmm, "PWM_CLK": PWM_CLK, "ADC_CLKS": self.args.clocks,
                             "KP": KP, "KI": KI, "SP": SP, "STEP_LSB": self.args.step_lsb, "PERIODS": PERIODS},
                "readout": "code = 255 - (LO_PWM off counts - 2); HI cross-check code = 255 - (HI on counts + 1)",
                "instruments": {k: v.idn for k, v in self.b.items()}}
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))

    # ---------------- safety ----------------
    def guard(self):
        v, i = self.sup.read(VDD_CH)
        if i is not None and i > I_ABORT:
            raise ins.BenchError(f"supply current {i*1e3:.1f} mA is above {I_ABORT*1e3:.0f} mA")
        if v is not None and abs(v - VDD) > 0.05:
            raise ins.BenchError(f"VDD reads {v:.3f} V, expected {VDD} V")

    def adc_start(self):
        v, _ = self.sup.read(VDD_CH)
        if not self.dry and (v is None or abs(v - VDD) > 0.05):
            raise ins.BenchError("VDD is not on: the ADC input is not driven (it would back-power the chip)")
        self.sup.setup(ADC_CH, 0.0, ADC_ILIM, ADC_OVP)
        self.sup.on(ADC_CH)
        self.adc_on = True

    def set_input(self, volts):
        volts = min(max(volts, 0.0), VDD)      # never above VDD
        self.sup.set_volts(ADC_CH, volts)

    def shutdown(self, power_off):
        print("\nShutting down: PWM_CLK off, ADC_CLK off, ADC input to 0 V"
              + (" and off, VDD off" if power_off else ""))
        steps = [lambda: self.gen.off(2), lambda: self.gen.off(1)]
        if self.adc_on:
            steps.append(lambda: self.sup.set_volts(ADC_CH, 0.0))
            if power_off:
                steps.append(lambda: self.sup.off(ADC_CH))       # input off before VDD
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
            print("Board: inductor out, JP7 IN, JP8 open, JP9 OPEN, supply output 2 straight to ADC_IN_CHIP.")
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
        # one accurate VDD reading: the ideal transfer curve is scaled to it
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
            f"  4. Kp = {KP}, Ki = {KI}, Setpoint = {SP}: 'Send to shift register', then 'PROG_LOAD'.\n"
            "  5. PID_FRZ LOW.\n"
            "Nothing else changes in the GUI for the rest of the test.", self.dry)

    # ---------------- one point ----------------
    def measure(self, volts, adc_clk, save=False, sweep=""):
        self.set_input(volts)
        time.sleep(SETTLE_S)
        vin = self.dmm.read()
        offs, ons = [], []
        for _ in range(20):   # the scope may return fewer periods than the screen shows: capture again
            self.sc.digitize([1, 2])
            d2, m2 = self.sc.fetch(2)
            d1, m1 = self.sc.fetch(1)
            v2, dt = to_volts(d2, m2)
            v1, _ = to_volts(d1, m1)
            o2, spp = counts_per_period(v2, dt, high=False)
            o1, _ = counts_per_period(v1, dt, high=True)
            offs.append(o2)
            ons.append(o1)
            if sum(len(x) for x in offs) >= PERIODS:
                break
        off, on = np.concatenate(offs), np.concatenate(ons)
        codes = np.clip(np.rint(255 - (off - 2)), 0, 255).astype(int)
        codes_hi = 255 - (np.rint(on) + 1)
        hist = np.bincount(codes, minlength=256) if codes.size else np.zeros(256, int)
        nz = np.nonzero(hist)[0]
        self.n += 1
        tag = f"{sweep}_{self.n:04d}"
        if save:
            self.sc.save_waveforms([1, 2], str(self.out / tag), fetched={1: (d1, m1), 2: (d2, m2)})
            self.sc.screenshot(self.out / f"{tag}.png")
        valid_hi = on > 0.5   # HI_PWM is off for codes 254 and 255
        vsup, isup = self.sup.read(ADC_CH) if sweep == "check" or self.n % GUARD_EVERY == 0 else (None, None)
        row = {"sweep": sweep, "n": self.n, "adc_clk": adc_clk, "v_set": volts, "v_in": vin,
               "v_supply2": vsup, "i_supply2": isup,
               "periods": int(codes.size), "samples_per_count": spp / 512,
               "code_mean": float(codes.mean()) if codes.size else None,
               "code_std": float(codes.std()) if codes.size else None,
               "code_mean_hi": float(codes_hi[valid_hi].mean()) if valid_hi.any() else None,
               "hist": ";".join(f"{k}:{hist[k]}" for k in nz),
               "files": tag if save else "", "time": time.time()}
        new = not self.points.exists()
        with open(self.points, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if new:
                w.writeheader()
            w.writerow(row)
        return row

    def sanity(self):
        print("\n--- Check: 0 V and VDD at the ADC input ---")
        ok = True
        for volts, want in ((0.0, 0), (VDD, 255)):
            r = self.measure(volts, self.args.clocks[0], save=True, sweep="check")
            cm = r["code_mean"]
            print(f"  set {volts:.3f} V | supply output 2 reads {fmt(r['v_supply2'], 1, 'V', 4)}, "
                  f"{fmt(r['i_supply2'], 1e3, 'mA', 2)} | DMM {fmt(r['v_in'], 1, 'V', 4)} | code {fmt(cm, 1, '', 2)} "
                  f"(expected {want}) | {r['periods']} periods, {r['samples_per_count']:.1f} samples per count")
            if r["v_in"] is not None and abs(r["v_in"] - volts) > 0.02:
                print("  WARNING: the DMM does not read what was set. If supply output 2 reads the set voltage,\n"
                      "  the wire or the DMM is not on ADC_IN_CHIP. If it reads low with current near the limit,\n"
                      "  something on the board is holding the node (buffer output or a short): stop and check.")
                ok = False
            if cm is None or abs(cm - want) > 8:
                ok = False
            if r["samples_per_count"] < 4:
                print("  WARNING: under 4 samples per count; per-period codes may be off by one.")
        if not ok:
            print("  The codes are not 0 and 255. If they are reversed (about 255 at 0 V, 0 at VDD) the\n"
                  "  ADC output is inverted; the analysis handles that. Anything else: check OFF_EN LOW,\n"
                  "  the GUI settings and the ADC_IN_CHIP wiring before continuing.")
            if not self.dry and input("Continue with the sweep anyway? (y/n) ").strip().lower() != "y":
                raise Stop()

    def sweep(self, adc_clk):
        name = f"sweep_{adc_clk/1e6:g}MHz"
        print(f"\n--- Sweep at ADC_CLK = {adc_clk/1e6:g} MHz ---")
        self.gen.set_freq(1, adc_clk)
        time.sleep(0.5)
        lsb = (self.vdd_dmm or VDD) / 256
        vs = np.arange(0.0, VDD + 1e-9, self.args.step_lsb * lsb)
        t0 = time.time()
        for i, volts in enumerate(vs):
            if i % GUARD_EVERY == 0:
                self.guard()
            r = self.measure(float(volts), adc_clk, save=(i % SAVE_EVERY == 0 or i == len(vs) - 1), sweep=name)
            if i % 16 == 0 or i == len(vs) - 1:
                el = time.time() - t0
                eta = el / (i + 1) * (len(vs) - i - 1)
                print(f"  {i+1:4d}/{len(vs)}  input {fmt(r['v_in'], 1, 'V', 4)}  code {fmt(r['code_mean'], 1, '', 2)}"
                      f"  (+/- {fmt(r['code_std'], 1, '', 2)})   {eta/60:.0f} min left")
        self.set_input(0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no instruments: simulated chip and bench")
    ap.add_argument("--clocks", type=float, nargs="+", default=ADC_CLKS, help="ADC_CLK values in Hz (default 1e6 2e7)")
    ap.add_argument("--step-lsb", type=float, default=None, help="input step in LSB (default 0.25)")
    ap.add_argument("--skip-check", action="store_true", help="skip the 0 V / VDD check")
    ap.add_argument("--no-analyze", action="store_true")
    args = ap.parse_args()

    run = Run(args)
    power_off = True
    try:
        run.power_up()
        run.scope_view()
        ask("Check the scope: four traces stacked (HI_PWM, LO_PWM, ADC_IN_CHIP, ADC_CLK), about "
            f"{PERIODS} switching periods across the screen. Move traces up/down if you like; keep them on screen.",
            run.dry)
        run.gui_setup()
        if not args.skip_check:
            run.sanity()
        for clk in args.clocks:
            run.sweep(clk)
        print("\nAll sweeps done.")
        if not run.dry:
            power_off = input("Turn VDD off now? (Y/n) ").strip().lower() != "n"
    except Stop:
        print("\nStopped by user.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except ins.BenchError as e:
        print(f"\nSTOPPED for safety: {e}")
    finally:
        run.shutdown(power_off)
        print(f"Data in {run.out}")
    if not args.no_analyze and run.points.exists():
        print("\nProcessing the data (Figure 9 and numbers)...")
        try:
            import analyze_test2
            analyze_test2.analyze(run.out)
        except Exception as e:  # noqa: BLE001 - the data is already saved
            print(f"Analysis failed ({e}). The data is safe; run: python scripts\\analyze_test2.py \"{run.out}\"")


if __name__ == "__main__":
    main()
