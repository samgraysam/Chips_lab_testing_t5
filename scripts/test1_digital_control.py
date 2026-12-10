r"""
test1_digital_control.py - Test 1: programmer, PI controller and DPWM.
Includes Check A (power-up and quiescent current) at the start.

The script runs the bench instruments only. The chip is set by hand in the
GUI on the laptop: whenever a chip setting has to change, the script stops,
prints exactly what to set, and waits for Enter.

Chip GUI v3.5 on the laptop (Board over USB):
    Logic level OE ON, ADC_CLK "Off / External", PROG_CLK 1 MHz,
    PROG_LOAD period 10 us (the chip syncs PROG_LOAD to ADC_CLK, so at
    1 MHz ADC_CLK the 1 us default is too short), OFF_EN HIGH.
    OFF_EN HIGH makes the controller use OFF_DATA instead of the ADC. A
    constant level on OFF_DATA gives an all-0 or all-1 code; in between is
    not a valid logic level and is never used. v3.5 can only hold OFF_DATA
    low, so this script drives it from a supply output (--offdata-ch,
    default 2). Measured: OFF_DATA low = code 0 (error = setpoint), high =
    code 255. The main sweep uses low; two points use high. ARST follows PYNQ switch SW0 (down = reset) and
    reloads the chip's default Kp/Ki/setpoint, so SW0 is only used BEFORE
    programming, never after. Reset loads Kp 18 / Ki 2, so each new setting
    is: PID_FRZ HIGH, SW0 down/up, program, PID_FRZ LOW. PID_FRZ stops both the
    output update and the integral accumulation, so the default Ki can't wind
    up the integrator before the new values load.
Board state for this test:
    inductor OUT (W7-W8 wire removed), e-load disconnected,
    JP8 open (the generator drives ADC_CLK), JP1-JP6 fitted,
    JP7 REMOVED (disconnects the GUI's OFF_DATA so the supply can drive it).
Probes:
    CH1 HI_PWM, CH2 LO_PWM, CH3 PID_FRZ, CH4 VSW.
    DMM on the 1.4V test point. Supply output 1 to J1 and J2.
    Supply output 2 (+) through a 1 kohm series resistor to the OFF_DATA
    test point (chip side of JP7), (-) to a board ground test point.
    With --offdata-ch 0 the GUI drives OFF_DATA low (JP7 fitted, low-level points only).
    Generator CH1 -> carrier J11 (ADC_CLK), CH2 -> carrier J9 (PWM_CLK).

Phases (each can be run alone with --phase; every run starts with the power-up):
    power      VDD on, clocks on one at a time, quiescent current  (Check A)
    prop       Ki = 0, Kp x setpoint grid: duty, frequency, raw capture per point
    freq       PWM_CLK 1, 5, 20 MHz at one setting: fsw = PWM_CLK/512, dead time
    integral   Ki = 1, 2, 4: single long capture of the duty ramp after start

Usage (from the repo folder):
    python scripts\test1_digital_control.py --dry-run      # no instruments, checks the flow
    python scripts\test1_digital_control.py                 # full test
    python scripts\test1_digital_control.py --phase integral --start-step 2

Data: data\test1\<date_time>\  (points.csv, power.csv, raw waveforms, PNGs, run.json)
At the end the data is processed (scripts\analyze_test1.py): figures and
summary.txt go in <run>\analysis\, and the whole run is zipped to
data\test1\<date_time>.zip, which is the file to send back.
At the prompts: Enter = settings done as shown; type e.g. "kp=2 sp=100" if you
used different values; "s" skips the step; "q" stops safely.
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

# ---------------- settings ----------------
VDD = 1.40
I_LIMIT = 0.400        # A, supply output 1 (VDD)
I_ABORT = 0.380        # A, stop if exceeded
OVP = 1.60             # V
ADC_CLK = 1e6          # Hz  -> PI update 45.5 kHz
PWM_CLK = 20e6         # Hz  -> fsw 39.06 kHz
VDD_CH = 1

# Run 20261209_215842 measured Kp = 1, 2, 4, 8 with OFF_DATA low: OFF_DATA low acts as
# code 0, error = setpoint - code, and duty count = floor(Kp x error / 64) - 1 at every
# point. Kp 8 only reaches 30 counts (6 %), so this run covers the upper range, and
# Kp 255 checks what happens past 511 counts (clamp or wrap).
KPS = [16, 64, 128, 255]
SETPOINTS = [32, 64, 128, 192, 255]
OTHER_POINTS = [(255, 255), (255, 128)]   # OFF_DATA high: zero and -127 error at the largest Kp
OD_LOW, OD_HIGH = 0.0, VDD   # V on OFF_DATA, low / high level
OD_ILIM = 0.100              # A, current limit on the OFF_DATA output
OD_I_ABORT = 0.001           # A, a CMOS input draws ~0; more means JP7 still fitted or a short
FREQ_POINT = {"kp": 64, "ki": 0, "sp": 128}   # 127 counts, about 25 % duty
PWM_CLKS = [1e6, 5e6, 20e6]
KIS = [1, 2, 4]
RAMP_SP = 128
RAMP_TDIV = 1e-3       # s/div for the ramp capture (10 ms window); can change at the prompt
CYCLES_ON_SCREEN = 20  # PWM periods across the 10 divisions in the duty view
# Vertical layout: each trace in its own band (top to bottom CH1..CH4).
# offset = voltage at screen centre, so a trace's 0 V sits at -offset/scale divisions.
# HI_PWM is the bootstrapped high-side gate (swings to about 2 x VDD = 2.8 V), so CH1 runs at 2 V/div.
V_DIV = {1: 2.0, 2: 1.0, 3: 1.0, 4: 1.0}
BAND_OFFSET = {1: -4.6, 2: -0.3, 3: 1.7, 4: 3.7}   # V: 0 V at +2.3, +0.3, -1.7, -3.7 div


def fmt(x, scale=1, unit="", nd=3):
    return "?" if x is None else f"{x*scale:.{nd}f} {unit}".strip()


class Stop(Exception):
    pass


def ask(prompt, planned, dry):
    """Show a GUI instruction. Returns the settings actually used, or None to skip."""
    print("\n" + "=" * 70)
    print(prompt)
    if planned:
        print("   " + ", ".join(f"{k} = {v}" for k, v in planned.items()))
    print("Enter = done as shown | 'kp=2 sp=100' = what you used instead | s = skip | q = stop")
    if dry:
        print("> (dry run: Enter)")
        return dict(planned or {})
    r = input("> ").strip().lower()
    if r == "q":
        raise Stop()
    if r == "s":
        return None
    used = dict(planned or {})
    for tok in r.replace(",", " ").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                used[k.strip()] = float(v) if "." in v else int(v)
            except ValueError:
                used[k.strip()] = v
    return used


def gui_text(s):
    return ("In the GUI:\n"
            "  1. PID_FRZ HIGH (frozen).\n"
            "  2. PYNQ SW0 down, then up (reset; loads defaults Kp 18 / Ki 2, held by the freeze).\n"
            f"  3. Kp = {s['kp']}, Ki = {s['ki']}, Setpoint = {s['sp']}: 'Send to shift register', then 'PROG_LOAD'.\n"
            "  4. PID_FRZ LOW (running).  OFF_EN stays HIGH.")


class Run:
    def __init__(self, args):
        self.args = args
        self.dry = args.dry_run
        self.out = bl.DATA_DIR / "test1" / (bl.run_stamp() + ("_dry" if self.dry else ""))
        self.out.mkdir(parents=True, exist_ok=True)
        self.rm, self.b = ins.open_bench(("supply", "generator", "scope", "dmm", "eload"), sim=self.dry)
        self.sup, self.gen, self.sc, self.dmm = (self.b["supply"], self.b["generator"],
                                                  self.b["scope"], self.b["dmm"])
        self.points = self.out / "points.csv"
        self.od_on, self.od_level = False, 0
        self.main_od = 1 if args.main_od == "high" and args.offdata_ch else 0
        meta = {"test": "test1_digital_control", "dry_run": self.dry,
                "settings": {"VDD": VDD, "I_LIMIT": I_LIMIT, "ADC_CLK": ADC_CLK, "PWM_CLK": PWM_CLK},
                "instruments": {k: v.idn for k, v in self.b.items()},
                "start_signal": args.start_signal, "offdata_ch": args.offdata_ch, "main_od": args.main_od,
                "od_levels_v": [OD_LOW, OD_HIGH]}
        (self.out / "run.json").write_text(json.dumps(meta, indent=2))
        print(f"Saving to {self.out}")

    # ---------------- safety ----------------
    def guard(self):
        v, i = self.sup.read(VDD_CH)
        if i is not None and i > I_ABORT:
            raise ins.BenchError(f"supply current {i*1e3:.1f} mA is above {I_ABORT*1e3:.0f} mA")
        if v is not None and abs(v - VDD) > 0.05:
            raise ins.BenchError(f"VDD reads {v:.3f} V, expected {VDD} V (current limit hit?)")
        if self.od_on:
            self.check_od()
        return v, i

    # ---------------- OFF_DATA from the supply ----------------
    def od_start(self):
        """Turn the OFF_DATA output on at 0 V. Only ever with VDD already on."""
        ch = self.args.offdata_ch
        if not ch or self.od_on:
            return
        v, _ = self.sup.read(VDD_CH)
        if not self.dry and (v is None or abs(v - VDD) > 0.05):
            raise ins.BenchError("VDD is not on, so OFF_DATA is not driven (it would back-power the chip)")
        self.sup.setup(ch, OD_LOW, OD_ILIM, OVP)
        self.sup.on(ch)
        self.od_on, self.od_level = True, 0
        time.sleep(0.3)
        self.check_od()
        print(f"OFF_DATA driven by supply output {ch}: {OD_LOW:.2f} V")

    def set_od(self, level):
        """level 0 -> 0 V, 1 -> VDD."""
        if not self.args.offdata_ch:
            return
        self.od_start()
        if level == self.od_level:
            return
        volts = OD_HIGH if level else OD_LOW
        self.sup.set_volts(self.args.offdata_ch, volts)
        self.od_level = level
        time.sleep(0.3)
        self.check_od()
        print(f"Script set OFF_DATA = {volts:.2f} V")

    def check_od(self):
        v, i = self.sup.read(self.args.offdata_ch)
        want = OD_HIGH if self.od_level else OD_LOW
        if i is not None and i > OD_I_ABORT:
            raise ins.BenchError(f"OFF_DATA output draws {i*1e3:.2f} mA. Is JP7 still fitted? "
                                 "(the GUI's driver would be fighting the supply)")
        if v is not None and abs(v - want) > 0.05:
            raise ins.BenchError(f"OFF_DATA output reads {v:.3f} V, expected {want:.2f} V "
                                 "(current limit hit: JP7 fitted or a short?)")
        return v, i

    def shutdown(self, power_off):
        od = self.args.offdata_ch
        print("\nShutting down: PWM_CLK off, ADC_CLK off"
              + (", OFF_DATA output off, VDD off" if power_off else ", OFF_DATA set to 0 V"))
        od_off = (lambda: None) if not (od and self.od_on) else (
            (lambda: self.sup.off(od)) if power_off else (lambda: self.sup.set_volts(od, OD_LOW)))
        for f in (lambda: self.gen.off(2), lambda: self.gen.off(1), od_off,  # OFF_DATA before VDD
                  (lambda: self.sup.off(VDD_CH)) if power_off else (lambda: None),
                  self.sc.run):
            try:
                f()
            except Exception as e:  # noqa: BLE001 - keep shutting down
                print("  warning:", e)
        for d in self.b.values():
            d.local()
            d.close()

    # ---------------- scope presets ----------------
    def duty_tdiv(self, pwm_clk=PWM_CLK, cycles=CYCLES_ON_SCREEN):
        return cycles * (512 / pwm_clk) / 10

    def scope_pwm_view(self):
        sc = self.sc
        sc.high_res()
        for ch, label in ((1, "HI_PWM"), (2, "LO_PWM"), (3, self.args.start_signal), (4, "VSW")):
            sc.channel(ch, label, v_div=V_DIV[ch], offset=BAND_OFFSET[ch])
        sc.timebase(self.duty_tdiv())
        sc.trigger(1, 0.7, "POSitive", "AUTO")
        sc.setup_meas(1, 2)   # HI_PWM duty and frequency, LO_PWM duty
        sc.run()

    # ---------------- phases ----------------
    def phase_power(self):
        print("\n--- Power-up (Check A) ---")
        if not self.dry:
            if self.args.offdata_ch:
                print(f"OFF_DATA will be driven by supply output {self.args.offdata_ch}: "
                      "JP7 must be removed and output 2 wired through 1 kohm to the OFF_DATA test point.")
            r = input("Hookup checked against the list at the top of this script? (y/n) ").strip().lower()
            if r != "y":
                raise Stop()
        self.b["eload"].off()
        for ch in (1, 2):
            self.gen.off(ch)
        self.gen.setup_clock(1, ADC_CLK, VDD)
        self.gen.setup_clock(2, PWM_CLK, VDD)
        self.dmm.setup_dcv()
        self.sup.setup(VDD_CH, VDD, I_LIMIT, OVP)
        rows = []
        print(f"VDD on: {VDD} V, limit {I_LIMIT*1e3:.0f} mA")
        self.sup.on(VDD_CH)
        time.sleep(1.0)
        self.od_start()
        for label, action in [("clocks off", None),
                              ("ADC_CLK on", lambda: self.gen.on(1)),
                              ("ADC_CLK + PWM_CLK on", lambda: self.gen.on(2))]:
            if action:
                action()
                time.sleep(1.0)
            v, i = self.guard()
            vd = self.dmm.read()
            rows.append({"state": label, "vdd_supply": v, "i_supply": i, "vdd_dmm": vd})
            print(f"  {label:22s} supply {fmt(v, 1, 'V', 4)}, {fmt(i, 1e3, 'mA', 3)} | DMM {fmt(vd, 1, 'V', 4)}")
        with open(self.out / "power.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        self.scope_pwm_view()
        ask(f"Check the scope: high-res mode, about {CYCLES_ON_SCREEN} switching periods across the screen "
            f"({self.duty_tdiv()*1e6:.0f} us/div), and the four traces stacked top to bottom "
            "(HI_PWM, LO_PWM, PID_FRZ, VSW).\n"
            "You can move traces up/down or change V/div any time, as long as every trace stays fully on\n"
            "screen. Leave the time/div, trigger and acquisition mode to the script.", None, self.dry)
        ask("Set up the GUI (v3.5, Board over USB):\n"
            "  1. Logic level OE: ON.  ADC_CLK: Off / External.  PROG_CLK: 1 MHz.  PROG_LOAD period: 10 us.\n"
            "  2. PID_FRZ HIGH (frozen).  OFF_EN HIGH.  (OFF_DATA in the GUI does nothing with JP7 out.)\n"
            "  3. PYNQ SW0 down, then up (resets the chip and clears the integrator).\n"
            "After this, only touch SW0 when a prompt says to.", None, self.dry)

    def measure_point(self, step, s, phase, extra=None):
        self.guard()
        time.sleep(0.5)
        st = self.sc.stats(n_min=self.args.n_cycles, timeout=30)
        v, i = self.sup.read(VDD_CH)
        vod = self.sup.read(self.args.offdata_ch)[0] if self.od_on else None
        vd = self.dmm.read()
        tag = f"{phase}_{step:02d}"
        self.sc.digitize([1, 2, 4])
        self.sc.save_waveforms([1, 2, 4], str(self.out / tag))
        self.sc.screenshot(self.out / f"{tag}.png")
        self.sc.run()
        duty, dstd, dn = st.get("duty", (None, None, None))
        dlo, dlostd, _ = st.get("duty2", (None, None, None))
        fr = st.get("freq", (None, None, None))[0]
        row = {"phase": phase, "step": step, "kp": s.get("kp"), "ki": s.get("ki"),
               "sp": s.get("sp"), "off_data": s.get("od"), "v_offdata": vod, "adc_clk": ADC_CLK,
               "pwm_clk": (extra or {}).get("pwm_clk", PWM_CLK),
               "duty_pct": duty, "duty_std": dstd, "n": dn, "duty_lo_pct": dlo, "duty_lo_std": dlostd,
               "freq_hz": fr,
               "vdd_supply": v, "i_supply": i, "vdd_dmm": vd, "files": tag, "time": time.time()}
        new = not self.points.exists()
        with open(self.points, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if new:
                w.writeheader()
            w.writerow(row)
        dtxt = f"{duty:.3f} % (count {duty*5.12:.1f})" if duty is not None else "no edges"
        ltxt = f"{dlo:.3f} %" if dlo is not None else "no edges"
        ftxt = f"{fr/1e3:.3f} kHz" if fr else "?"
        print(f"  HI_PWM duty {dtxt} | LO_PWM duty {ltxt} | fsw {ftxt} | VDD {fmt(vd, 1, 'V', 4)}")
        if duty is not None and dlo is not None:
            dead = (1 - duty / 100 - dlo / 100) * 512 / row["pwm_clk"]
            print(f"  both off (dead time, sum of the two edges per period): {dead*1e9:.1f} ns")
        if fr and abs(fr - row["pwm_clk"] / 512) / (row["pwm_clk"] / 512) > 0.02:
            print("  NOTE: switching frequency is not PWM_CLK/512. Check the PWM_CLK cable.")

    def phase_prop(self):
        print("\n--- Proportional sweep (Ki = 0) ---")
        main = self.main_od
        steps = ([{"kp": kp, "ki": 0, "sp": sp, "od": main} for kp in KPS for sp in SETPOINTS]
                 + [{"kp": kp, "ki": 0, "sp": sp, "od": 1 - main} for kp, sp in OTHER_POINTS])
        for n, s in enumerate(steps, 1):
            if n < self.args.start_step:
                continue
            text = f"[Proportional {n}/{len(steps)}] " + gui_text(s)
            lvl = "HIGH (1.4 V)" if s["od"] else "LOW (0 V)"
            if self.args.offdata_ch:
                self.set_od(s["od"])
                text += f"\n(OFF_DATA {lvl}, set by the script" + (
                    "; this is a zero / negative error point.)" if s["od"] != main else ".)")
            elif s["od"]:
                text = (f"[Proportional {n}/{len(steps)}] needs OFF_DATA HIGH, which only the supply can do "
                        "(run without --offdata-ch 0). Type s to skip.\n" + gui_text(s))
            used = ask(text, None, self.dry)
            if used is None:
                continue
            s = {**s, **used}
            self.measure_point(n, s, "prop")

    def phase_freq(self):
        print("\n--- Switching frequency and dead time ---")
        self.set_od(self.main_od)
        used = ask("[Frequency] " + gui_text(FREQ_POINT), None, self.dry)
        if used is None:
            return
        s = {**FREQ_POINT, "od": self.main_od, **used}
        for n, f in enumerate(PWM_CLKS, 1):
            print(f"PWM_CLK = {f/1e6:g} MHz (fsw should be {f/512/1e3:.3f} kHz)")
            self.gen.set_freq(2, f)
            self.sc.timebase(self.duty_tdiv(f, 10))  # 10 periods on screen
            time.sleep(1.0)
            self.measure_point(n, s, "freq", {"pwm_clk": f})
        self.gen.set_freq(2, PWM_CLK)
        self.sc.timebase(self.duty_tdiv())

    def phase_integral(self):
        print("\n--- Integral ramps ---")
        self.set_od(self.main_od)
        for n, ki in enumerate(KIS, 1):
            if n < self.args.start_step:
                continue
            s = {"kp": 0, "ki": ki, "sp": RAMP_SP, "od": self.main_od}
            tdiv = RAMP_TDIV
            while True:
                used = ask(f"[Integral {n}/{len(KIS)}] Clear the integrator and program:\n"
                           "  1. PID_FRZ HIGH (frozen).\n"
                           "  2. PYNQ SW0 down, then up (reset: clears the integrator, loads chip defaults).\n"
                           f"  3. Kp = 0, Ki = {ki}, Setpoint = {RAMP_SP}: Send to shift register, then PROG_LOAD.\n"
                           "  Leave PID_FRZ HIGH for now.", None, self.dry)
                if used is None:
                    break
                s = {**s, **used}
                self.sc.timebase(tdiv, position=4 * tdiv)  # trigger near the left edge
                self.sc.trigger(3, 0.7, self.args.start_edge, "NORMal")
                self.sc.arm_single()
                time.sleep(0.5)
                print(f"\nScope armed on CH3 ({self.args.start_signal}, {self.args.start_edge.lower()} edge).")
                if not self.dry:
                    input("Now click PID_FRZ to LOW in the GUI (starts the ramp), then press Enter... ")
                if not self.sc.wait_stopped(60):
                    print("  No trigger in 60 s. Check CH3 and the start edge (--start-edge).")
                    if self.dry:
                        break
                    continue
                tag = f"ramp_ki{ki}"
                self.sc.save_waveforms([1, 3], str(self.out / tag))
                self.sc.screenshot(self.out / f"{tag}.png")
                (self.out / f"{tag}_settings.json").write_text(json.dumps({**s, "t_div": tdiv}))
                print(f"  saved {tag}")
                if self.dry:
                    break
                r = input("Did the whole ramp (start to flat top) fit on screen? "
                          "Enter = yes | number = retry with that s/div (e.g. 0.05): ").strip()
                if not r:
                    break
                try:
                    tdiv = float(r)
                except ValueError:
                    break
        self.sc.timebase(self.duty_tdiv())
        self.sc.trigger(1, 0.7, "POSitive", "AUTO")
        self.sc.run()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="no instruments; walk through the flow")
    ap.add_argument("--phase", choices=["all", "power", "prop", "freq", "integral"], default="all")
    ap.add_argument("--offdata-ch", type=int, default=2, choices=[0, 2, 3, 4],
                    help="supply output driving OFF_DATA (JP7 removed); 0 = GUI holds it low (JP7 fitted)")
    ap.add_argument("--main-od", choices=["high", "low"], default="low",
                    help="OFF_DATA level for the main sweep, freq check and ramps (default low = code 0)")
    ap.add_argument("--merge", nargs="*", default=["20261209_215842"],
                    help="earlier run folders in data\\test1 whose proportional points are added to the plots "
                         "(default: the Kp 1-8 run, if it is there)")
    ap.add_argument("--no-analyze", action="store_true", help="skip the figures at the end")
    ap.add_argument("--start-step", type=int, default=1, help="resume a phase at this step")
    ap.add_argument("--n-cycles", type=int, default=100, help="cycles averaged per duty point")
    ap.add_argument("--start-signal", default="PID_FRZ", help="label of the CH3 start signal")
    ap.add_argument("--start-edge", default="NEGative", choices=["POSitive", "NEGative"],
                    help="edge of the start signal when the controller is released")
    args = ap.parse_args()

    run = Run(args)
    power_off = True
    try:
        run.phase_power()  # every run powers up the same safe way, so any phase can be resumed
        if args.phase in ("all", "prop"):
            run.phase_prop()
        if args.phase in ("all", "freq"):
            run.phase_freq()
        if args.phase in ("all", "integral"):
            run.phase_integral()
        print("\nTest 1 complete.")
        if not args.dry_run:
            power_off = input("Turn VDD off now? (Y/n) ").strip().lower() != "n"
    except Stop:
        print("\nStopped by operator.")
    except ins.BenchError as e:
        print(f"\nSTOPPED FOR SAFETY: {e}")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        run.shutdown(power_off)
        print(f"Data in {run.out}")
    if not args.no_analyze and (run.out / "points.csv").exists():
        print("\nProcessing the data (figures and numbers)...")
        try:
            import analyze_test1
            earlier = [bl.DATA_DIR / "test1" / m for m in args.merge if (bl.DATA_DIR / "test1" / m).is_dir()]
            analyze_test1.analyze(run.out, earlier)
        except Exception as e:  # noqa: BLE001 - the data is already saved
            print(f"Analysis failed ({e}). The data is safe; run: python scripts\\analyze_test1.py \"{run.out}\"")


if __name__ == "__main__":
    main()
