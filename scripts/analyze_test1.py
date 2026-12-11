r"""
analyze_test1.py - turn a Test 1 run folder into the Figure 8 plots and numbers.

Runs automatically at the end of test1_digital_control.py. To run it by hand:
    python scripts\analyze_test1.py                      # newest run in data\test1
    python scripts\analyze_test1.py data\test1\20261209_211530

Needs numpy and matplotlib:  python -m pip install numpy matplotlib

Reads (from the run folder):
    run.json, power.csv, points.csv      written by the test script
    prop_NN_CH1.bin/.json                raw HI_PWM per proportional point (fallback duty)
    freq_NN_CH1/CH2.bin/.json            raw HI_PWM / LO_PWM for dead time
    ramp_kiN_CH1.bin/.json               raw HI_PWM after PID_FRZ goes low
Writes (into <run>\analysis\):
    fig8_digital_control.png   (a) duty count vs error per Kp, (b) integral ramps
    fig8a_duty_vs_error.png, fig8b_integral_ramp.png   the two panels on their own
    prop_points.csv            every proportional point with error, count and fit residual
    ramps.csv                  duty count per PWM period for each ramp
    summary.txt / summary.json the numbers for the report
and zips the whole run folder to data\test1\<run>.zip (send that file).
"""

import csv
import json
import sys
import zipfile
from pathlib import Path

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    np = plt = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchlib as bl  # noqa: E402
import figlib  # noqa: E402

STEPS = 512            # PWM counter steps per period
CONV_CLKS = 22         # ADC_CLK cycles per conversion (one PI update)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",   # validated categorical slots 1-8
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]     # second encoding, so colour is never alone
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- helpers
def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_wave(prefix):
    """prefix = path without _CHn; returns (t, v) or None."""
    b, j = Path(str(prefix) + ".bin"), Path(str(prefix) + ".json")
    if not (b.exists() and j.exists()):
        return None
    m = json.loads(j.read_text())
    if "x_increment" not in m:
        return None
    raw = np.frombuffer(b.read_bytes()[: (b.stat().st_size // 2) * 2], dtype="<u2").astype(float)
    v = (raw - m["y_reference"]) * m["y_increment"] + m["y_origin"]
    t = (np.arange(raw.size) - m["x_reference"]) * m["x_increment"] + m["x_origin"]
    return t, v


def threshold(v, fallback):
    lo, hi = np.percentile(v, [2, 98])
    return (lo + hi) / 2 if hi - lo > 0.3 else fallback


def duty_per_period(t, v, period, thr):
    """Duty in windows of exactly one PWM period. Any window one period long holds
    exactly one on-time, so the windows need no alignment and 0 % / 100 % work too."""
    k = np.floor((t - t[0]) / period).astype(int)
    n = k.max()                       # drop the last, partial window
    keep = k < n
    hi = (v[keep] > thr).astype(float)
    cnt = np.bincount(k[keep], minlength=n)
    frac = np.bincount(k[keep], weights=hi, minlength=n) / np.maximum(cnt, 1)
    tc = t[0] + (np.arange(n) + 0.5) * period
    return tc, frac, cnt


def raw_duty(w, period, vdd):
    """Average duty (%) over the whole periods in a raw record, or None."""
    if w is None:
        return None
    t, v = w
    if t[-1] - t[0] < 2 * period:
        return None
    _, frac, cnt = duty_per_period(t, v, period, threshold(v, vdd / 2))
    return 100 * float(np.mean(frac[cnt > 0]))


def edges(t, v, thr):
    """Rising and falling crossing times, linearly interpolated."""
    s = v > thr
    d = np.diff(s.astype(int))
    out = {}
    for name, idx in (("rise", np.where(d == 1)[0]), ("fall", np.where(d == -1)[0])):
        v0, v1 = v[idx], v[idx + 1]
        frac = np.where(v1 != v0, (thr - v0) / (v1 - v0), 0.5)
        out[name] = t[idx] + frac * (t[idx + 1] - t[idx])
    return out


def nearest_gap(a, b):
    """For each time in a, (nearest time in b) - a."""
    if a.size == 0 or b.size == 0:
        return np.array([])
    j = np.clip(np.searchsorted(b, a), 1, b.size - 1)
    left, right = b[j - 1] - a, b[j] - a
    return np.where(np.abs(left) < np.abs(right), left, right)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=INK2)


# ---------------------------------------------------------------- analysis
class Analysis:
    def __init__(self, run, earlier=()):
        self.run = Path(run)
        self.earlier = [Path(e) for e in earlier]
        self.out = self.run / "analysis"
        self.out.mkdir(exist_ok=True)
        meta = json.loads((self.run / "run.json").read_text()) if (self.run / "run.json").exists() else {}
        st = meta.get("settings", {})
        self.vdd = st.get("VDD", bl.VDD_NOMINAL)
        self.adc_clk = st.get("ADC_CLK", 1e6)
        self.pwm_clk = st.get("PWM_CLK", 20e6)
        self.dry = meta.get("dry_run", False)
        self.summary = {"run": self.run.name, "dry_run": self.dry,
                        "adc_clk_hz": self.adc_clk, "pwm_clk_hz": self.pwm_clk}
        self.lines = [f"Test 1 analysis: {self.run.name}" + ("  (DRY RUN: simulated numbers)" if self.dry else ""),
                      f"ADC_CLK {self.adc_clk/1e6:g} MHz (PI update {self.adc_clk/CONV_CLKS/1e3:.2f} kHz), "
                      f"PWM_CLK {self.pwm_clk/1e6:g} MHz (fsw {self.pwm_clk/STEPS/1e3:.3f} kHz)", ""]
        rows = []
        if (self.run / "points.csv").exists():
            with open(self.run / "points.csv", newline="") as f:
                rows = list(csv.DictReader(f))
        for r in rows:
            r["_dir"] = self.run
        for e in self.earlier:  # proportional points from earlier runs are merged in
            if (e / "points.csv").exists():
                with open(e / "points.csv", newline="") as f:
                    for r in csv.DictReader(f):
                        if r.get("phase") == "prop":
                            r["_dir"], r["step"] = e, f"{e.name}:{r['step']}"
                            rows.append(r)
        if self.earlier:
            self.lines.insert(1, "Proportional points merged from: " + ", ".join(e.name for e in self.earlier))
        self.rows = rows

    # -- Check A --
    def power(self):
        p = self.run / "power.csv"
        if not p.exists():
            return
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f))
        self.lines.append("Check A, power-up (supply output 1):")
        out = []
        for r in rows:
            i, vd = fnum(r.get("i_supply")), fnum(r.get("vdd_dmm"))
            self.lines.append(f"  {r['state']:22s} I = {i*1e3:7.2f} mA   VDD (DMM) = {vd:.4f} V"
                              if i is not None and vd is not None else f"  {r['state']}: missing reading")
            out.append({"state": r["state"], "i_ma": None if i is None else i * 1e3, "vdd_dmm": vd})
        self.summary["check_a"] = out
        self.lines.append("")

    # -- Figure 8a --
    def prop(self):
        pts = []
        for r in self.rows:
            if r.get("phase") != "prop":
                continue
            kp, sp = fnum(r.get("kp")), fnum(r.get("sp"))
            if kp is None or sp is None:
                continue
            od = 1 if str(r.get("off_data")) in ("1", "1.0", "True") else 0
            period = STEPS / (fnum(r.get("pwm_clk")) or self.pwm_clk)
            base = Path(r["_dir"]) / r["files"]
            w1, w2 = load_wave(f"{base}_CH1"), load_wave(f"{base}_CH2")
            raw1 = raw_duty(w1, period, self.vdd)
            raw2 = raw_duty(w2, period, self.vdd)
            # scope statistics first (100+ acquisitions); the raw record when the scope found no edges
            duty, src = fnum(r.get("duty_pct")), "scope"
            if duty is None:
                duty, src = raw1, "raw"
            dlo, src_lo = fnum(r.get("duty_lo_pct")), "scope"
            if dlo is None:
                dlo, src_lo = raw2, "raw"
            if duty is None:
                continue
            d = {"step": r["step"], "kp": kp, "sp": sp, "off_data": od,
                 "duty_pct": duty, "count": duty / 100 * STEPS, "duty_std": fnum(r.get("duty_std")), "src": src,
                 "duty_lo_pct": dlo, "src_lo": src_lo, "duty_raw_hi": raw1, "duty_raw_lo": raw2,
                 "freq_hz": fnum(r.get("freq_hz")), "period_s": period}
            # dead time: total from the two duties, and each edge from the raw record
            if dlo is not None and 0.5 < duty < 99.5 and 0.5 < dlo < 99.5:
                d["dead_total_ns"] = (1 - duty / 100 - dlo / 100) * period * 1e9
            if w1 is not None and w2 is not None:
                e1 = edges(*w1, threshold(w1[1], self.vdd / 2))
                e2 = edges(*w2, threshold(w2[1], self.vdd / 2))
                g1, g2 = nearest_gap(e1["fall"], e2["rise"]), nearest_gap(e2["fall"], e1["rise"])
                if g1.size and g2.size:
                    d["dead_hi_off_lo_on_ns"] = float(np.median(g1) * 1e9)
                    d["dead_lo_off_hi_on_ns"] = float(np.median(g2) * 1e9)
                    d["t_res_ns"] = float((w1[0][1] - w1[0][0]) * 1e9)
            pts.append(d)
        if not pts:
            self.lines.append("Proportional sweep: no points found.\n")
            return None
        self.main_od = 1 if sum(p["off_data"] for p in pts) > len(pts) / 2 else 0
        self.mapping = self.pick_mapping(pts)
        ch, sg = self.mapping["code_high"], self.mapping["sign"]
        for p in pts:
            p["code"] = ch if p["off_data"] else 255 - ch
            p["error"] = float(sg * (p["sp"] - p["code"])) or 0.0   # no "-0"
        kps = sorted({p["kp"] for p in pts})
        fits = {}
        for kp in kps:
            sel = [p for p in pts if p["kp"] == kp and 2 < p["count"] < STEPS - 2]
            if len(sel) >= 2 and len({p["error"] for p in sel}) >= 2:
                a, b = np.polyfit([p["error"] for p in sel], [p["count"] for p in sel], 1)
                res = [p["count"] - (a * p["error"] + b) for p in sel]
                fits[kp] = {"slope_counts_per_lsb": a, "offset_counts": b, "slope_per_kp": a / kp if kp else None,
                            "rms_residual_counts": float(np.sqrt(np.mean(np.square(res)))), "n": len(sel)}
        for p in pts:
            f = fits.get(p["kp"])
            p["fit_count"] = None if not f else min(max(f["slope_counts_per_lsb"] * p["error"] + f["offset_counts"], 0), STEPS)
            p["residual"] = None if p["fit_count"] is None else p["count"] - p["fit_count"]
        # integer law: count = max(floor(Kp * error / 2^n) + offset, 0)
        best = None
        for n_ in range(0, 9):
            for off in (0, -1, -2):
                pred = [max(min(np.floor(p["kp"] * p["error"] / 2 ** n_), STEPS - 1) + off, 0) for p in pts]
                ok = sum(abs(p["count"] - q) < 0.5 for p, q in zip(pts, pred))
                if best is None or ok > best["matches"]:
                    best = {"shift": n_, "offset": off, "matches": ok, "n": len(pts)}
        self.model = best if best and best["matches"] >= 0.7 * best["n"] else None
        if self.model:
            m_ = self.model
            for p in pts:
                c = float(np.floor(p["kp"] * p["error"] / 2 ** m_["shift"]))
                p["c_internal"] = max(min(c, STEPS - 1), 0.0)
                p["model_count"] = max(p["c_internal"] + m_["offset"], 0.0)
                p["calc_duty_pct"] = 100 * p["model_count"] / STEPS
                p["clamped"] = c > STEPS - 1
            m_["misses"] = [{"step": p["step"], "kp": p["kp"], "error": p["error"], "model": p["model_count"],
                             "measured": round(p["count"], 2)} for p in pts if abs(p["count"] - p["model_count"]) >= 0.5]
            m_["clamped_points"] = [{"step": p["step"], "kp": p["kp"], "error": p["error"],
                                     "unclamped": float(np.floor(p["kp"] * p["error"] / 2 ** m_["shift"])),
                                     "measured": round(p["count"], 2)} for p in pts if p["clamped"]]
            # LO_PWM: off-time in counts = c + k
            lo = [p for p in pts if p.get("duty_lo_pct") is not None and 0.05 < p["duty_lo_pct"] < 99.95]
            if lo:
                ks = [STEPS - p["duty_lo_pct"] / 100 * STEPS - p["c_internal"] for p in lo]
                m_["lo_off_minus_c_counts"] = {"median": float(np.median(ks)), "min": float(min(ks)), "max": float(max(ks))}
            self.summary["integer_law"] = m_
        with open(self.out / "prop_points.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for p in pts for k in p)))
            w.writeheader()
            w.writerows(pts)
        # one law for all Kp: count = g * Kp * error + b
        sel = [p for p in pts if 2 < p["count"] < STEPS - 2]
        if len(sel) >= 3:
            X = np.array([[p["kp"] * p["error"], 1.0] for p in sel])
            g, b = np.linalg.lstsq(X, np.array([p["count"] for p in sel]), rcond=None)[0]
            self.summary["global_law"] = {"g_counts_per_kp_lsb": float(g), "offset_counts": float(b)}
        self.summary["prop_fits"] = {str(k): v for k, v in fits.items()}
        self.summary["off_data_mapping"] = self.mapping
        self.lines.append(f"Code and error sign from the data: {self.mapping['text']}")
        self.lines.append("Proportional sweep (Ki = 0):")
        for kp in ([] if self.model else kps):
            f = fits.get(kp)
            self.lines.append(f"  Kp = {kp:g}: " + (f"slope {f['slope_counts_per_lsb']:.4f} counts/LSB "
                              f"(= {f['slope_per_kp']:.4f} x Kp), offset {f['offset_counts']:+.2f} counts, "
                              f"rms residual {f['rms_residual_counts']:.2f} counts, n = {f['n']}"
                              if f else "not enough unsaturated points to fit"))
        if "global_law" in self.summary and not self.model:
            gl = self.summary["global_law"]
            self.lines.append(f"  All Kp together: count = {gl['g_counts_per_kp_lsb']:.4f} x Kp x error "
                              f"{gl['offset_counts']:+.2f}")
        if self.model:
            m_ = self.model
            off = f" {m_['offset']:+d}" if m_["offset"] else ""
            self.lines.append(f"  Integer law: count = floor(Kp x error / {2**m_['shift']}){off} matches "
                              f"{m_['matches']} of {m_['n']} points to within half a count.")
            for mm in m_["misses"]:
                self.lines.append(f"    miss: step {mm['step']}, Kp {mm['kp']:g}, error {mm['error']:+.0f}: "
                                  f"law {mm['model']:.0f}, measured {mm['measured']:.2f}")
            if m_.get("clamped_points"):
                self.lines.append("    above full scale (internal count would pass 511): " + ", ".join(
                    f"Kp {mm['kp']:g} err {mm['error']:+.0f} ({mm['unclamped']:.0f}) -> {mm['measured']:.1f}"
                    for mm in m_["clamped_points"]) + ": the count clamps, it does not wrap.")
            self.lines.append(f"  Calculated duty: c = min(floor(Kp x (setpoint - code) / {2**m_['shift']}), 511), "
                              f"D_HI = (c{off}) / 512 (0 if negative)")
            if m_.get("lo_off_minus_c_counts"):
                k = m_["lo_off_minus_c_counts"]
                self.lines.append(f"  LO_PWM off time = c + {k['median']:.2f} counts (range {k['min']:.2f} to {k['max']:.2f}), "
                                  f"so D_LO = ({STEPS:.0f} - c - {k['median']:.0f}) / 512")
        # LO_PWM and dead time
        both = [p for p in pts if p.get("duty_lo_pct") is not None and 0.5 < p["duty_pct"] < 99.5]
        if both:
            diff = [100 - p["duty_lo_pct"] - p["duty_pct"] for p in both]
            self.lines.append(f"  LO_PWM check: (100 % - LO duty) - HI duty = {np.median(diff):+.3f} % median "
                              f"(range {min(diff):+.3f} to {max(diff):+.3f} %) over {len(both)} points")
        dt = [p["dead_total_ns"] for p in pts if "dead_total_ns" in p]
        if dt:
            self.lines.append(f"  Dead time from the duties (both off, per period): median {np.median(dt):.1f} ns "
                              f"(range {min(dt):.1f} to {max(dt):.1f} ns)")
        de = [p for p in pts if "dead_hi_off_lo_on_ns" in p]
        if de:
            a1 = [p["dead_hi_off_lo_on_ns"] for p in de]
            a2 = [p["dead_lo_off_hi_on_ns"] for p in de]
            self.lines.append(f"  Dead time from raw edges: HI off -> LO on median {np.median(a1):.1f} ns, "
                              f"LO off -> HI on median {np.median(a2):.1f} ns "
                              f"(sample spacing {np.median([p['t_res_ns'] for p in de]):.1f} ns, {len(de)} points)")
            self.summary["dead_time_prop"] = {"from_duty_median_ns": float(np.median(dt)) if dt else None,
                                              "hi_off_lo_on_median_ns": float(np.median(a1)),
                                              "lo_off_hi_on_median_ns": float(np.median(a2))}
        lo_only = [p for p in pts if p["duty_pct"] < 0.05 and p.get("duty_lo_pct") is not None]
        if lo_only:
            self.lines.append("  With HI_PWM off, LO_PWM duty was: " + ", ".join(
                f"Kp {p['kp']:g} err {p['error']:+.0f} -> {p['duty_lo_pct']:.2f} %" for p in lo_only))
        neg = [p for p in pts if p["error"] <= 0]
        if neg:
            self.lines.append("  Zero / negative error: " + ", ".join(
                f"Kp {p['kp']:g} err {p['error']:+.0f} -> {p['count']:.1f}" for p in neg))
        top = max(p["count"] for p in pts)
        self.lines.append(f"  Largest HI_PWM duty measured: {top:.1f} counts ({100*top/STEPS:.2f} %)")
        self.lines.append("")
        self.pts, self.fits, self.kps = pts, fits, kps
        return True

    @staticmethod
    def pick_mapping(pts):
        """Which code does each OFF_DATA level act as, and which way is the error taken?
        Tries the four combinations and keeps the one where duty rises linearly from about
        zero with positive error and stays near zero for zero or negative error."""
        cands = [(0, 1, "OFF_DATA high acts as code 0 (low as 255); error = setpoint - code"),
                 (255, 1, "OFF_DATA high acts as code 255 (low as 0); error = setpoint - code"),
                 (255, -1, "OFF_DATA high acts as code 255 (low as 0); error = code - setpoint"),
                 (0, -1, "OFF_DATA high acts as code 0 (low as 255); error = code - setpoint")]
        if max(p["count"] for p in pts) < 3:
            return {"code_high": 255, "sign": 1, "text": "undetermined (duty stayed near zero at every point); "
                    "plotted assuming OFF_DATA high = code 255, error = setpoint - code", "score": None}
        best = None
        for ch, sg, text in cands:
            score = 0.0
            for kp in {p["kp"] for p in pts}:
                grp = [(sg * (p["sp"] - (ch if p["off_data"] else 255 - ch)), p["count"]) for p in pts if p["kp"] == kp]
                pos = [(e, c) for e, c in grp if e > 0 and c < STEPS - 2]
                score += sum(max(c - 3, 0) ** 2 for e, c in grp if e <= 0)       # should be ~0 duty
                if len({e for e, _ in pos}) >= 2:
                    a, b = np.polyfit([e for e, _ in pos], [c for _, c in pos], 1)
                    score += sum((c - (a * e + b)) ** 2 for e, c in pos) + b ** 2
                    if a <= 0:
                        score += 1e6
                elif pos:
                    score += 1e3
            if best is None or score < best["score"]:
                best = {"code_high": ch, "sign": sg, "text": text, "score": float(score)}
        return best

    def plot_resid(self, ax, letter="b"):
        """Measured minus calculated, in counts, every point shown: Kp groups are spread
        sideways so points that land on the same calculated duty do not hide each other."""
        m_ = self.model
        k = (m_.get("lo_off_minus_c_counts") or {}).get("median")
        n = len(self.kps)
        for i, kp in enumerate(self.kps):
            c, mk = COLORS[i % 8], MARKERS[i % 8]
            dx = (i - (n - 1) / 2) * 1.1
            sel = [p for p in self.pts if p["kp"] == kp]
            ax.plot([p["calc_duty_pct"] + dx for p in sel], [p["count"] - p["model_count"] for p in sel], mk,
                    color=c, mec="white", mew=0.6, ms=6, zorder=3, linestyle="none")
            if k is not None:
                lo = [p for p in sel if p.get("duty_lo_pct") is not None and 0.05 < p["duty_lo_pct"] < 99.95]
                ax.plot([p["calc_duty_pct"] + dx for p in lo],
                        [(STEPS - p["duty_lo_pct"] / 100 * STEPS) - (p["c_internal"] + round(k)) for p in lo], mk,
                        color=c, mfc="none", mew=1.0, ms=6, zorder=2, linestyle="none")
        ax.axhline(0, color=INK, linewidth=1, linestyle="--")
        for y in (-0.5, 0.5):
            ax.axhline(y, color="#999999", linewidth=0.8, linestyle=":")
        ax.set_ylim(-1.0, 1.0)
        ax.set_xlim(-6, 106)
        ax.text(0.99, 0.95, "dotted: ±½ count    groups offset sideways by Kp\n"
                "filled: HI_PWM    open: LO_PWM off time vs c + " + (f"{round(k)}" if k is not None else "k"),
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
        style(ax, f"({letter}) Measured − calculated", "Calculated duty (%)", "Counts")

    def plot_vs_sp(self, ax, kps, letter, ymax=None):
        """Duty vs setpoint for a group of Kp, each with its calculated curve, so points
        that share a duty in (a) sit apart here."""
        m_ = self.model
        sp = np.arange(0, 256)
        for kp in kps:
            i = self.kps.index(kp)
            c, mk = COLORS[i % 8], MARKERS[i % 8]
            cc = np.clip(np.floor(kp * sp / 2 ** m_["shift"]), 0, STEPS - 1)
            ax.plot(sp, 100 * np.maximum(cc + m_["offset"], 0) / STEPS, color=c, linewidth=1.2,
                    drawstyle="steps-post", zorder=2)
            sel = [p for p in self.pts if p["kp"] == kp and p["error"] > 0 and p["code"] == 0]
            ax.plot([p["sp"] for p in sel], [p["duty_pct"] for p in sel], mk, color=c, mec="white", mew=0.8,
                    ms=7, zorder=3, linestyle="none", label=f"Kp = {kp:g}")
        ax.set_xlim(0, 262)
        if ymax:
            ax.set_ylim(-ymax * 0.03, ymax)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        ax.text(0.98, 0.03, "markers: measured\nlines: calculated", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=INK2)
        style(ax, f"({letter}) Duty vs setpoint, code 0" + (f", Kp ≤ {max(kps):g}" if ymax else ""),
              "Setpoint (LSB)", "HI_PWM duty (%)")

    def plot_calc(self, ax):
        """Measured duty vs the duty calculated from the integer law, all Kp, linear axes."""
        m_ = self.model
        ax.plot([0, 100], [0, 100], color=INK, linewidth=1, linestyle="--", zorder=1, label="measured = calculated")
        for i, kp in enumerate(self.kps):
            sel = [p for p in self.pts if p["kp"] == kp]
            c, mk = COLORS[i % 8], MARKERS[i % 8]
            ax.plot([p["calc_duty_pct"] for p in sel], [p["duty_pct"] for p in sel], mk, color=c, mec="white",
                    mew=0.8, ms=7, zorder=3, linestyle="none", label=f"Kp = {kp:g}")
            lo = [p for p in sel if p.get("duty_lo_pct") is not None]
            if lo:
                ax.plot([p["calc_duty_pct"] for p in lo], [100 - p["duty_lo_pct"] for p in lo], mk, color=c,
                        mfc="none", mew=1.0, ms=9, zorder=2, linestyle="none")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h, l, frameon=False, fontsize=8, loc="upper left")
        off = f" {m_['offset']:+d}" if m_["offset"] else ""
        ax.text(0.98, 0.30, f"c = min(⌊Kp·(SP − code) / {2**m_['shift']}⌋, 511)\n"
                f"calculated D = (c{off}) / 512\n"
                "filled: HI_PWM duty\nopen: 100 % − LO_PWM duty",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        style(ax, "(a) Measured vs calculated duty, Ki = 0", "Calculated duty (%)", "Measured duty (%)")

    def plot_law(self, ax):
        """All Kp on one log-log axis: duty count vs Kp x error, with the integer law."""
        m_ = self.model
        x = np.unique(np.round(np.logspace(np.log10(16), np.log10(70000), 4000)))
        y = np.floor(x / 2 ** m_["shift"]) + m_["offset"]
        keep = (y >= 1) & (y <= STEPS - 1)   # the law is only drawn inside the measurable range
        law = f"floor(Kp·error / {2**m_['shift']})" + (f" {m_['offset']:+d}" if m_["offset"] else "")
        ax.plot(x[keep], y[keep], color=INK, linewidth=1.2, drawstyle="steps-post", zorder=2, label=law)
        for i, kp in enumerate(self.kps):
            sel = [p for p in self.pts if p["kp"] == kp and p["error"] > 0 and p["count"] >= 0.5]
            if sel:
                ax.plot([p["kp"] * p["error"] for p in sel], [p["count"] for p in sel], MARKERS[i % 8],
                        color=COLORS[i % 8], mec="white", mew=0.8, ms=7, zorder=3, linestyle="none",
                        label=f"Kp = {kp:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(40, 70000)
        ax.set_ylim(0.7, 900)
        ax.axhline(STEPS, color="#999999", linewidth=0.8, linestyle=":")
        ax.text(45, STEPS * 1.08, "100 % (512)", fontsize=8, color=INK2)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.93))
        nz = [p for p in self.pts if p["count"] < 0.5]
        if nz:
            ax.text(0.99, 0.02, f"not on log axes: {len(nz)} points at 0 counts\n"
                    f"({sum(p['error'] <= 0 for p in nz)} with error ≤ 0, "
                    f"{sum(p['error'] > 0 for p in nz)} where the law gives 0)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
        xl = "Kp × (code − setpoint)" if self.mapping["sign"] < 0 else "Kp × (setpoint − code)"
        style(ax, "(a) Duty count vs Kp × error, Ki = 0", xl, "Duty count (of 512)")

    def plot_prop(self, ax):
        if self.model:
            return self.plot_calc(ax)
        e = np.linspace(-255, 255, 1021)
        for i, kp in enumerate(self.kps):
            c, mk = COLORS[i % 8], MARKERS[i % 8]
            f = self.fits.get(kp)
            if self.model:
                m_ = self.model
                y = np.clip(np.floor(kp * e / 2 ** m_["shift"]) + m_["offset"], 0, STEPS)
                ax.plot(e, y, color=c, linewidth=1.5, zorder=2, drawstyle="steps-post")
            elif f:
                y = np.clip(f["slope_counts_per_lsb"] * e + f["offset_counts"], 0, STEPS)
                ax.plot(e, y, color=c, linewidth=2, zorder=2)
            for od, face in ((self.main_od, c), (1 - self.main_od, "white")):
                sel = [p for p in self.pts if p["kp"] == kp and p["off_data"] == od]
                if sel:
                    ax.plot([p["error"] for p in sel], [p["count"] for p in sel], mk, color=c, mfc=face,
                            mec=c, mew=1.5, ms=7, zorder=3, linestyle="none", label=f"Kp = {kp:g}")
        xs = [p["error"] for p in self.pts]
        ax.set_xlim(min(-20, min(xs) - 15), max(xs) + 10)
        ax.set_ylim(-10, STEPS + 30)
        ax.axhline(STEPS, color="#999999", linewidth=0.8, linestyle=":")
        ax.text(0.01, STEPS + 6, "100 % duty (512 counts)", fontsize=8, color=INK2,
                transform=ax.get_yaxis_transform())
        h, l = ax.get_legend_handles_labels()
        keep = {}
        for hh, lab in zip(h, l):                          # one legend entry per Kp, filled marker first
            keep.setdefault(lab, hh)
        ax.legend(keep.values(), keep.keys(), frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.95))
        if self.model:
            m_ = self.model
            law = f"lines: floor(Kp·error/{2**m_['shift']})" + (f" {m_['offset']:+d}" if m_["offset"] else "")
        else:
            law = "lines: fit per Kp"
        ax.text(0.02, 0.50, f"filled: OFF_DATA {'low' if self.main_od == 0 else 'high'}\n"
                f"open: OFF_DATA {'high' if self.main_od == 0 else 'low'}\n{law}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK2)
        xl = "Error = code − setpoint (LSB)" if self.mapping["sign"] < 0 else "Error = setpoint − code (LSB)"
        style(ax, "(a) Duty count vs error, Ki = 0", xl, "Duty count (of 512)")

    # -- Figure 8b --
    def ramps(self):
        period = STEPS / self.pwm_clk
        conv = CONV_CLKS / self.adc_clk
        out, rows = [], []
        for prefix in sorted(self.run.glob("ramp_ki*_CH1.bin")):
            tag = prefix.name[: -len("_CH1.bin")]
            s = self.run / f"{tag}_settings.json"
            st = json.loads(s.read_text()) if s.exists() else {}
            w = load_wave(self.run / f"{tag}_CH1")
            if w is None:
                continue
            t, v = w
            spp = period / (t[1] - t[0])
            if t[-1] - t[0] < 3 * period:
                self.lines.append(f"  {tag}: record is shorter than 3 PWM periods, skipped")
                continue
            tc, frac, _ = duty_per_period(t, v, period, threshold(v, self.vdd / 2))
            cnt = frac * STEPS
            n_conv = tc / conv
            ki = fnum(st.get("ki")) or fnum(tag.replace("ramp_ki", ""))
            pre = cnt[tc < 0]
            post = tc >= 0
            r = {"tag": tag, "ki": ki, "sp": st.get("sp"), "samples_per_period": float(spp),
                 "count_before_start": float(np.median(pre)) if pre.size else None,
                 "count_final": float(np.median(cnt[-max(5, cnt.size // 20):]))}
            lo_c = r["count_before_start"] if r["count_before_start"] is not None else (
                float(np.min(cnt[post])) if post.any() else 0.0)
            hi_c = r["count_final"]
            span = hi_c - lo_c
            m = post & (cnt > lo_c + 0.1 * span) & (cnt < lo_c + 0.9 * span)
            if span > 4 and m.sum() >= 5:
                a, b = np.polyfit(n_conv[m], cnt[m], 1)
                r.update({"slope_counts_per_conv": float(a),
                          "rise_10_90_conv": float(0.8 * span / a) if a else None})
                m_ = getattr(self, "mapping", {"code_high": 255, "sign": 1})
                od_ = 1 if str(st.get("od")) in ("1", "1.0", "True") else 0
                code_ = m_["code_high"] if od_ else 255 - m_["code_high"]
                err = m_["sign"] * ((fnum(st.get("sp")) or 0) - code_)
                r["error"] = float(err)
                if ki and err:
                    r["slope_per_ki_per_error"] = float(a / (ki * err))
                r["fit"] = (float(a), float(b), float(n_conv[m][0]), float(n_conv[m][-1]))
                done = post & (cnt >= lo_c + 0.98 * span)
                r["x_end"] = float(n_conv[done][0]) if done.any() else float(n_conv[-1])
            r["x"], r["y"] = n_conv, cnt
            out.append(r)
            rows += [{"tag": tag, "ki": ki, "t_s": float(a_), "conversion": float(b_), "count": float(c_)}
                     for a_, b_, c_ in zip(tc, n_conv, cnt)]
        if rows:
            with open(self.out / "ramps.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        self.lines.append(f"Integral ramps (Kp = 0), duty count per PWM period vs conversions "
                          f"(1 conversion = {conv*1e6:.1f} us):")
        if not out:
            self.lines.append("  no ramp captures found")
        for r in out:
            txt = f"  Ki = {r['ki']:g}: "
            if r.get("count_before_start") is not None:
                txt += f"before start {r['count_before_start']:.1f}, "
            txt += f"final {r['count_final']:.1f} counts"
            if "slope_per_ki_per_error" in r:
                r["integral_shift"] = int(round(-np.log2(r["slope_per_ki_per_error"])))
            if "slope_counts_per_conv" in r:
                txt += (f", ramp {r['slope_counts_per_conv']:.3f} counts/conversion"
                        + (f" (= {r['slope_per_ki_per_error']:.5f} x Ki x error)" if "slope_per_ki_per_error" in r else "")
                        + (f", 10-90 % in {r['rise_10_90_conv']:.0f} conversions" if r.get("rise_10_90_conv") else ""))
            else:
                txt += ", no ramp found (flat record: check the capture, or PID_FRZ did not start it)"
            if r["samples_per_period"] < 100:
                txt += f"  [only {r['samples_per_period']:.0f} samples per period: duty resolution is coarse]"
            self.lines.append(txt)
        sh = [r["integral_shift"] for r in out if "integral_shift" in r]
        if sh and len(set(sh)) == 1:
            self.lines.append(f"  Integral law: each PI update adds Ki x error / {2**sh[0]} counts "
                              + ", ".join(f"(Ki {r['ki']:g}: expected {r['ki'] * r['error'] / 2**sh[0]:.1f}, "
                                          f"measured {r['slope_counts_per_conv']:.2f})" for r in out
                                          if "slope_counts_per_conv" in r))
            self.summary["integral_shift"] = sh[0]
        if out and all(r.get("count_before_start") is not None for r in out):
            moved = [r for r in out if r.get("count_before_start", 0) > 3]
            self.lines.append("  Before PID_FRZ went low the duty was "
                              + ("not zero for " + ", ".join(f"Ki {r['ki']:g}" for r in moved)
                                 + ": the integrator may not have been cleared." if moved else
                                 "zero in every capture: the reset cleared the integrator and PID_FRZ held it."))
        self.lines.append("")
        self.summary["ramps"] = [{k: v for k, v in r.items() if k not in ("x", "y", "fit", "x_end")} for r in out]
        self.ramp_data = out
        return bool(out)

    def plot_ramps(self, ax, letter="b"):
        for i, r in enumerate(sorted(self.ramp_data, key=lambda r: r["ki"] or 0)):
            c = COLORS[i % 4]
            ax.step(r["x"], r["y"], where="mid", color=c, linewidth=1.5, label=f"Ki = {r['ki']:g}")
            sh = self.summary.get("integral_shift")
            if sh is not None and r.get("error") and r.get("ki"):
                top = self.summary.get("integer_law", {}).get("offset", -1) + STEPS - 1
                xx = np.linspace(0, top / (r["ki"] * r["error"] / 2 ** sh), 50)
                ax.plot(xx, np.minimum(r["ki"] * r["error"] / 2 ** sh * xx, top), color=INK, linewidth=1,
                        linestyle="--", label="calculated" if i == 0 else None)
            elif "fit" in r:
                a, b, x0, x1 = r["fit"]
                xx = np.array([x0, x1])
                ax.plot(xx, a * xx + b, color=INK, linewidth=1, linestyle="--")
        ends = [r["x_end"] for r in self.ramp_data if r.get("x_end")]
        if ends:  # zoom on the ramps
            xe = max(ends)
            ax.set_xlim(-0.25 * xe, 1.4 * xe)
        ax.axvline(0, color="#999999", linewidth=0.8, linestyle=":")
        ax.text(0, 1.0, " PID_FRZ low", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        sh = self.summary.get("integral_shift")
        if sh is not None:
            ax.text(0.98, 0.42, f"calculated: + Ki·(SP − code) / {2**sh}\ncounts per PI update",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        ax.set_ylim(-10, STEPS + 30)
        style(ax, f"({letter}) Duty count after PID_FRZ goes low, Kp = 0",
              "Conversions since start (22 ADC_CLK cycles each)", "Duty count (of 512)")

    # -- fsw and dead time --
    def freq(self):
        res = []
        for r in self.rows:
            if r.get("phase") != "freq":
                continue
            pclk, f = fnum(r.get("pwm_clk")), fnum(r.get("freq_hz"))
            d = {"pwm_clk_hz": pclk, "fsw_hz": f, "fsw_expected_hz": pclk / STEPS if pclk else None}
            if f and pclk:
                d["fsw_error_pct"] = 100 * (f / (pclk / STEPS) - 1)
            w1 = load_wave(self.run / f"{r['files']}_CH1")
            w2 = load_wave(self.run / f"{r['files']}_CH2")
            if w1 is not None and w2 is not None:
                e1 = edges(*w1, threshold(w1[1], self.vdd / 2))
                e2 = edges(*w2, threshold(w2[1], self.vdd / 2))
                g1 = nearest_gap(e1["fall"], e2["rise"])   # HI_PWM falls -> LO_PWM rises
                g2 = nearest_gap(e2["fall"], e1["rise"])   # LO_PWM falls -> HI_PWM rises
                d["dead_hi_off_to_lo_on_ns"] = float(np.median(g1) * 1e9) if g1.size else None
                d["dead_lo_off_to_hi_on_ns"] = float(np.median(g2) * 1e9) if g2.size else None
                d["time_resolution_ns"] = float((w1[0][1] - w1[0][0]) * 1e9)
            res.append(d)
        self.summary["freq_deadtime"] = res
        if res:
            self.lines.append("Switching frequency and dead time (positive = gap, negative = overlap):")
            for d in res:
                txt = f"  PWM_CLK {d['pwm_clk_hz']/1e6:g} MHz: fsw "
                txt += (f"{d['fsw_hz']/1e3:.3f} kHz (expected {d['fsw_expected_hz']/1e3:.3f}, "
                        f"{d['fsw_error_pct']:+.3f} %)" if d.get("fsw_hz") else "not measured")
                if d.get("dead_hi_off_to_lo_on_ns") is not None:
                    txt += (f"; HI off -> LO on {d['dead_hi_off_to_lo_on_ns']:.1f} ns, "
                            f"LO off -> HI on {d['dead_lo_off_to_hi_on_ns']:.1f} ns "
                            f"(sample spacing {d['time_resolution_ns']:.2f} ns)")
                self.lines.append(txt)
            self.lines.append("  Dead time assumes HI_PWM and LO_PWM are active high (high = switch on).")
            self.lines.append("")

    # -- figures and outputs --
    def figures(self, have_prop, have_ramp):
        made = []
        if have_prop:
            fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=200)
            self.plot_prop(ax)
            fig.tight_layout()
            fig.savefig(self.out / "fig8a_duty_vs_error.png")
            plt.close(fig)
            made.append("fig8a_duty_vs_error.png")
        if have_ramp:
            fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=200)
            self.plot_ramps(ax)
            fig.tight_layout()
            fig.savefig(self.out / "fig8b_integral_ramp.png")
            plt.close(fig)
            made.append("fig8b_integral_ramp.png")
        if have_prop and have_ramp:
            if self.model:
                low = [k for k in self.kps if k <= 8]
                high = [k for k in self.kps if k > 8]
                fig, axs = plt.subplots(2, 2, figsize=(10.4, 8.0), dpi=200)
                self.plot_prop(axs[0, 0])
                if high:
                    self.plot_vs_sp(axs[0, 1], high, "b")
                shot = figlib.find_scope_png(self.run, ["ramp_ki2", "ramp_ki4", "ramp_ki1"])
                if shot is not None:     # (c) the scope's own capture of an integral ramp
                    ki = shot.stem.replace("ramp_ki", "")
                    figlib.scope_panel(axs[1, 0], shot, f"(c) Scope: Ki = {ki} ramp after PID_FRZ goes low",
                                       style=style)
                elif low:
                    top = max(p["duty_pct"] for p in self.pts if p["kp"] in low)
                    self.plot_vs_sp(axs[1, 0], low, "c", ymax=max(1.0, top * 1.25))
                self.plot_ramps(axs[1, 1], "d")
                fig.tight_layout()
                fig.savefig(self.out / "fig8_digital_control.png")
                fig2, ax2 = plt.subplots(figsize=(5.2, 2.6), dpi=200)
                self.plot_resid(ax2, "e")
                fig2.tight_layout()
                fig2.savefig(self.out / "fig8e_residuals.png")
                plt.close(fig2)
            else:
                fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=200)
                self.plot_prop(a1)
                self.plot_ramps(a2)
                fig.tight_layout()
                fig.savefig(self.out / "fig8_digital_control.png")
            plt.close(fig)
            made.append("fig8_digital_control.png")
        return made

    def go(self):
        self.power()
        have_prop = bool(self.prop())
        have_ramp = self.ramps()
        self.freq()
        made = self.figures(have_prop, have_ramp)
        self.lines.append("Figures: " + (", ".join(f"analysis\\{m}" for m in made) if made else "none"))
        txt = "\n".join(self.lines)
        (self.out / "summary.txt").write_text(txt, encoding="utf-8")
        (self.out / "summary.json").write_text(json.dumps(self.summary, indent=1, default=float))
        print("\n" + txt)
        return txt


def zip_run(run):
    run = Path(run)
    z = run.parent / f"{run.name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(run.rglob("*")):
            if p.is_file():
                zf.write(p, Path(run.name) / p.relative_to(run))
    return z


def analyze(run, earlier=()):
    if np is None:
        print("\nAnalysis skipped: numpy and matplotlib are not installed.\n"
              "  Install them:  python -m pip install numpy matplotlib\n"
              f"  Then run:      python scripts\\analyze_test1.py \"{run}\"")
        return None
    Analysis(run, earlier).go()
    z = zip_run(run)
    print(f"\nSend this file: {z}")
    return z


def main():
    """analyze_test1.py [RUN [EARLIER_RUN ...]]: earlier runs add their proportional points."""
    if len(sys.argv) > 1:
        run, earlier = Path(sys.argv[1]), sys.argv[2:]
    else:
        runs = sorted(p for p in (bl.DATA_DIR / "test1").glob("*") if p.is_dir() and not p.name.endswith("_dry"))
        runs = runs or sorted(p for p in (bl.DATA_DIR / "test1").glob("*") if p.is_dir())
        if not runs:
            sys.exit("No runs in data\\test1 yet.")
        run, earlier = runs[-1], []
    analyze(run, earlier)


if __name__ == "__main__":
    main()
