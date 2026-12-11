r"""
analyze_test3.py - Figure 10 and the power-stage numbers from a Test 3 run folder.

Runs at the end of test3_power_stage.py. By hand:
    python scripts\analyze_test3.py                       # newest run in data\test3
    python scripts\analyze_test3.py data\test3\20261211_100000 [more run folders]

Model (forced CCM, so it holds at every load):
    VOUT = D x VDD_hs - R_eff(D) x I_load - (dead-time term)
    R_eff(D) = R_LS' + D x (R_HS' - R_LS'),   R_x' = switch + the board path to the VOUT test point
VDD_hs is VDD at the board (CH4) while the high side conducts, so supply-lead sag
is taken out. The slope of VOUT - D x VDD_hs against load is -R_eff at each duty
(fitted where the inductor current stays positive, I_load > dI/2 + 20 mA); a line
through R_eff(D) gives R_LS' (D = 0) and R_HS' (D = 1).
Independent check from the VSW plateaus in the captures:
    R_HS = d(VDD_hs - VSW_high)/dI,   R_LS = d(-VSW_low)/dI
(slopes, so the scope's channel offsets drop out). R_eff(0) - R_LS - DCR is the
rest of the path (inductor terminals, traces, jacks).
Efficiency = e-load power at the VOUT test point / supply power (supply readback),
for loads of 25 mA and up. Loss = P_in - P_out; at each duty it is fitted as
P0 + R_loss x (I^2 + dI^2/12) and R_loss is compared with R_eff.
Ripple = peak-to-peak of the period-averaged VOUT (AC), against the triangle
inductor ripple dI = VDD D (1-D) / (L fsw) into the capacitor bank at 40 kHz.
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

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
PWM_CLK = 20e6
FSW = PWM_CLK / 512
FIG_LOADS = [0.0, 0.1, 0.2, 0.3, 0.5]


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


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def linfit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return None, None
    s, c = np.polyfit(x[ok], y[ok], 1)
    return float(s), float(c)


def fold_ripple(v1, v3, dt, smooth_s=0.5e-6):
    """Period-averaged VOUT (aligned to HI_PWM rising edges), smoothed over smooth_s.
    Returns (ripple p-p of the smoothed fold, largest spike removed by the smoothing)."""
    spp = int((512 / PWM_CLK) / dt)
    p2, p98 = np.percentile(v1, [2, 98])
    if p98 - p2 < 0.5:
        return None, None
    hi = v1 > (p2 + p98) / 2
    rise = np.flatnonzero(~hi[:-1] & hi[1:]) + 1
    segs = [v3[r:r + spp] for r in rise if r + spp <= len(v3)]
    if len(segs) < 2:
        return None, None
    fold = np.mean(segs, axis=0)
    w = max(int(smooth_s / dt), 1)
    ext = np.concatenate([fold[-w:], fold, fold[:w]])              # periodic edges
    sm = np.convolve(ext, np.ones(w) / w, mode="same")[w:-w]
    return float(sm.max() - sm.min()), float(np.max(np.abs(fold - sm)))


def ripple_model(d, vdd, L, C, esr, n=2000):
    """Peak-to-peak VOUT ripple for a triangle inductor ripple into C with series ESR."""
    di = vdd * d * (1 - d) / (L * FSW)
    ph = np.arange(n) / n
    tri = np.where(ph < d, ph / max(d, 1e-9), (1 - ph) / max(1 - d, 1e-9)) - 0.5
    ic = di * tri
    q = np.cumsum(ic) / (n * FSW)
    v = esr * ic + (q - q.mean()) / C
    return float(v.max() - v.min()), di


class Analysis:
    def __init__(self, run, more=()):
        self.out = Path(run)
        meta = json.loads((self.out / "run.json").read_text())
        self.meta = meta
        b = meta.get("board", {})
        self.L = b.get("L_uH", 44.2) * 1e-6
        self.dcr = b.get("L_DCR_mohm", 120) * 1e-3
        cb = b.get("C_bank", {}).get("40kHz_1.4V", [61e-6, 0.0789])
        self.C40, self.esr40 = cb
        self.vdd_nom = meta.get("settings", {}).get("VDD", 1.4)
        self.rows, self.events = [], []
        for folder in [self.out, *map(Path, more)]:
            with open(Path(folder) / "points.csv", newline="") as f:
                for r in csv.DictReader(f):
                    if r["stage"] == "point":
                        self.rows.append({k: (fnum(v) if k not in ("stage", "note", "files") else v)
                                          for k, v in r.items()})
                    else:
                        self.events.append(r)
        self.lines = []

    def say(self, s=""):
        print(s)
        self.lines.append(s)

    # ------------------------------------------------------------------
    def go(self):
        R = [r for r in self.rows if r["vout"] is not None]
        if not R:
            self.say("No measured points.")
            return
        # CH4 offset: the supply readback at no load (lead drop ~0) calibrates VDD at the board
        cal = [r["vdd_sup"] - r["vdd_board"] for r in R
               if r["i_set"] == 0 and r["vdd_sup"] is not None and r["vdd_board"] is not None]
        self.cal = float(np.median(cal)) if cal else 0.0
        for r in R:
            r["D"] = (r["duty_meas"] if r["duty_meas"] is not None else r["duty_set"]) / 512
            r["vhs"] = (r["vdd_hs"] if r["vdd_hs"] is not None else r["vdd_board"] or self.vdd_nom) + self.cal
            r["dI"] = self.vdd_nom * r["D"] * (1 - r["D"]) / (self.L * FSW)
            # input power at the board (VDD at the 1.4V test point x supply current): the supply leads are
            # not part of the converter. The supply-terminal figures are kept as eff_sup / loss_sup.
            r["eff_sup"], r["loss_sup"] = r["eff"], r["loss"]
            if r["i_in"] is not None and r["vdd_board"] is not None:
                p_in_b = (r["vdd_board"] + self.cal) * r["i_in"]
                r["loss"] = p_in_b - (r["p_out"] or 0.0)
                r["eff"] = (r["p_out"] / p_in_b) if (r["i_set"] > 0 and r["p_out"] is not None and p_in_b > 0) else None
            self.wave_ripple(r)
        self.R = R
        sps = sorted({r["sp"] for r in R})
        self.by = {sp: sorted([r for r in R if r["sp"] == sp], key=lambda r: r["i_set"]) for sp in sps}
        self.say(f"Test 3 run {self.out.name}: {len(R)} points at {len(sps)} duties; "
                 f"CH4 offset {self.cal*1e3:+.1f} mV (from the supply readback at no load)")

        # --- droop: R_eff(D) ---
        self.reff = {}
        self.say("\nDroop at each duty (VOUT - D x VDD_hs against load, fit where the inductor current stays positive):")
        self.say("  duty %   loads fitted   R_eff (mohm)   intercept (mV)   no-load VOUT - D x VDD (mV)")
        for sp, rs in self.by.items():
            D = float(np.median([r["D"] for r in rs]))
            dI = self.vdd_nom * D * (1 - D) / (self.L * FSW)
            use = [r for r in rs if r["i_load"] is not None and r["i_load"] > dI / 2 + 0.02]
            if len(use) < 3:
                use = [r for r in rs if r["i_load"] is not None and r["i_load"] > 0]
            s, c = linfit([r["i_load"] for r in use], [r["vout"] - r["D"] * r["vhs"] for r in use])
            nl = [r for r in rs if r["i_set"] == 0]
            off0 = (nl[0]["vout"] - nl[0]["D"] * nl[0]["vhs"]) if nl else None
            if s is not None:
                self.reff[sp] = (D, -s, c)
            self.say(f"  {D*100:6.1f}   {len(use):5d}          {(-s*1e3 if s is not None else float('nan')):8.0f}"
                     f"       {(c*1e3 if c is not None else float('nan')):8.1f}          "
                     f"{(off0*1e3 if off0 is not None else float('nan')):8.1f}")
        Ds = np.array([v[0] for v in self.reff.values()])
        Rs = np.array([v[1] for v in self.reff.values()])
        self.fitR = linfit(Ds, Rs) if len(Ds) >= 2 else (None, None)
        b, a = self.fitR
        if a is not None:
            self.rls_p, self.rhs_p = a, a + b
            self.say(f"  line through R_eff(D): R_LS' = {a*1e3:.0f} mohm (D = 0), R_HS' = {(a+b)*1e3:.0f} mohm (D = 1)"
                     f"  [both include the {self.dcr*1e3:.0f} mohm inductor DCR and the board path]")
        else:
            self.rls_p = self.rhs_p = None

        # --- VSW plateaus ---
        hs = [r for r in R if r["vsw_high"] is not None and r["i_load"] is not None]
        ls = [r for r in R if r["vsw_low"] is not None and r["i_load"] is not None]
        self.rhs_d = self.pooled([r["i_load"] for r in hs], [r["vhs"] - self.cal - r["vsw_high"] for r in hs],
                                 [r["sp"] for r in hs]) if hs else None
        self.rls_d = self.pooled([r["i_load"] for r in ls], [-r["vsw_low"] for r in ls],
                                 [r["sp"] for r in ls]) if ls else None
        self.say("\nSwitch resistance from the VSW plateaus (slope against load, pooled over duties):")
        self.say(f"  R_HS = {self.fmt_mohm(self.rhs_d)}  (VDD at the 1.4V test point to the VSW test point)")
        self.say(f"  R_LS = {self.fmt_mohm(self.rls_d)}  (VSW test point to ground)")
        if self.rls_d and self.rls_p is not None:
            rest = self.rls_p - self.rls_d - self.dcr
            self.say(f"  rest of the path R_eff(0) - R_LS - DCR = {rest*1e3:.0f} mohm (inductor terminals, traces, jacks)")
        per = []
        for sp, rs in self.by.items():
            h = [r for r in rs if r["vsw_high"] is not None and r["i_load"] is not None]
            s, _ = linfit([r["i_load"] for r in h], [r["vhs"] - r["vsw_high"] for r in h])
            g = [r["hi_gate"] - r["vsw_high"] for r in h if r["hi_gate"] is not None]
            per.append((rs[0]["D"], s, (min(g), max(g)) if g else None))
        self.say("  per duty: " + "; ".join(f"{d*100:.0f} %: R_HS {s*1e3:.0f} mohm, HS gate drive "
                                           f"{g[0]:.2f}-{g[1]:.2f} V" if (s is not None and g) else f"{d*100:.0f} %: -"
                                           for d, s, g in per))

        gl = {}
        for r in R:
            if r["hi_gate"] is not None and r["vsw_high"] is not None:
                gl.setdefault(r["i_set"], []).append(r["hi_gate"] - r["vsw_high"])
        self.gate = {k: float(np.median(v)) for k, v in sorted(gl.items())}
        if self.gate:
            self.say("  high-side gate drive (HI_PWM - VSW while on), median over duties: " +
                     ", ".join(f"{k*1e3:.0f} mA {v:.2f} V" for k, v in self.gate.items()))

        # --- efficiency and losses ---
        E = [r for r in R if r["eff"] is not None and r["i_set"] >= 0.025 and "eload_short" not in (r["note"] or "")]
        self.say("\nEfficiency (power at the VOUT test point / power into the board at the 1.4V test point):")
        if E:
            best = max(E, key=lambda r: r["eff"])
            self.say(f"  peak {best['eff']*100:.1f} % at {best['D']*100:.0f} % duty, {best['i_load']*1e3:.0f} mA "
                     f"(VOUT {best['vout']:.3f} V)")
            for target in (0.1, 0.2, 0.5):
                xs = [r for r in E if abs(r["i_set"] - target) < 1e-6]
                if xs:
                    self.say(f"  at {target*1e3:.0f} mA: " + ", ".join(f"{r['D']*100:.0f} % -> {r['eff']*100:.1f} %"
                                                                     for r in sorted(xs, key=lambda r: r["D"])))
        Es = [r for r in E if r["eff_sup"] is not None]
        if Es:
            bs = max(Es, key=lambda r: r["eff_sup"])
            w5 = [r for r in Es if abs(r["i_set"] - 0.5) < 1e-6]
            self.say(f"  at the supply terminals (leads included): peak {bs['eff_sup']*100:.1f} %"
                     + (", at 500 mA " + ", ".join(f"{r['D']*100:.0f} % -> {r['eff_sup']*100:.1f} %"
                                                   for r in sorted(w5, key=lambda r: r["D"])) if w5 else ""))
            lead = [((r["vdd_sup"] - r["vdd_board"] - self.cal) / r["i_in"]) for r in R
                    if r["i_in"] and r["i_in"] > 0.1 and r["vdd_sup"] and r["vdd_board"]]
            if lead:
                self.say(f"  supply lead and board resistance to the 1.4V test point: {np.median(lead)*1e3:.0f} mohm")
        self.say("  loss fit P0 + R_loss x (I^2 + dI^2/12):")
        for sp, rs in self.by.items():
            u = [r for r in rs if r["loss"] is not None and r["i_load"] is not None]
            s, c = linfit([r["i_load"] ** 2 + r["dI"] ** 2 / 12 for r in u], [r["loss"] for r in u])
            if s is not None:
                re = self.reff.get(sp, (None, None))[1]
                self.say(f"    {rs[0]['D']*100:5.1f} %: P0 {c*1e3:5.1f} mW, R_loss {s*1e3:4.0f} mohm"
                         + (f" (droop R_eff {re*1e3:.0f})" if re else ""))
        nl = [r["loss"] for r in R if r["i_set"] == 0 and r["loss"] is not None]
        if nl:
            self.say(f"  no-load input power {min(nl)*1e3:.1f} to {max(nl)*1e3:.1f} mW (logic, gate drive, ripple current)")

        # --- ripple ---
        self.say(f"\nOutput ripple (period-averaged VOUT, 0.5 us smoothing to remove the switching-edge spikes) against the model "
                 f"(C {self.C40*1e6:.0f} uF, ESR {self.esr40*1e3:.0f} mohm at 40 kHz):")
        self.rip = []
        for sp, rs in self.by.items():
            m = [r["rip_s"] for r in rs if r.get("rip_s") is not None]
            spk = [r["spike"] for r in rs if r.get("spike") is not None]
            if not m:                       # no saved captures: the per-point number (may include edge spikes)
                m = [r["ripple_fold_pp"] for r in rs if r["ripple_fold_pp"] is not None]
            raw = [r["ripple_pp"] for r in rs if r["ripple_pp"] is not None]
            D = rs[0]["D"]
            pred, di = ripple_model(D, self.vdd_nom, self.L, self.C40, self.esr40)
            if m:
                self.rip.append((D, float(np.median(m)), pred))
                self.say(f"  {D*100:5.1f} %: {np.median(m)*1e3:5.1f} mV p-p, model {pred*1e3:5.1f} mV, inductor ripple "
                         f"{di*1e3:.0f} mA p-p" + (f"; edge spikes up to {max(spk)*1e3:.0f} mV" if spk else ""))

        # --- limits and events ---
        notes = [(r["D"], r["i_set"], r["note"]) for r in R if r["note"]]
        if notes:
            self.say("\nLoad raising stopped at: " + "; ".join(f"{d*100:.0f} % at {i*1e3:.0f} mA ({n})" for d, i, n in notes))
        if self.events:
            self.say("Events: " + "; ".join(f"{e['stage']} (SP {e['sp']}) {e.get('note', '')}".strip() for e in self.events))
        tops = max((r["i_load"] or 0) for r in R)
        self.say(f"Highest load measured: {tops*1e3:.0f} mA")
        (self.out / "test3_summary.txt").write_text("\n".join(self.lines) + "\n")
        self.figure()
        self.gate_figure()

    def wave_ripple(self, r):
        """From a saved capture: VOUT ripple of the period-averaged waveform after a 0.5 us moving
        average (removes the edge spikes), and the spike amplitude the average removed."""
        r["rip_s"] = r["spike"] = None
        if not r.get("files"):
            return
        try:
            def load(ch):
                m = json.loads((self.out / f"{r['files']}_CH{ch}.json").read_text())
                raw = np.frombuffer((self.out / f"{r['files']}_CH{ch}.bin").read_bytes(), dtype="<u2").astype(float)
                return (raw - m["y_reference"]) * m["y_increment"] + m["y_origin"], m["x_increment"]
            v1, dt = load(1)
            v3, _ = load(3)
        except (FileNotFoundError, KeyError):
            return
        r["rip_s"], r["spike"] = fold_ripple(v1, v3, dt)

    @staticmethod
    def pooled(x, y, g):
        """Common slope with a separate intercept per group (duty)."""
        x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(g)
        xs, ys = [], []
        for k in np.unique(g):
            m = g == k
            if m.sum() >= 2:
                xs.append(x[m] - x[m].mean())
                ys.append(y[m] - y[m].mean())
        if not xs:
            return None
        xc, yc = np.concatenate(xs), np.concatenate(ys)
        return float((xc * yc).sum() / (xc * xc).sum()) if (xc * xc).sum() > 0 else None

    @staticmethod
    def fmt_mohm(v):
        return "?" if v is None else f"{v*1e3:.0f} mohm"

    # ------------------------------------------------------------------
    def figure(self):
        fig, axs = plt.subplots(2, 2, figsize=(10.4, 8.0), dpi=200)
        # (a) the scope's capture of the switching node near 50 % duty and 200 mA
        ax = axs[0, 0]
        cand = [r for r in self.R if r["files"] and (self.out / f"{r['files']}.png").exists()]
        if cand:
            r0 = min(cand, key=lambda r: abs(r["D"] - 0.5) + abs(r["i_set"] - 0.2))
            figlib.scope_panel(ax, self.out / f"{r0['files']}.png",
                               f"(a) Scope: {r0['D']*100:.0f} % duty, {r0['i_load']*1e3:.0f} mA", style=style)
        else:
            d = np.linspace(0, 1, 50)
            ax.plot(d * 100, d * self.vdd_nom, color=REF, lw=1.2, ls="--", label="D x VDD")
            for k, iload in enumerate(FIG_LOADS):
                pts = sorted([r for r in self.R if abs(r["i_set"] - iload) < 1e-6], key=lambda r: r["D"])
                if pts:
                    ax.plot([r["D"] * 100 for r in pts], [r["vout"] for r in pts], color=COLORS[k],
                            marker=MARKERS[k], ms=5, lw=1.5, label=f"{iload*1e3:.0f} mA")
            style(ax, "(a) Output voltage against duty", "HI_PWM duty (%)", "VOUT (V)")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        # (b) deviation from D x VDD against load: every duty on one line of slope -R_eff
        ax = axs[0, 1]
        sps = sorted(self.by, key=lambda sp: self.by[sp][0]["D"])
        ramp = [RAMP[int(round(i * (len(RAMP) - 1) / max(len(sps) - 1, 1)))] for i in range(len(sps))]
        allx, ally = [], []
        for k, sp in enumerate(sps):
            pts = [r for r in self.by[sp] if r["i_load"] is not None]
            x = [r["i_load"] * 1e3 for r in pts]
            y = [(r["vout"] - r["D"] * r["vhs"]) * 1e3 for r in pts]
            allx += x; ally += y
            ax.plot(x, y, ls="none", marker=MARKERS[k % len(MARKERS)], ms=4, color=ramp[k], label=f"{pts[0]['D']*100:.0f} %")
        b, a = self.fitR
        if a is not None:
            rm = (a + b * 0.5)
            xx = np.array([0, max(allx)])
            ax.plot(xx, -rm * xx, color=INK2, lw=1.2, ls="--", label=f"-{rm*1e3:.0f} mohm")
        txt = []
        if self.rhs_d and self.rls_d:
            txt.append(f"R_HS {self.rhs_d*1e3:.0f} mohm, R_LS {self.rls_d*1e3:.0f} mohm")
        txt.append(f"inductor DCR {self.dcr*1e3:.0f} mohm")
        ax.text(0.98, 0.97, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        style(ax, "(b) Output droop against load (all duties)", "Load current (mA)", "VOUT - D x VDD (mV)")
        ax.legend(title="duty", frameon=False, fontsize=7, title_fontsize=8, ncol=2, loc="lower left")
        # (c) efficiency vs load
        ax = axs[1, 0]
        sps = sorted(self.by, key=lambda sp: self.by[sp][0]["D"])
        ramp = [RAMP[int(round(i * (len(RAMP) - 1) / max(len(sps) - 1, 1)))] for i in range(len(sps))]
        for k, sp in enumerate(sps):
            pts = [r for r in self.by[sp] if r["eff"] is not None and r["i_set"] >= 0.025
                   and "eload_short" not in (r["note"] or "")]
            if pts:
                ax.plot([r["i_load"] * 1e3 for r in pts], [r["eff"] * 100 for r in pts], color=ramp[k],
                        marker=MARKERS[k % len(MARKERS)], ms=4, lw=1.5, label=f"{pts[0]['D']*100:.0f} %")
        style(ax, "(c) Efficiency against load", "Load current (mA)", "Efficiency (%)")
        ax.set_ylim(40, 100)
        ax.legend(title="duty", frameon=False, fontsize=7, title_fontsize=8, ncol=3, loc="lower center")
        # (d) ripple vs duty
        ax = axs[1, 1]
        if self.rip:
            dd = np.linspace(0.02, 0.98, 60)
            ax.plot(dd * 100, [ripple_model(x, self.vdd_nom, self.L, self.C40, self.esr40)[0] * 1e3 for x in dd],
                    color=REF, lw=1.2, ls="--", label=f"model ({self.C40*1e6:.0f} uF, {self.esr40*1e3:.0f} mohm)")
            ax.plot([x[0] * 100 for x in self.rip], [x[1] * 1e3 for x in self.rip], ls="none", marker="o", ms=6,
                    color=COLORS[0], label="measured")
        style(ax, "(d) Output ripple (peak-to-peak, edge spikes removed)", "HI_PWM duty (%)", "Ripple (mV)")
        ax.set_xlim(0, 100)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8, loc="lower center")
        if self.meta.get("dry_run"):
            fig.suptitle("DRY RUN: simulated bench, not measured data", color="#ec4647", fontsize=11)
        fig.tight_layout()
        fig.savefig(self.out / "fig10_power_stage.png")
        plt.close(fig)

    def waveform_figure(self):
        """One saved capture near 50 % duty and 200 mA: HI_PWM and VSW, then VOUT ripple."""
        cand = [r for r in self.R if r["files"]]
        if not cand:
            return
        r = min(cand, key=lambda r: abs(r["D"] - 0.5) + abs(r["i_set"] - 0.2))
        def load(ch):
            meta = json.loads((self.out / f"{r['files']}_CH{ch}.json").read_text())
            raw = np.frombuffer((self.out / f"{r['files']}_CH{ch}.bin").read_bytes(), dtype="<u2").astype(float)
            v = (raw - meta["y_reference"]) * meta["y_increment"] + meta["y_origin"]
            return v, meta["x_increment"]
        try:
            v1, dt = load(1)
            v2, _ = load(2)
            v3, _ = load(3)
        except FileNotFoundError:
            return
        spp = int((512 / PWM_CLK) / dt)
        hi = v1 > (np.percentile(v1, 2) + np.percentile(v1, 98)) / 2
        rise = np.flatnonzero(~hi[:-1] & hi[1:]) + 1
        s0 = int(rise[0] - spp * 0.1) if rise.size else 0
        s0 = max(s0, 0)
        sl = slice(s0, min(s0 + int(spp * 1.2), len(v1)))
        t = (np.arange(len(v1))[sl] - s0) * dt * 1e6
        fig, axs = plt.subplots(2, 1, figsize=(8, 5.5), dpi=150, sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
        axs[0].plot(t, v1[sl], color=COLORS[0], lw=1.2, label="HI_PWM (high-side gate)")
        axs[0].plot(t, v2[sl], color=COLORS[1], lw=1.2, label="VSW")
        style(axs[0], f"One switching period: {r['D']*100:.0f} % duty, {r['i_load']*1e3:.0f} mA", "", "Volts (V)")
        axs[0].legend(frameon=False, fontsize=8, loc="upper right")
        axs[1].plot(t, (v3[sl] - v3.mean()) * 1e3, color=COLORS[2], lw=1.2)
        style(axs[1], "VOUT ripple (AC)", "Time (us)", "mV")
        if self.meta.get("dry_run"):
            fig.suptitle("DRY RUN: simulated bench, not measured data", color="#ec4647", fontsize=11)
        fig.tight_layout()
        fig.savefig(self.out / "fig10e_waveforms.png")
        plt.close(fig)


def _gate_figure(self):
    """High-side gate drive (HI_PWM - VSW while the high side conducts) against load, each duty."""
    sps = sorted(self.by, key=lambda sp: self.by[sp][0]["D"])
    ramp = [RAMP[int(round(i * (len(RAMP) - 1) / max(len(sps) - 1, 1)))] for i in range(len(sps))]
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    for k, sp in enumerate(sps):
        pts = [r for r in self.by[sp] if r["hi_gate"] is not None and r["vsw_high"] is not None]
        ax.plot([r["i_load"] * 1e3 for r in pts], [r["hi_gate"] - r["vsw_high"] for r in pts], color=ramp[k],
                marker=MARKERS[k % len(MARKERS)], ms=3.5, lw=1.2, label=f"{pts[0]['D']*100:.0f} %")
    style(ax, "High-side gate drive against load", "Load current (mA)", "HI_PWM - VSW (V)")
    ax.legend(title="duty", frameon=False, fontsize=6.5, title_fontsize=7, ncol=3, loc="lower right")
    if self.meta.get("dry_run"):
        fig.suptitle("DRY RUN: simulated bench, not measured data", color="#ec4647", fontsize=10)
    fig.tight_layout()
    fig.savefig(self.out / "fig10f_gate_drive.png")
    plt.close(fig)


Analysis.gate_figure = _gate_figure


def zip_run(run):
    run = Path(run)
    z = run.parent / f"{run.name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(run.rglob("*")):
            if p.is_file():
                zf.write(p, Path(run.name) / p.relative_to(run))
    return z


def analyze(run, more=()):
    if np is None:
        print("Analysis skipped: python -m pip install numpy matplotlib")
        return None
    Analysis(run, more).go()
    z = zip_run(run)
    print(f"\nSend this file: {z}")
    return z


def main():
    if len(sys.argv) > 1:
        analyze(Path(sys.argv[1]), sys.argv[2:])
        return
    runs = sorted(p for p in (bl.DATA_DIR / "test3").glob("*") if p.is_dir() and not p.name.endswith("_dry"))
    runs = runs or sorted(p for p in (bl.DATA_DIR / "test3").glob("*") if p.is_dir())
    if not runs:
        sys.exit("No runs in data\\test3 yet.")
    analyze(runs[-1])


if __name__ == "__main__":
    main()
