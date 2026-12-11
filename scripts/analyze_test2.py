r"""
analyze_test2.py - Figure 9 and the ADC numbers from a Test 2 run folder.

Runs at the end of test2_adc.py. By hand:
    python scripts\analyze_test2.py                      # newest run in data\test2
    python scripts\analyze_test2.py data\test2\20261210_170000 [more run folders]

Extra folders are merged (for example a DC run and a later density run).

DC sweeps (stages coarse and fine). Each point holds the true input (DMM) and a
histogram of the code seen in every switching period. For code k,
P_k(V) = fraction of periods with code >= k; the transition T_k is where P_k
crosses 0.5. The ideal ADC spans 0 to VDD: 1 LSB = VDD / 256, T_k = k LSB.
    offset      = T_1 - 1 ideal LSB                        (mV and ideal LSB)
    gain        = (T_255 - T_1) / (254 ideal LSB)          (1.00 = ideal span)
    LSB_fit     = (T_255 - T_1) / 254                      (the measured code width)
    DNL_k       = (T_k+1 - T_k) / LSB_fit - 1
    INL_k       = (T_k - T_1) / LSB_fit - (k - 1)          (endpoint fit)
    noise       = Gaussian sigma from the 25-75 % span of P_k, in LSB_fit
DNL from DC steps is only as fine as the input steps: the summary prints the
step in LSB_fit.

Code density (stage density). A triangle that runs past both ends of the range
hits every code in proportion to its width:
    DNL_k = h_k / mean(h_1 .. h_254) - 1,  k = 1..254
    INL_k = running sum of DNL, endpoint-corrected
    missing code: h_k = 0
When density data exists, it supplies DNL and INL; the DC sweep supplies
offset and gain.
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

COLORS = ["#257de0", "#f47230"]          # validated categorical slots 1-2
MARKERS = ["o", "s"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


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


def parse_hist(s):
    h = np.zeros(256)
    for part in (s or "").split(";"):
        if ":" in part:
            k, n = part.split(":")
            h[int(k)] = float(n)
    return h


def mhz(clk):
    return f"{clk/1e6:g} MHz"


class DCSweep:
    def __init__(self, clk, rows, vdd):
        rows = sorted((r for r in rows if fnum(r["v_in"]) is not None and r["hist"]), key=lambda r: fnum(r["v_in"]))
        self.clk, self.vdd, self.lsb = clk, vdd, vdd / 256
        self.v = np.array([fnum(r["v_in"]) for r in rows])
        self.H = np.array([parse_hist(r["hist"]) for r in rows]) if rows else np.zeros((0, 256))
        self.mean = np.array([fnum(r["code_mean"]) for r in rows], dtype=float)
        self.inverted = bool(len(self.v) > 4 and np.corrcoef(self.v, self.mean)[0, 1] < 0)
        if self.inverted:
            self.H, self.mean = self.H[:, ::-1], 255 - self.mean
        tot = self.H.sum(1, keepdims=True)
        tot[tot == 0] = 1
        self.P = np.cumsum(self.H[:, ::-1], axis=1)[:, ::-1] / tot     # P[:, k] = fraction with code >= k
        k = np.arange(256)
        cum = np.cumsum(self.H, axis=1) / tot
        self.med = np.array([float(np.searchsorted(c, 0.5)) for c in cum]) if len(self.v) else np.array([])
        self.mode = self.H.argmax(1) if len(self.v) else np.array([])
        # stray codes: periods more than 3 codes from the point's most common code
        self.stray = np.array([h[np.abs(k - m) > 3].sum() / max(h.sum(), 1) for h, m in zip(self.H, self.mode)])
        # mean of the periods within 3 codes of the usual code: sub-LSB resolution, strays left out
        self.tmean = np.array([float((h * k)[np.abs(k - m) <= 3].sum() / max(h[np.abs(k - m) <= 3].sum(), 1))
                               for h, m in zip(self.H, self.mode)]) if len(self.v) else np.array([])

    def local_width(self, span=5):
        """Input change per code (V) around each point, from a straight fit to `span` neighbours."""
        w = np.full(len(self.v), np.nan)
        for i in range(len(self.v)):
            j0, j1 = max(0, i - span // 2), min(len(self.v), i + span // 2 + 1)
            if j1 - j0 >= 3 and np.ptp(self.v[j0:j1]) > 0:
                s = np.polyfit(self.v[j0:j1], self.med[j0:j1], 1)[0]
                w[i] = 1 / s if s > 1e-6 else np.inf
        return w

    def linear(self, tol=0.3):
        """The longest input range where the code width is within tol of the ideal LSB:
        gain, offset and INL there, from the median code of each point."""
        if len(self.v) < 8:
            return None
        w = self.local_width()
        good = np.isfinite(w) & (np.abs(w / self.lsb - 1) < tol)
        best, cur = (0, 0), None
        for i, g in enumerate(good):
            if g and cur is None:
                cur = i
            if (not g or i == len(good) - 1) and cur is not None:
                end = i + 1 if g else i
                if end - cur > best[1] - best[0]:
                    best = (cur, end)
                cur = None
        i0, i1 = best
        if i1 - i0 < 6:
            return None
        sel = slice(i0 + 1, i1 - 1)                       # drop the edge points, where the slope is changing
        v, c = self.v[sel], self.tmean[sel]
        a, b = np.polyfit(v, c, 1)
        resid = c - (a * v + b)
        ideal = 1 / self.lsb
        vmid = float(np.mean(v))
        self.lin = {"v": v, "code": c, "inl": resid, "fit": (a, b)}
        return {"v_from": float(v[0]), "v_to": float(v[-1]), "code_from": float(c[0]), "code_to": float(c[-1]),
                "codes_spanned": float(c[-1] - c[0]), "code_width_mV": float(1e3 / a), "gain": float(a / ideal),
                "offset_lsb": float((a * vmid + b) - (vmid / self.lsb - 0.5)),
                "inl_rms": float(resid.std()), "inl_max": float(np.abs(resid).max()),   # mean code vs input line
                "stray_pct": float(100 * self.stray[sel].mean()), "points": int(len(v))}

    def ends(self):
        """Where the code stops following the input at each end."""
        lo = float(np.median(self.med[:3])) if len(self.med) >= 3 else None
        top = np.nonzero(self.med >= 250)[0]
        return {"bottom_code": lo, "v_reaches_250": float(self.v[top[0]]) if top.size else None}

    def crossing(self, p, level):
        above = np.nonzero(p >= level)[0]
        if above.size == 0:
            return np.nan
        j = above[0]
        if j == 0:
            return np.nan if p[0] > level + 0.25 else self.v[0]
        p0, p1, v0, v1 = p[j - 1], p[j], self.v[j - 1], self.v[j]
        return v0 + (level - p0) / (p1 - p0) * (v1 - v0) if p1 != p0 else v1

    def analyse(self):
        T, S = np.full(256, np.nan), np.full(256, np.nan)
        for k in range(1, 256):
            T[k] = self.crossing(self.P[:, k], 0.5)
            a, b = self.crossing(self.P[:, k], 0.25), self.crossing(self.P[:, k], 0.75)
            S[k] = (b - a) / 1.349 if np.isfinite(a) and np.isfinite(b) else np.nan
        self.T, self.S = T, S
        r = {"adc_clk_hz": self.clk, "points": int(len(self.v)), "inverted": self.inverted}
        fin = np.nonzero(np.isfinite(T))[0]
        if fin.size < 3:
            self.r = r
            return r
        k0, k1 = (1, 255) if np.isfinite(T[1]) and np.isfinite(T[255]) else (int(fin[0]), int(fin[-1]))
        lsb_fit = (T[k1] - T[k0]) / (k1 - k0)
        inside = (self.v > T[k0]) & (self.v < T[k1])
        dv = np.diff(np.unique(np.round(self.v[inside], 5))) if inside.sum() > 3 else np.array([])
        step = float(np.median(dv)) if dv.size else None
        self.k0, self.k1, self.lsb_fit = k0, k1, lsb_fit
        self.dnl = np.full(256, np.nan)
        self.dnl[k0:k1] = np.diff(T[k0:k1 + 1]) / lsb_fit - 1
        self.inl = np.full(256, np.nan)
        self.inl[k0:k1 + 1] = (T[k0:k1 + 1] - T[k0]) / lsb_fit - np.arange(k1 - k0 + 1)
        d, i_ = self.dnl[np.isfinite(self.dnl)], self.inl[np.isfinite(self.inl)]
        r.update({"first_code": k0, "last_code": k1,
                  "T_first_V": float(T[k0]), "T_last_V": float(T[k1]),
                  "offset_mV": float((T[k0] - k0 * self.lsb) * 1e3),
                  "offset_ideal_lsb": float((T[k0] - k0 * self.lsb) / self.lsb),
                  "gain": float((T[k1] - T[k0]) / ((k1 - k0) * self.lsb)),
                  "lsb_fit_mV": float(lsb_fit * 1e3), "lsb_ideal_mV": float(self.lsb * 1e3),
                  "input_step_mV": None if step is None else step * 1e3,
                  "input_step_lsb": None if step is None else step / lsb_fit,
                  "dnl_min": float(d.min()), "dnl_max": float(d.max()),
                  "inl_min": float(i_.min()), "inl_max": float(i_.max()),
                  "inl_rms": float(np.sqrt(np.mean(i_ ** 2))),
                  "never_seen": [k for k in range(k0, k1 + 1) if not np.isfinite(T[k])],
                  "noise_lsb": float(np.nanmedian(S[k0:k1 + 1]) / lsb_fit) if np.isfinite(S[k0:k1 + 1]).any() else None})
        self.r = r
        return r


class Density:
    """Code-density DNL/INL over codes c0..c1 (default 1..254): DNL_k = h_k / mean - 1."""
    def __init__(self, clk, h, rng=None):
        self.clk, self.h = clk, h
        c0, c1 = (1, 254) if rng is None else (int(np.ceil(rng[0])) + 1, int(np.floor(rng[1])) - 1)
        self.c0, self.c1 = c0, c1
        core = h[c0:c1 + 1]
        self.mean_hits = core.mean() if core.sum() else 0
        self.dnl = np.full(256, np.nan)
        self.inl = np.full(256, np.nan)
        if self.mean_hits > 0:
            self.dnl[c0:c1 + 1] = core / self.mean_hits - 1
            run = np.concatenate([[0.0], np.cumsum(self.dnl[c0:c1])])     # INL at the start edges of c0..c1
            run -= np.linspace(run[0], run[-1], run.size)                 # endpoint fit
            self.inl[c0:c1 + 1] = run
        d, i_ = self.dnl[np.isfinite(self.dnl)], self.inl[np.isfinite(self.inl)]
        self.r = {"adc_clk_hz": clk, "codes": [c0, c1], "periods": int(h.sum()),
                  "mean_hits_per_code": float(self.mean_hits),
                  "dnl_min": float(d.min()) if d.size else None, "dnl_max": float(d.max()) if d.size else None,
                  "inl_min": float(i_.min()) if i_.size else None, "inl_max": float(i_.max()) if i_.size else None,
                  "inl_rms": float(np.sqrt(np.mean(i_ ** 2))) if i_.size else None,
                  "missing_codes": [int(k) for k in range(c0, c1 + 1) if h[k] == 0],
                  "dnl_noise_lsb": float(1 / np.sqrt(self.mean_hits)) if self.mean_hits else None,
                  "end_hits": [int(h[0]), int(h[255])]}


def enob(inl_rms, noise):
    if inl_rms is None:
        return None
    tot = 1 / 12 + inl_rms ** 2 + (noise or 0) ** 2
    return float(8 - np.log2(np.sqrt(tot) / np.sqrt(1 / 12)))


class Analysis:
    def __init__(self, run, more=()):
        self.run = Path(run)
        self.out = self.run / "analysis"
        self.out.mkdir(exist_ok=True)
        meta = json.loads((self.run / "run.json").read_text()) if (self.run / "run.json").exists() else {}
        st = meta.get("settings", {})
        self.vdd = st.get("VDD_dmm") or st.get("VDD") or bl.VDD_NOMINAL
        self.kp = st.get("KP")
        self.dry = meta.get("dry_run", False)
        rows = []
        for folder in [self.run, *[Path(m) for m in more]]:
            if (folder / "points.csv").exists():
                with open(folder / "points.csv", newline="") as f:
                    for r in csv.DictReader(f):
                        r.setdefault("stage", r.get("sweep", ""))     # older runs called the column 'sweep'
                        if r["stage"].startswith("sweep"):
                            r["stage"] = "fine"
                        rows.append(r)
        self.check = [r for r in rows if r["stage"] == "check"]
        self.events = [r for r in rows if r["stage"] in ("latched", "overlap_cleared", "frozen", "skipped")]
        group = lambda stage: {float(r["adc_clk"]): [x for x in rows if x["stage"] == stage and float(x["adc_clk"]) == float(r["adc_clk"])]
                               for r in rows if r["stage"] == stage}
        self.coarse = {c: DCSweep(c, rs, self.vdd) for c, rs in sorted(group("coarse").items())}
        self.fine = {c: DCSweep(c, rs, self.vdd) for c, rs in sorted(group("fine").items())}
        dens = {}
        for r in rows:
            if r["stage"] == "density":
                dens[float(r["adc_clk"])] = dens.get(float(r["adc_clk"]), np.zeros(256)) + parse_hist(r["hist"])
        self.density = {c: Density(c, h) for c, h in sorted(dens.items())}

    def go(self):
        L = [f"Test 2 analysis: {self.run.name}" + ("  (DRY RUN: simulated numbers)" if self.dry else ""),
             f"VDD = {self.vdd:.5f} V; ideal ADC: 0 V to VDD, 1 LSB = {self.vdd/256*1e3:.3f} mV" +
             (f"; readout Kp = {self.kp}" if self.kp else ""), ""]
        for r in self.check:
            L.append(f"Check: input {fnum(r['v_in']):.4f} V -> code {fnum(r['code_mean']):.2f}"
                     + (f", ADC input source {fnum(r['i_supply2'])*1e3:.1f} mA" if fnum(r.get('i_supply2')) is not None else ""))
        for e in self.events:
            kind = {"latched": "Latched (power cycled)", "overlap_cleared": "Shoot-through, cleared by itself",
                    "frozen": "Freeze (reset)", "skipped": "Point skipped"}.get(e["stage"], e["stage"])
            L.append(f"{kind} at input {fnum(e['v_in']) if fnum(e['v_in']) is not None else float('nan'):.4f} V, "
                     f"point {e['n']}")
        summ = {"run": self.run.name, "dry_run": self.dry, "vdd": self.vdd, "coarse": [], "fine": [], "density": [],
                "events": [{"stage": e["stage"], "v_in": fnum(e["v_in"]), "n": e["n"]} for e in self.events]}
        self.lin_ranges = {}
        for name, group in (("coarse", self.coarse), ("fine", self.fine)):
            for clk, s in group.items():
                if name == "coarse" and clk in self.fine:
                    L.append("")
                    e = s.ends()
                    L.append(f"Coarse scan, ADC_CLK {mhz(clk)}: {len(s.v)} points; code {e['bottom_code']:.0f} at the lowest "
                             f"inputs" + (f", 250 reached at {e['v_reaches_250']:.3f} V" if e["v_reaches_250"] else ""))
                    continue
                r = s.linear()
                e = s.ends()
                summ[name].append({"adc_clk_hz": clk, "linear": r, "ends": e, "points": len(s.v)})
                L.append("")
                L.append(f"{name.capitalize()} DC sweep, ADC_CLK {mhz(clk)}: {len(s.v)} points (median code per point)")
                if r is None:
                    L.append("  no range where the code width is within 30 % of the ideal LSB")
                    continue
                self.lin_ranges[clk] = (r["code_from"], r["code_to"], r["v_from"], r["v_to"])
                L.append(f"  linear range {r['v_from']:.3f} to {r['v_to']:.3f} V, codes {r['code_from']:.0f} to "
                         f"{r['code_to']:.0f} ({r['codes_spanned']:.0f} codes)")
                L.append(f"  there: code width {r['code_width_mV']:.2f} mV (ideal {s.lsb*1e3:.2f}), gain {r['gain']:.3f}, "
                         f"offset {r['offset_lsb']:+.1f} LSB from ideal, INL {r['inl_rms']:.2f} LSB rms "
                         f"({r['inl_max']:.2f} max; mean code vs a straight line, DC steps)")
                L.append(f"  stray codes (more than 3 from the point's usual code): {r['stray_pct']:.1f} % of periods")
                L.append(f"  below {r['v_from']:.2f} V the code flattens to {e['bottom_code']:.0f} (codes below never appear)"
                         + (f"; above {r['v_to']:.2f} V it races to 255, reaching 250 by {e['v_reaches_250']:.3f} V"
                            if e["v_reaches_250"] else ""))
                nz = s.ends()
                ok = np.isfinite(s.med)
                L.append(f"  usable range about {r['v_to'] - r['v_from']:.2f} V = {r['codes_spanned']:.0f} codes "
                         f"= {np.log2(max(r['codes_spanned'], 1)):.1f} bits, against 8 bits over 0 V to VDD")
        for clk in list(self.density):
            if clk in self.lin_ranges:        # normalise over the linear range only
                self.density[clk] = Density(clk, self.density[clk].h, self.lin_ranges[clk][:2])
        for clk, d in self.density.items():
            r = d.r
            summ["density"].append(r)
            L.append("")
            if not r["mean_hits_per_code"]:
                L.append(f"Code density, ADC_CLK {mhz(clk)}: no hits recorded")
                continue
            L.append(f"Code density, ADC_CLK {mhz(clk)}: codes {r['codes'][0]} to {r['codes'][1]}, {r['periods']} periods, "
                     f"{r['mean_hits_per_code']:.0f} hits per code (DNL uncertainty about {r['dnl_noise_lsb']:.2f} LSB)")
            L.append(f"  DNL {r['dnl_min']:+.2f} to {r['dnl_max']:+.2f} LSB; INL {r['inl_min']:+.2f} to "
                     f"{r['inl_max']:+.2f} LSB (rms {r['inl_rms']:.2f})")
            L.append(f"  missing codes: {', '.join(map(str, r['missing_codes'])) if r['missing_codes'] else 'none'}")
        tr = []
        for clk, s_ in self.fine.items():
            for v, md, mo, st in zip(s_.v, s_.med, s_.mode, s_.stray):
                tr.append({"adc_clk": clk, "v_in": v, "code_median": md, "code_mode": mo, "stray_frac": st})
        if tr:
            with open(self.out / "points_summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=tr[0].keys())
                w.writeheader()
                w.writerows(tr)
        if self.figure():
            L += ["", "Figure: analysis\\fig9_adc.png"]
        txt = "\n".join(L)
        (self.out / "summary.txt").write_text(txt, encoding="utf-8")
        (self.out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
        print("\n" + txt)

    def figure(self):
        sweeps = self.fine or self.coarse
        if not sweeps:
            return False
        fig, axs = plt.subplots(2, 2, figsize=(10.4, 7.6), dpi=200)
        a, b, c, d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
        clks = sorted(sweeps)
        col = {k: COLORS[i % 2] for i, k in enumerate(clks)}
        mk = {k: MARKERS[i % 2] for i, k in enumerate(clks)}
        lsb = self.vdd / 256
        vv = np.linspace(0, self.vdd, 1000)
        # (a) transfer curve
        a.plot(vv, np.clip(np.floor(vv / lsb), 0, 255), color="#999999", linewidth=1, linestyle="--",
               label="ideal, 0 V to VDD")
        for clk in clks:
            s = sweeps[clk]
            a.plot(s.v, s.med, mk[clk], color=col[clk], ms=2.5, linestyle="none", label=f"ADC_CLK {mhz(clk)}")
        if self.lin_ranges:
            v0 = min(r[2] for r in self.lin_ranges.values())
            v1 = max(r[3] for r in self.lin_ranges.values())
            for ax in (a, b):
                ax.axvspan(v0, v1, color="#e9f2fc", zorder=0)
            a.text((v0 + v1) / 2, 245, "linear range", ha="center", fontsize=8, color=INK2)
        a.set_xlim(0, self.vdd)
        a.set_ylim(-5, 262)
        a.legend(frameon=False, fontsize=8, loc="upper left")
        style(a, "(a) Transfer curve", "ADC input (V)", "Code (median per point)")
        # (b) code width along the input
        for clk in clks:
            s = sweeps[clk]
            w = s.local_width() * 1e3
            ok = np.isfinite(w) & (w > 0)
            b.plot(s.v[ok], w[ok], "-", color=col[clk], linewidth=1.2, label=f"ADC_CLK {mhz(clk)}")
        b.axhline(lsb * 1e3, color=INK, linewidth=0.8, linestyle="--")
        b.text(0.02, lsb * 1e3 * 1.15, f"ideal {lsb*1e3:.2f} mV", transform=b.get_yaxis_transform(), fontsize=8,
               color=INK2)
        b.set_yscale("log")
        b.set_ylim(0.1, 300)
        b.set_xlim(0, self.vdd)
        b.legend(frameon=False, fontsize=8, loc="upper right")
        style(b, "(b) Code width along the input", "ADC input (V)", "Input per code (mV, log)")
        # (c) INL in the linear range: density if present, else DC residual
        for clk in clks:
            if clk in self.density and self.density[clk].mean_hits:
                k = np.arange(256)
                c.plot(k, self.density[clk].inl, color=col[clk], linewidth=1.2, label=f"{mhz(clk)}, code density")
            elif hasattr(sweeps[clk], "lin"):
                ln = sweeps[clk].lin
                c.plot(ln["code"], ln["inl"], mk[clk] + "-", color=col[clk], ms=3, linewidth=0.8,
                       label=f"{mhz(clk)}, DC steps")
        c.axhline(0, color=INK, linewidth=0.8, linestyle="--")
        for y in (-0.5, 0.5):
            c.axhline(y, color="#999999", linewidth=0.8, linestyle=":")
        c.legend(frameon=False, fontsize=8, loc="best")
        style(c, "(c) INL in the linear range", "Code", "INL (LSB, straight-line fit)")
        # (d) stray codes
        for clk in clks:
            s = sweeps[clk]
            d.plot(s.v, 100 * s.stray, mk[clk], color=col[clk], ms=2.5, linestyle="none", label=f"ADC_CLK {mhz(clk)}")
        d.set_xlim(0, self.vdd)
        d.legend(frameon=False, fontsize=8, loc="upper left")
        style(d, "(d) Stray codes", "ADC input (V)", "Periods > 3 codes from usual (%)")
        fig.tight_layout()
        fig.savefig(self.out / "fig9_adc.png")
        plt.close(fig)
        return True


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
    runs = sorted(p for p in (bl.DATA_DIR / "test2").glob("*") if p.is_dir() and not p.name.endswith("_dry"))
    runs = runs or sorted(p for p in (bl.DATA_DIR / "test2").glob("*") if p.is_dir())
    if not runs:
        sys.exit("No runs in data\\test2 yet.")
    analyze(runs[-1])


if __name__ == "__main__":
    main()
