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
    def __init__(self, clk, h):
        self.clk, self.h = clk, h
        core = h[1:255]
        self.mean_hits = core.mean() if core.sum() else 0
        self.dnl = np.full(256, np.nan)
        self.inl = np.full(256, np.nan)
        if self.mean_hits > 0:
            self.dnl[1:255] = core / self.mean_hits - 1
            run = np.concatenate([[0.0], np.cumsum(self.dnl[1:254])])      # INL at codes 1..254 (start edges)
            run -= np.linspace(run[0], run[-1], run.size)                   # endpoint fit
            self.inl[1:255] = run
        d, i_ = self.dnl[np.isfinite(self.dnl)], self.inl[np.isfinite(self.inl)]
        self.r = {"adc_clk_hz": clk, "periods": int(h.sum()), "mean_hits_per_code": float(self.mean_hits),
                  "dnl_min": float(d.min()) if d.size else None, "dnl_max": float(d.max()) if d.size else None,
                  "inl_min": float(i_.min()) if i_.size else None, "inl_max": float(i_.max()) if i_.size else None,
                  "inl_rms": float(np.sqrt(np.mean(i_ ** 2))) if i_.size else None,
                  "missing_codes": [int(k) for k in range(1, 255) if h[k] == 0],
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
        for name, group in (("coarse", self.coarse), ("fine", self.fine)):
            for clk, s in group.items():
                r = s.analyse()
                summ[name].append(r)
                L.append("")
                L.append(f"{name.capitalize()} DC sweep, ADC_CLK {mhz(clk)}: {r['points']} points"
                         + ("  [code falls with input: inverted]" if s.inverted else ""))
                if "offset_mV" not in r:
                    L.append("  not enough transitions")
                    continue
                L.append(f"  codes {r['first_code']} to {r['last_code']} between {r['T_first_V']:.4f} V and "
                         f"{r['T_last_V']:.4f} V")
                L.append(f"  offset {r['offset_mV']:+.1f} mV ({r['offset_ideal_lsb']:+.1f} ideal LSB); gain "
                         f"{r['gain']:.3f} x ideal span; measured code width {r['lsb_fit_mV']:.3f} mV "
                         f"(ideal {r['lsb_ideal_mV']:.3f} mV)")
                if r["input_step_lsb"] is not None:
                    L.append(f"  input steps {r['input_step_mV']:.2f} mV = {r['input_step_lsb']:.2f} code widths")
                if name == "coarse" or (name == "fine" and clk in self.density):
                    L.append("  DNL / INL: " + ("from the code-density test below" if clk in self.density
                                                  else "steps too coarse; see the fine sweep"))
                else:
                    L.append(f"  from transitions: DNL {r['dnl_min']:+.2f} to {r['dnl_max']:+.2f}, INL {r['inl_min']:+.2f} "
                             f"to {r['inl_max']:+.2f} (rms {r['inl_rms']:.2f}) LSB"
                             + ("  (limited by the input steps)" if (r["input_step_lsb"] or 0) > 0.5 else ""))
                if name == "coarse":
                    continue
                if r["noise_lsb"] is not None:
                    L.append(f"  input-referred noise {r['noise_lsb']:.2f} LSB rms")
                inl_rms = self.density[clk].r["inl_rms"] if clk in self.density else r["inl_rms"]
                e = enob(inl_rms, r["noise_lsb"])
                if e is not None:
                    L.append(f"  static ENOB {e:.2f} bits (INL{' from code density' if clk in self.density else ''} "
                             "and noise over the measured span)")
        for clk, d in self.density.items():
            r = d.r
            summ["density"].append(r)
            L.append("")
            if not r["mean_hits_per_code"]:
                L.append(f"Code density, ADC_CLK {mhz(clk)}: no hits recorded")
                continue
            L.append(f"Code density, ADC_CLK {mhz(clk)}: {r['periods']} periods, {r['mean_hits_per_code']:.0f} hits "
                     f"per code (DNL uncertainty about {r['dnl_noise_lsb']:.2f} LSB)")
            L.append(f"  DNL {r['dnl_min']:+.2f} to {r['dnl_max']:+.2f} LSB; INL {r['inl_min']:+.2f} to "
                     f"{r['inl_max']:+.2f} LSB (rms {r['inl_rms']:.2f})")
            L.append(f"  missing codes: {', '.join(map(str, r['missing_codes'])) if r['missing_codes'] else 'none'}")
            if r["end_hits"][0] < 2 * r["mean_hits_per_code"]:
                L.append("  WARNING: the triangle barely reaches the bottom code; lower the window start")
        tr = []
        for clk, s in self.fine.items():
            if hasattr(s, "dnl"):
                tr += [{"adc_clk": clk, "code": k, "T_V": s.T[k], "sigma_V": s.S[k], "dnl_dc": s.dnl[k], "inl_dc": s.inl[k],
                        "dnl_density": self.density[clk].dnl[k] if clk in self.density else None,
                        "inl_density": self.density[clk].inl[k] if clk in self.density else None} for k in range(256)]
        if tr:
            with open(self.out / "codes.csv", "w", newline="") as f:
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
        if not (self.coarse or self.fine or self.density):
            return False
        fig, axs = plt.subplots(2, 2, figsize=(10.4, 7.6), dpi=200)
        a, b, c, d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
        clks = sorted(set(self.coarse) | set(self.fine) | set(self.density))
        col = {k: COLORS[i % 2] for i, k in enumerate(clks)}
        mk = {k: MARKERS[i % 2] for i, k in enumerate(clks)}
        # (a) whole range
        vv = np.linspace(0, self.vdd, 1000)
        a.plot(vv, np.clip(np.floor(vv / (self.vdd / 256)), 0, 255), color="#999999", linewidth=1, linestyle="--",
               label="ideal, 0 V to VDD")
        for clk in clks:
            src = self.coarse.get(clk) or self.fine.get(clk)
            if src is not None and len(src.v):
                a.plot(src.v, src.mean, mk[clk], color=col[clk], ms=2.5, linestyle="none", label=f"ADC_CLK {mhz(clk)}")
        a.set_xlim(0, self.vdd)
        a.set_ylim(-5, 262)
        a.legend(frameon=False, fontsize=8, loc="upper left")
        style(a, "(a) Transfer curve, 0 V to VDD", "ADC input (V)", "Code (mean over periods)")
        # (b) the active window with the endpoint line
        for clk, s in self.fine.items():
            if len(s.v):
                b.plot(s.v * 1e3, s.mean, mk[clk], color=col[clk], ms=2, linestyle="none", label=f"ADC_CLK {mhz(clk)}")
                if hasattr(s, "lsb_fit"):
                    x = np.array([s.T[s.k0] - 0.5 * s.lsb_fit, s.T[s.k1] + 0.5 * s.lsb_fit])
                    b.plot(x * 1e3, [s.k0 - 0.5, s.k1 + 0.5], color=col[clk], linewidth=0.8, linestyle="--")
        b.legend(frameon=False, fontsize=8, loc="upper left")
        b.text(0.98, 0.03, "dashed: endpoint line", transform=b.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
        style(b, "(b) Active input range", "ADC input (mV)", "Code (mean over periods)")
        # (c, d) DNL and INL: density when present, else from DC transitions
        k = np.arange(256)
        meth = "code density" if self.density else "DC transitions"
        for clk in clks:
            if clk in self.density:
                dn, il = self.density[clk].dnl, self.density[clk].inl
            elif clk in self.fine and hasattr(self.fine[clk], "dnl"):
                dn, il = self.fine[clk].dnl, self.fine[clk].inl
            else:
                continue
            c.plot(k, dn, color=col[clk], linewidth=1.0, drawstyle="steps-mid", label=f"ADC_CLK {mhz(clk)}")
            d.plot(k, il, color=col[clk], linewidth=1.2, label=f"ADC_CLK {mhz(clk)}")
        for ax in (c, d):
            ax.axhline(0, color=INK, linewidth=0.8, linestyle="--")
            ax.set_xlim(0, 256)
            ax.legend(frameon=False, fontsize=8, loc="best")
        for y in (-0.5, 0.5):
            c.axhline(y, color="#999999", linewidth=0.8, linestyle=":")
        style(c, f"(c) DNL ({meth})", "Code", "DNL (LSB)")
        style(d, f"(d) INL, endpoint fit ({meth})", "Code", "INL (LSB)")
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
