r"""
analyze_test2.py - Figure 9 and the ADC numbers from a Test 2 run folder.

Runs at the end of test2_adc.py. By hand:
    python scripts\analyze_test2.py                      # newest run in data\test2
    python scripts\analyze_test2.py data\test2\20261210_160000

Method
    Each point holds the true input (DMM) and a histogram of the code seen in every
    switching period. For code k, P_k(V) = fraction of periods with code >= k. The
    transition T_k is where P_k crosses 0.5 (linear interpolation between points).
    Ideal: 1 LSB = VDD / 256, T_k = k LSB (code = floor(V x 256 / VDD)).
      offset      = T_1 - 1 LSB                       (LSB)
      gain error  = (T_255 - T_1) - 254 LSB           (LSB)
      DNL_k       = (T_k+1 - T_k) / LSB_fit - 1,  k = 1..254, LSB_fit = (T_255 - T_1) / 254
      INL_k       = (T_k - T_1) / LSB_fit - (k - 1)  (endpoint fit)
      missing code: width <= 0.1 LSB_fit, or a transition that never happens
      noise       = input-referred, from the 25-75 % span of P_k (Gaussian sigma), median over codes
      static ENOB = 8 - log2( sqrt(1/12 + rms(INL)^2 + noise^2) / sqrt(1/12) )
Writes <run>\analysis\: fig9_adc.png, transitions.csv, summary.txt, summary.json;
zips the run to data\test2\<run>.zip.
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


class Sweep:
    def __init__(self, clk, rows, vdd):
        rows = sorted((r for r in rows if fnum(r["v_in"]) is not None), key=lambda r: fnum(r["v_in"]))
        self.clk, self.vdd = clk, vdd
        self.lsb = vdd / 256
        self.v = np.array([fnum(r["v_in"]) for r in rows])
        self.H = np.array([parse_hist(r["hist"]) for r in rows])
        tot = self.H.sum(1, keepdims=True)
        tot[tot == 0] = 1
        self.P = np.cumsum(self.H[:, ::-1], axis=1)[:, ::-1] / tot      # P[:, k] = fraction with code >= k
        self.mean = np.array([fnum(r["code_mean"]) if fnum(r["code_mean"]) is not None else np.nan for r in rows])
        self.inverted = False
        if len(self.v) > 4 and np.corrcoef(self.v[~np.isnan(self.mean)], self.mean[~np.isnan(self.mean)])[0, 1] < 0:
            self.inverted = True        # code falls with input: flip so the rest of the maths reads the same
            self.H = self.H[:, ::-1]
            tot = self.H.sum(1, keepdims=True)
            tot[tot == 0] = 1
            self.P = np.cumsum(self.H[:, ::-1], axis=1)[:, ::-1] / tot
            self.mean = 255 - self.mean

    def crossing(self, p, level):
        """Input voltage where p (vs self.v) first crosses level going up, or nan."""
        above = np.nonzero(p >= level)[0]
        if above.size == 0:
            return np.nan
        j = above[0]
        if j == 0:
            return np.nan if p[0] > level + 0.25 else self.v[0]
        p0, p1, v0, v1 = p[j - 1], p[j], self.v[j - 1], self.v[j]
        return v0 + (level - p0) / (p1 - p0) * (v1 - v0) if p1 != p0 else v1

    def analyse(self):
        T = np.full(256, np.nan)
        S = np.full(256, np.nan)
        for k in range(1, 256):
            T[k] = self.crossing(self.P[:, k], 0.5)
            a, b = self.crossing(self.P[:, k], 0.25), self.crossing(self.P[:, k], 0.75)
            S[k] = (b - a) / 1.349 if np.isfinite(a) and np.isfinite(b) else np.nan
        self.T, self.sigma = T, S
        lsb = self.lsb
        res = {"adc_clk_hz": self.clk, "points": int(len(self.v)), "inverted": self.inverted,
               "lsb_ideal_mV": lsb * 1e3}
        if not (np.isfinite(T[1]) and np.isfinite(T[255])):
            # endpoints not both seen: fall back to the codes that were
            fin = np.nonzero(np.isfinite(T))[0]
            if fin.size < 3:
                self.res = res
                return res
            k0, k1 = fin[0], fin[-1]
        else:
            k0, k1 = 1, 255
        lsb_fit = (T[k1] - T[k0]) / (k1 - k0)
        res.update({"first_code_seen": int(k0), "last_code_seen": int(k1),
                    "offset_lsb": float((T[k0] - k0 * lsb) / lsb),
                    "gain_error_lsb": float(((T[k1] - T[k0]) - (k1 - k0) * lsb) / lsb),
                    "lsb_fit_mV": float(lsb_fit * 1e3)})
        width = np.diff(T[k0:k1 + 1])                      # widths of codes k0 .. k1-1
        self.dnl = np.full(256, np.nan)
        self.dnl[k0:k1] = width / lsb_fit - 1
        self.inl = np.full(256, np.nan)
        self.inl[k0:k1 + 1] = (T[k0:k1 + 1] - T[k0]) / lsb_fit - np.arange(k1 - k0 + 1)
        never = [k for k in range(k0, k1 + 1) if not np.isfinite(T[k])]
        missing = sorted(set(never) | {k for k in range(k0, k1) if np.isfinite(self.dnl[k]) and self.dnl[k] <= -0.9})
        d, i_ = self.dnl[np.isfinite(self.dnl)], self.inl[np.isfinite(self.inl)]
        noise = float(np.nanmedian(S[k0:k1 + 1]) / lsb) if np.isfinite(S[k0:k1 + 1]).any() else None
        rms_inl = float(np.sqrt(np.mean(i_ ** 2))) if i_.size else None
        enob = None
        if rms_inl is not None:
            tot = 1 / 12 + rms_inl ** 2 + (noise or 0) ** 2
            enob = float(8 - np.log2(np.sqrt(tot) / np.sqrt(1 / 12)))
        res.update({"dnl_min": float(d.min()) if d.size else None, "dnl_max": float(d.max()) if d.size else None,
                    "inl_min": float(i_.min()) if i_.size else None, "inl_max": float(i_.max()) if i_.size else None,
                    "inl_rms": rms_inl, "missing_codes": missing, "noise_lsb_rms": noise, "static_enob": enob})
        self.res = res
        return res


class Analysis:
    def __init__(self, run):
        self.run = Path(run)
        self.out = self.run / "analysis"
        self.out.mkdir(exist_ok=True)
        meta = json.loads((self.run / "run.json").read_text()) if (self.run / "run.json").exists() else {}
        st = meta.get("settings", {})
        self.vdd = st.get("VDD_dmm") or st.get("VDD") or bl.VDD_NOMINAL
        self.dry = meta.get("dry_run", False)
        with open(self.run / "points.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.check = [r for r in rows if r["sweep"] == "check"]
        by = {}
        for r in rows:
            if r["sweep"].startswith("sweep"):
                by.setdefault(float(r["adc_clk"]), []).append(r)
        self.sweeps = [Sweep(clk, rs, self.vdd) for clk, rs in sorted(by.items())]

    def go(self):
        lines = [f"Test 2 analysis: {self.run.name}" + ("  (DRY RUN: simulated numbers)" if self.dry else ""),
                 f"VDD = {self.vdd:.5f} V, ideal LSB = {self.vdd/256*1e3:.3f} mV (code = floor(V x 256 / VDD))", ""]
        for r in self.check:
            lines.append(f"Check: input {fnum(r['v_in']):.4f} V -> code {fnum(r['code_mean']):.2f} "
                         f"({fnum(r['samples_per_count']):.1f} samples per count)")
        summ = {"run": self.run.name, "dry_run": self.dry, "vdd": self.vdd, "sweeps": []}
        rows_t = []
        for s in self.sweeps:
            r = s.analyse()
            summ["sweeps"].append(r)
            lines.append("")
            lines.append(f"ADC_CLK {s.clk/1e6:g} MHz ({r['points']} points)" + ("  [code falls with input: inverted]"
                                                                               if s.inverted else ""))
            if "offset_lsb" not in r:
                lines.append("  not enough transitions to analyse")
                continue
            lines.append(f"  codes seen {r['first_code_seen']} to {r['last_code_seen']}")
            lines.append(f"  offset {r['offset_lsb']:+.2f} LSB, gain error {r['gain_error_lsb']:+.2f} LSB "
                         f"(fitted LSB {r['lsb_fit_mV']:.3f} mV vs ideal {r['lsb_ideal_mV']:.3f} mV)")
            lines.append(f"  DNL {r['dnl_min']:+.2f} to {r['dnl_max']:+.2f} LSB;  INL {r['inl_min']:+.2f} to "
                         f"{r['inl_max']:+.2f} LSB (rms {r['inl_rms']:.2f})")
            mc = r["missing_codes"]
            lines.append(f"  missing codes: {', '.join(map(str, mc)) if mc else 'none'}")
            if r["noise_lsb_rms"] is not None:
                lines.append(f"  input-referred noise {r['noise_lsb_rms']:.2f} LSB rms (median over codes)")
            if r["static_enob"] is not None:
                lines.append(f"  static ENOB {r['static_enob']:.2f} bits (from INL and noise; no dynamic test)")
            for k in range(1, 256):
                rows_t.append({"adc_clk": s.clk, "code": k, "T_V": s.T[k], "sigma_V": s.sigma[k],
                               "dnl": s.dnl[k] if hasattr(s, "dnl") else None,
                               "inl": s.inl[k] if hasattr(s, "inl") else None})
        if rows_t:
            with open(self.out / "transitions.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows_t[0].keys())
                w.writeheader()
                w.writerows(rows_t)
        self.figure()
        lines += ["", "Figure: analysis\\fig9_adc.png"]
        txt = "\n".join(lines)
        (self.out / "summary.txt").write_text(txt, encoding="utf-8")
        (self.out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
        print("\n" + txt)

    def figure(self):
        sw = [s for s in self.sweeps if hasattr(s, "dnl")]
        if not sw:
            return
        lsb = self.vdd / 256
        fig, axs = plt.subplots(2, 2, figsize=(10.4, 7.6), dpi=200)
        a, b, c, d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
        vv = np.linspace(0, self.vdd, 2000)
        a.plot(vv, np.clip(np.floor(vv / lsb), 0, 255), color=INK, linewidth=1, linestyle="--", label="ideal", zorder=1)
        for i, s in enumerate(sw):
            lab = f"ADC_CLK {s.clk/1e6:g} MHz"
            a.plot(s.v, s.mean, MARKERS[i], color=COLORS[i], ms=2.5, linestyle="none", label=lab, zorder=2)
            err = s.mean - (s.v / lsb - 0.5)
            keep = (s.mean > 0.5) & (s.mean < 254.5)
            b.plot(s.v[keep], err[keep], "-", color=COLORS[i], linewidth=1.0, label=lab)
            k = np.arange(256)
            c.plot(k, s.dnl, "-", color=COLORS[i], linewidth=1.0, drawstyle="steps-mid", label=lab)
            d.plot(k, s.inl, "-", color=COLORS[i], linewidth=1.2, label=lab)
        a.set_xlim(0, self.vdd)
        a.set_ylim(-5, 262)
        a.legend(frameon=False, fontsize=8, loc="upper left")
        style(a, "(a) Transfer curve", "ADC input (V)", "Code (mean over periods)")
        b.axhline(0, color=INK, linewidth=0.8, linestyle="--")
        b.legend(frameon=False, fontsize=8, loc="best")
        style(b, "(b) Error from ideal", "ADC input (V)", "Mean code − ideal (LSB)")
        for ax in (c, d):
            ax.axhline(0, color=INK, linewidth=0.8, linestyle="--")
            ax.set_xlim(0, 256)
            ax.legend(frameon=False, fontsize=8, loc="best")
        for y in (-0.5, 0.5):
            c.axhline(y, color="#999999", linewidth=0.8, linestyle=":")
        style(c, "(c) DNL", "Code", "DNL (LSB)")
        style(d, "(d) INL, endpoint fit", "Code", "INL (LSB)")
        fig.tight_layout()
        fig.savefig(self.out / "fig9_adc.png")
        plt.close(fig)


def zip_run(run):
    run = Path(run)
    z = run.parent / f"{run.name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(run.rglob("*")):
            if p.is_file():
                zf.write(p, Path(run.name) / p.relative_to(run))
    return z


def analyze(run):
    if np is None:
        print("Analysis skipped: python -m pip install numpy matplotlib")
        return None
    Analysis(run).go()
    z = zip_run(run)
    print(f"\nSend this file: {z}")
    return z


def main():
    if len(sys.argv) > 1:
        run = Path(sys.argv[1])
    else:
        runs = sorted(p for p in (bl.DATA_DIR / "test2").glob("*") if p.is_dir() and not p.name.endswith("_dry"))
        runs = runs or sorted(p for p in (bl.DATA_DIR / "test2").glob("*") if p.is_dir())
        if not runs:
            sys.exit("No runs in data\\test2 yet.")
        run = runs[-1]
    analyze(run)


if __name__ == "__main__":
    main()
