r"""
analyze_test2_static.py - Figure 9 and the static ADC numbers from a Test 2 run (DC sweeps).

    python scripts\analyze_test2_static.py data\test2\20261210_225342

Transitions. Every DC point holds the code of each of its 50 switching periods.
Codes far from the point's median (more than max(4, 4 x robust sigma)) are set
aside as stray codes. For each code k, P_k(V) = fraction of periods with
code >= k; a cumulative Gaussian fitted to P_k against the DMM input gives the
transition T_k (midpoint) and the input-referred noise (width).
Linear range: the longest run of codes whose 5-code mean width is within 30 %
of the ideal LSB (VDD / 256). There, T_k = a + b k is fitted:
    gain error = LSB / b - 1,  offset = a / LSB  (independently based line)
    DNL_k = (T_k+1 - T_k) / b - 1,   INL_k = (T_k - a - b k) / b
ENOB (ramp test): every period's code against the fitted line at its measured
input, e_rms in LSB (stray codes included), ENOB = 8 - log2(e_rms sqrt 12).
Also over the full 0 V to VDD span from the median curve (255 above the last point).
Frozen points (one code, no noise, mid-range) are dropped.
Writes analysis/fig9_adc.png, analysis/fig9e_adc_noise.png, analysis/test2_static_summary.txt.
"""
import csv
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import ndtri


def compute(run):
    run = Path(run)
    meta = json.loads((run / "run.json").read_text())
    VDD = meta["settings"].get("VDD_dmm") or 1.4
    LSB = VDD / 256


    def hist(s):
        h = np.zeros(256)
        for p in (s or "").split(";"):
            if ":" in p:
                k, n = p.split(":")
                h[int(k)] = float(n)
        return h


    rows = list(csv.DictReader(open(run / "points.csv")))
    data = {}
    for clk in (5e6, 20e6):
        R = [r for r in rows if r["stage"] in ("coarse", "fine") and float(r["adc_clk"]) == clk and r["v_in"]]
        keep = []
        for r in R:
            m, s = float(r["code_mean"]), float(r["code_std"])
            if s == 0 and 68 < m < 250:          # frozen ADC: one code, no noise, while the input moves
                continue
            keep.append(r)
        keep.sort(key=lambda r: float(r["v_in"]))
        V = np.array([float(r["v_in"]) for r in keep])
        H = np.array([hist(r["hist"]) for r in keep])
        data[clk] = (V, H, len(R) - len(keep))

    k_all = np.arange(256)


    def stats_point(h):
        """median, robust sigma (MAD), stray fraction (> 3 codes from the median... or 4 sigma)"""
        c = np.repeat(k_all, h.astype(int))
        med = np.median(c)
        mad = 1.4826 * np.median(np.abs(c - med))
        win = max(4, 4 * mad)
        stray = np.mean(np.abs(c - med) > win)
        return med, mad, stray, c, win


    def transitions(V, H):
        """T_k and sigma_k for every k where P(code >= k) crosses 0.5 (trimmed histograms)."""
        P = []
        for h in H:
            med, mad, stray, c, win = stats_point(h)
            ct = c[np.abs(c - med) <= win]
            P.append([np.mean(ct >= k) for k in k_all])
        P = np.array(P)
        T, S, N = np.full(256, np.nan), np.full(256, np.nan), np.zeros(256, int)
        for k in range(1, 256):
            p = P[:, k]
            if p.max() < 0.5 or p.min() > 0.5:
                continue
            i = np.argmax(p >= 0.5)          # first point at or above 0.5
            if i == 0:
                continue
            rough = np.interp(0.5, [p[i - 1], p[i]], [V[i - 1], V[i]]) if p[i] != p[i - 1] else V[i]
            sel = (np.abs(V - rough) < 0.03) & (p > 0.02) & (p < 0.98)
            if sel.sum() >= 3:
                z = ndtri(np.clip(p[sel], 1e-3, 1 - 1e-3))
                m, c0 = np.polyfit(V[sel], z, 1)
                if m > 0:
                    T[k], S[k], N[k] = -c0 / m, 1 / m, sel.sum()
                    continue
            T[k], N[k] = rough, sel.sum()
        return T, S, N, P


    out = {}
    for clk, (V, H, nfrozen) in data.items():
        T, S, N, P = transitions(V, H)
        pts = [stats_point(h)[:3] for h in H]
        med = np.array([p[0] for p in pts]); sig = np.array([p[1] for p in pts]); stray = np.array([p[2] for p in pts])
        w = np.diff(T)                                     # width of code k = T[k+1]-T[k]
        # linear range: longest run of codes whose 5-code mean width is within 30 % of the ideal LSB
        ws = np.convolve(np.nan_to_num(w, nan=0), np.ones(5) / 5, mode="same")
        good = np.abs(ws / LSB - 1) < 0.3
        best, cur = (0, -1), None
        for k in range(len(good)):
            if good[k] and np.isfinite(w[k]):
                cur = k if cur is None else cur
                if k - cur > best[1] - best[0]:
                    best = (cur, k)
            else:
                cur = None
        k0, k1 = best[0] + 1, best[1]                     # codes whose both edges are inside
        ks = np.arange(k0, k1 + 2)
        ok = np.isfinite(T[ks])
        b, a = np.polyfit(ks[ok], T[ks][ok], 1)           # T_k = a + b k  (independently based fit)
        lsb_fit = b
        dnl = (T[ks[1:]] - T[ks[:-1]]) / lsb_fit - 1      # code ks[:-1]
        inl = (T[ks] - (a + b * ks)) / lsb_fit
        # ramp-test ENOB: every period in the linear range against the fitted line
        lo, hi = T[k0], T[k1 + 1]
        errs, errs_ns = [], []
        for v, h in zip(V, H):
            if lo + 2 * LSB < v < hi - 2 * LSB:
                c = np.repeat(k_all, h.astype(int))
                ideal = (v - a) / b - 0.5                 # code centre at this input
                e = c - ideal
                errs.append(e)
                med_, mad_, _, _, win = stats_point(h)
                errs_ns.append(e[np.abs(c - med_) <= win])
        e = np.concatenate(errs); e_ns = np.concatenate(errs_ns)
        e_rms, e_ns_rms = np.sqrt(np.mean((e - e.mean()) ** 2)), np.sqrt(np.mean((e_ns - e_ns.mean()) ** 2))
        enob = 8 - np.log2(e_rms * np.sqrt(12))
        enob_ns = 8 - np.log2(e_ns_rms * np.sqrt(12))
        span = k1 + 1 - k0
        out[clk] = dict(V=V, med=med, sig=sig, stray=stray, T=T, S=S, k0=k0, k1=k1, a=a, b=b, dnl=dnl, inl=inl,
                        ks=ks, e=e, e_rms=e_rms, e_ns_rms=e_ns_rms, enob=enob, enob_ns=enob_ns, nfrozen=nfrozen)
        print(f"\n=== ADC_CLK {clk/1e6:g} MHz: {len(V)} points ({nfrozen} frozen dropped), ideal LSB {LSB*1e3:.3f} mV")
        print(f" linear range: codes {k0}..{k1} ({span} codes), input {T[k0]:.4f} .. {T[k1+1]:.4f} V")
        print(f" fit T_k = {a*1e3:.2f} mV + {b*1e3:.4f} mV x k ; gain {LSB/b:.4f} (gain error {(LSB/b-1)*100:+.2f} %)")
        kc = (k0 + k1) / 2
        print(f" offset: intercept {a*1e3:.1f} mV = {a/LSB:+.2f} LSB; error at mid-range code {kc:.0f}: "
              f"{(a + b*kc - kc*LSB)/LSB:+.2f} LSB")
        print(f" DNL {np.nanmin(dnl):+.2f} .. {np.nanmax(dnl):+.2f} LSB (rms {np.sqrt(np.nanmean(dnl**2)):.2f}); "
              f"INL {np.nanmin(inl):+.2f} .. {np.nanmax(inl):+.2f} LSB (rms {np.sqrt(np.nanmean(inl**2)):.2f}); "
              f"missing codes {int(np.sum(dnl <= -0.9))}; transitions not found {int(np.sum(~np.isfinite(T[ks])))}")
        sl = S[ks][np.isfinite(S[ks])]
        print(f" transition noise sigma: median {np.median(sl)/LSB:.2f} LSB ({np.median(sl)*1e3:.2f} mV)")
        print(f" ramp error rms {e_rms:.2f} LSB (strays out: {e_ns_rms:.2f}) -> ENOB {enob:.2f} bits ({enob_ns:.2f} without strays)")
        print(f" usable resolution over the linear range: log2({span}) = {np.log2(span):.2f}; error-limited "
              f"{np.log2(span) - np.log2(e_rms*np.sqrt(12)):.2f} bits")
        sm = (V > T[k0]) & (V < T[k1 + 1])
        print(f" stray periods in the linear range {np.mean(stray[sm])*100:.1f} %; sigma per point median {np.median(sig[sm]):.2f} LSB")
        # widths outside
        print(" code width (mV) by code band:", "; ".join(
            f"{c0}-{c1}: {np.nanmean(w[c0:c1])*1e3:.2f}" for c0, c1 in [(60, 68), (68, 72), (72, 100), (100, 128), (128, 140),
                                                                        (140, 160), (160, 200), (200, 254)]))


    print("\n--- per-point noise (trimmed std, LSB) by input band, and full-span ENOB ---")
    for clk, o in out.items():
        V, H = data[clk][0], data[clk][1]
        sd = []
        for h in H:
            med, mad, stray, c, win = stats_point(h)
            ct = c[np.abs(c - med) <= win]
            sd.append(ct.std())
        sd = np.array(sd); o["sd"] = sd
        bands = [(0, 0.3), (0.3, 0.42), (0.42, 0.55), (0.55, 0.68), (0.68, 0.74), (0.74, 0.77)]
        print(f"{clk/1e6:g} MHz: " + "; ".join(f"{a:.2f}-{b:.2f} V: sd {np.median(sd[(V>a)&(V<b)]):.2f}, stray "
                                             f"{np.mean(o['stray'][(V>a)&(V<b)])*100:.1f} %" for a, b in bands if ((V>a)&(V<b)).any()))
        # full span: input uniform 0..VDD, output = median code (255 above the last point)
        vv = np.linspace(0, VDD, 4001)
        cc = np.interp(vv, V, o["med"], right=255.0)
        for name, ref in (("ideal line", vv / LSB - 0.5), ("best-fit line", np.polyval(np.polyfit(vv, cc, 1), vv))):
            e = cc - ref
            r = np.sqrt(np.mean((e - e.mean()) ** 2))
            print(f"   full 0-VDD span vs {name}: error rms {r:.1f} LSB, max {np.max(np.abs(e-e.mean())):.0f} LSB -> ENOB {8-np.log2(r*np.sqrt(12)):.2f}")
    return out, VDD


def figures(out, VDD, dest):
    LSB = VDD / 256
    C = {5e6: "#257de0", 20e6: "#f47230"}
    M = {5e6: "o", 20e6: "s"}
    INK, INK2, GRID, REF, SHADE = "#191919", "#666666", "#e6e6e6", "#8c8c8c", "#f0f0f0"
    lab = lambda clk: f"ADC_CLK {clk/1e6:g} MHz"

    def style(ax, title, xl, yl):
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel(xl, color=INK2); ax.set_ylabel(yl, color=INK2)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999999")
        ax.tick_params(colors=INK2)

    o5 = out[5e6]
    fig, axs = plt.subplots(2, 2, figsize=(10.4, 8.0), dpi=200)
    # (a) transfer curve
    ax = axs[0, 0]
    ax.axvspan(o5["T"][o5["k0"]], o5["T"][o5["k1"] + 1], color=SHADE, zorder=0)
    v = np.linspace(0, 1.0, 100)
    ax.plot(v, np.clip(v / LSB, 0, 255), color=REF, ls="--", lw=1.2, label="ideal (0 to VDD = 0 to 255)")
    for clk, o in out.items():
        ax.plot(o["V"], o["med"], color=C[clk], lw=1.5, label=lab(clk))
    ax.text((o5["T"][o5["k0"]] + o5["T"][o5["k1"] + 1]) / 2, 8, "linear\nrange", ha="center", fontsize=8, color=INK2)
    ax.annotate("codes below 63-65\nnever appear", (0.15, 66), (0.12, 105), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle="-", color=REF))
    ax.annotate("255 by 0.77 V", (0.77, 250), (0.82, 215), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle="-", color=REF))
    style(ax, "(a) Transfer curve (median code per input)", "ADC input at ADC_IN_CHIP (V)", "Output code")
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 260)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    # (b) code width
    ax = axs[0, 1]
    ax.axvspan(o5["k0"], o5["k1"], color=SHADE, zorder=0)
    ax.axhline(LSB * 1e3, color=REF, ls="--", lw=1.2, label=f"ideal {LSB*1e3:.2f} mV")
    for clk, o in out.items():
        T = o["T"]; w = np.diff(T) * 1e3
        k = np.arange(len(w))
        ok = np.isfinite(w) & (w > 0)
        ax.plot(k[ok], w[ok], color=C[clk], marker=M[clk], ms=2.5, lw=0.8, label=lab(clk))
    ax.set_yscale("log")
    style(ax, "(b) Code width (input step per code)", "Code", "Width (mV)")
    ax.set_xlim(55, 256); ax.set_ylim(0.01, 300)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    # (c) DNL
    ax = axs[1, 0]
    ax.axhline(0, color=REF, lw=1)
    for clk, o in out.items():
        ax.plot(o["ks"][:-1], o["dnl"], color=C[clk], marker=M[clk], ms=4, lw=1,
                label=f"{lab(clk)}: {np.nanmin(o['dnl']):+.2f} to {np.nanmax(o['dnl']):+.2f}")
    style(ax, "(c) DNL across the linear range", "Code", "DNL (LSB)")
    ax.set_ylim(-1, 1)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    # (d) INL
    ax = axs[1, 1]
    ax.axhline(0, color=REF, lw=1)
    for clk, o in out.items():
        ax.plot(o["ks"], o["inl"], color=C[clk], marker=M[clk], ms=4, lw=1,
                label=f"{lab(clk)}: {np.nanmin(o['inl']):+.2f} to {np.nanmax(o['inl']):+.2f}")
    style(ax, "(d) INL across the linear range (best-fit line)", "Code", "INL (LSB)")
    ax.set_ylim(-1.5, 1.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(dest / "fig9_adc.png")
    plt.close(fig)

    # supplementary: noise, strays, error distribution
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), dpi=150)
    ax = axs[0]
    for clk, o in out.items():
        T, S = o["T"], o["S"]
        k = np.arange(256)
        ok = np.isfinite(S) & np.isfinite(T)
        ax.plot(T[ok], S[ok] * 1e3, ls="none", color=C[clk], marker=M[clk], ms=3, label=lab(clk))
    style(ax, "(e) Input-referred noise at each transition", "Transition voltage (V)", "Noise sigma (mV)")
    ax.set_yscale("log"); ax.set_xlim(0, 0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    for clk, o in out.items():
        ax.plot(o["V"], o["stray"] * 100, color=C[clk], lw=1, label=lab(clk))
    style(ax, "(f) Stray codes (far from the usual code)", "ADC input (V)", "Periods (%)")
    ax.set_xlim(0, 0.85)
    ax.legend(frameon=False, fontsize=8)
    ax = axs[2]
    bins = np.arange(-30.5, 31.5, 1)
    for clk, o in out.items():
        h, _ = np.histogram(o["e"] - np.median(o["e"]), bins)
        ax.step(bins[:-1] + 0.5, np.maximum(h, 0.8), where="mid", color=C[clk],
                label=f"{lab(clk)}: {o['e_rms']:.2f} LSB rms")
    style(ax, "(g) Code error in the linear range", "Error against the fitted line (LSB)", "Periods")
    ax.set_yscale("log"); ax.set_ylim(0.8, 3e4)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(dest / "fig9e_adc_noise.png")
    plt.close(fig)


def main():
    run = Path(sys.argv[1])
    dest = run / "analysis"
    dest.mkdir(exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        out, VDD = compute(run)
    text = buf.getvalue()
    print(text)
    (dest / "test2_static_summary.txt").write_text(text)
    figures(out, VDD, dest)
    print(f"Figures in {dest}")


if __name__ == "__main__":
    main()
