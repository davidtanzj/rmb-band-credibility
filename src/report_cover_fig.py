"""Cover chart: where one-month options put the yuan, by distance from the weak edge.

Each hill is the average one-month risk-neutral density of typical days in a distance group
(the middle three-fifths of days by frozen-edge break probability), lightly smoothed. The
white lines split the hill into ten layers, each the contribution of about a tenth of those
days, from the lowest break probability at the bottom to the highest at the top. The
labels are the frozen-fix group medians in tab_break_by_distance.tex. Saved as a 300-dpi
image only, because a vector file would store values derived from licensed data.

Reads   data/processed/step05_smiles.csv, step07_break_probs.csv
Writes  report/figs/fig_cover.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter1d

from densities import svi_density_k

ROOT = Path(__file__).resolve().parents[1]
PR = ROOT / "data/processed"
SV = ["svi_a", "svi_b", "svi_rho", "svi_m", "svi_s"]
MUT, AX, EDGE, INK = "#6F665E", "#BDB5A8", "#94702B", "#2B2623"
# market, heading, line, tail (light, dark), body (light, dark)
MK = [("CNY", "Onshore (has the band)", "#A8443A", ("#E3B9B1", "#A8443A"), ("#F6E9E6", "#DDAFA6")),
      ("CNH", "Offshore (no band)", "#4A6A8A", ("#B9C9D8", "#4A6A8A"), ("#E9EEF3", "#AFC1D2"))]
BINS = [(200, 300, "2 to 3%"), (100, 200, "1 to 2%"), (50, 100, "0.5 to 1%"), (25, 50, "0.25 to 0.5%"), (-1e3, 25, "Under 0.25%")]
X0, X1, STEP = -3.6, 3.4, .30
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 10})
BOLD = dict(fontfamily="cmb10")


def load():
    b = pd.read_csv(PR / "step07_break_probs.csv", parse_dates=["date"], low_memory=False)
    b = b[b.is_default.astype(str).eq("True") & b.tenor.eq("1M") & (b.date >= "2015-08-11")]
    s = pd.read_csv(PR / "step05_smiles.csv", parse_dates=["date"], low_memory=False, usecols=["date", "market", "tenor", "reading"] + SV)
    m = b.merge(s, on=["date", "market", "tenor", "reading"]).reset_index(drop=True)
    m["d"] = 1e4 * np.log(m.band_U / m.CNY_1630)
    x = np.linspace(-6, 6, 601)                     # per cent beyond the quote-date weak edge
    k = x[None, :] / 100 + np.log(m.band_U / m.F).to_numpy()[:, None]
    return x, m, svi_density_k({c: m[c].to_numpy()[:, None] for c in SV}, k) / 100


def shade(ax, x, base, y, cols, z):
    """Vertical gradient from base to the top of y, clipped to the area under y."""
    p = PathPatch(MPath(np.r_[np.c_[x, base + y], np.c_[x[::-1], 0 * x + base]]), fc="none", ec="none")
    ax.add_patch(p)
    im = ax.imshow(np.linspace(0, 1, 256)[:, None], extent=[x[0], x[-1], base, base + y.max()], origin="lower", aspect="auto",
                   cmap=LinearSegmentedColormap.from_list("", cols), zorder=z, interpolation="bicubic")
    im.set_clip_path(p)


def main():
    x, m, q = load()
    v, inside, past = (x >= X0) & (x <= X1), (x >= X0) & (x <= 1e-9), (x <= X1) & (x >= -1e-9)
    f = plt.figure(figsize=(6.5, 4.35))
    for j, (mk, name, col, tail, body) in enumerate(MK):
        ax = f.add_axes([.008 + .578 * j, .085, .406, .84])
        for i, (lo, hi, lab) in enumerate(BINS):
            e = m.index[(m.market == mk) & (m.d > lo) & (m.d <= hi)]
            r = m.p_svi[e].rank(pct=True)
            typ = e[(r > .2) & (r <= .8)]
            y = gaussian_filter1d(q[typ].mean(0), 7)
            med, base, z = 100 * m.p_svi[e].median(), (4 - i) * STEP, 10 * i + 5
            print(f"VERIFY: {mk} {lab}: {len(e)} days, median {med:.1f}%, area drawn {100 * np.trapezoid(y[x >= -1e-9], x[x >= -1e-9]):.1f}%")
            ax.fill_between(x[v], base, base + y[v], color="white", lw=0, zorder=z)
            shade(ax, x[inside], base, y[inside], body, z + 1)
            shade(ax, x[past], base, y[past], tail, z + 1)
            cum = 0
            for g in np.array_split(typ[np.argsort(m.p_svi[typ].to_numpy())], 10)[:-1]:
                cum = cum + gaussian_filter1d(q[g].sum(0) / len(typ), 7)
                ax.plot(x[v], base + cum[v], color="white", lw=.55, alpha=.7, zorder=z + 2)
            ax.plot(x[v], base + y[v], color=col, lw=1.1, zorder=z + 3)
            ax.plot([X0, X1], [base] * 2, color=AX, lw=.5, zorder=z + 3)
            ax.text(X1 - .04, base + .045, f"{med:.0f}%", ha="right", color=col, fontsize=12.5, zorder=99, **BOLD)
            if j == 0:  # shared labels in the middle, so the chart is centred on the page
                f.text(.5, .085 + .84 * (base + .045 + .02) / 1.89, lab, ha="center", va="center", color=MUT, fontsize=9)
        ax.plot([0, 0], [0, 4 * STEP + .55], color=EDGE, lw=1.3, zorder=98)
        ax.text(0, 1.82, name, ha="center", color=col, fontsize=10.5, **BOLD)
        ax.text(0, -.05, "Weak edge", ha="center", va="top", color=EDGE, fontsize=9.5)
        ax.text(X0 + .05, -.05, "Stronger yuan", va="top", color=MUT, fontsize=8.5)
        ax.text(X1, -.05, "Weaker yuan", ha="right", va="top", color=MUT, fontsize=8.5)
        ax.set_xlim(X0, X1); ax.set_ylim(-.02, 1.87); ax.axis("off")
    f.text(.5, .085 + .84 * (4 * STEP + .3) / 1.89, "Distance from\nthe weak edge", color=INK, fontsize=9, ha="center", va="center")
    f.savefig(ROOT / "report/figs/fig_cover.png", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
