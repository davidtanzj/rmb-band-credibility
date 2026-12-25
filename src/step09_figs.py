"""Step 9 report figures (LaTeX, Computer Modern)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "report/figs"
R = pd.read_csv(ROOT / "outputs/tables/step09_regressions.csv")
X = pd.read_csv(ROOT / "data/processed/step09_dataset.csv", parse_dates=["date"])
INK, MUT, GRID, AX = "#2B2623", "#6F665E", "#EAE6DE", "#BDB5A8"
CNY, CNH, EDGE = "#A8443A", "#4A6A8A", "#94702B"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AX, "axes.labelcolor": "#4F4742",
    "axes.labelsize": 10, "axes.labelpad": 4, "axes.linewidth": .7, "grid.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9, "pdf.fonttype": 42, "lines.solid_capstyle": "round"})
COL = {"CNY": CNY, "CNH": CNH, "GAP": INK}
NM = {"CNY": "Onshore (CNY)", "CNH": "Offshore (CNH)", "GAP": "Onshore minus offshore"}
def save(f, n):
    f.savefig(FIGS / f"{n}.png", dpi=300); f.savefig(FIGS / f"{n}.pdf"); plt.close(f)

# fig15: 1M ATM vol and risk reversal by distance to the edge (binned means)
x = X[X.tenor == "1M"].copy()
bins, lab = [-1, .25, .5, 1, 2, 3, 10], ["$<$0.25", "0.25-0.5", "0.5-1", "1-2", "2-3", "$>$3"]
x["b"] = pd.cut(x.d, bins, labels=lab)
f, ax = plt.subplots(1, 2, figsize=(6.3, 2.8), layout="constrained")
xs = np.arange(len(lab))
for i, y in enumerate(("atm", "rr")):
    for j, m in enumerate(("CNY", "CNH")):
        t = x.groupby("b", observed=True)[f"{y}_{m}"].mean().reindex(lab)
        ax[i].bar(xs + (j - .5) * .38, t, width=.38, color=COL[m], label=NM[m])
    ax[i].set_xticks(xs, lab, rotation=30); ax[i].set_xlabel("Spot to weak edge (%)")
ax[0].set_ylabel("ATM vol (%)"); ax[1].set_ylabel("25D risk reversal (vol)")
ax[1].axhline(0, color=AX, lw=.7); ax[0].set_ylim(0, 6.6); ax[0].legend(loc="upper center", ncol=2, fontsize=8)
save(f, "fig15_vol_rr_by_distance")

# fig16: near-edge effects with 95% intervals (1M, controls and spot-gap control)
r = R[(R.tenor == "1M") & (R.spec == "near_edge_spotgap") & (R["var"] == "near")].set_index(["y", "market"])
names = {"atm": "ATM vol\n(vol points)", "rr": "Risk reversal\n(vol points)", "bowley": "Quantile skew", "tzfit": "Mixture fit\nerror (vol)"}
f, ax = plt.subplots(1, 4, figsize=(6.3, 2.6), layout="constrained")
for a, (y, nm) in zip(ax, names.items()):
    for j, m in enumerate(("CNY", "CNH", "GAP")):
        c, s = r.loc[(y, m), "coef"], r.loc[(y, m), "se"]
        a.errorbar(j, c, yerr=1.96 * s, fmt="o", color=COL[m], ms=4, capsize=2, lw=1)
    a.axhline(0, color=AX, lw=.7); a.set_xticks([0, 1, 2], ["CNY", "CNH", "Gap"]); a.set_xlim(-.6, 2.6)
    a.set_title(nm, fontsize=9, color=MUT)
ax[0].set_ylabel("Shift within 0.5% of the edge")
save(f, "fig16_near_edge_effects")
