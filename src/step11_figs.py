"""Step 11 report figure: key results across robustness variants (LaTeX, Computer Modern)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = pd.read_csv(ROOT / "outputs/tables/step11_robustness.csv")
INK, MUT, GRID, AX = "#2B2623", "#6F665E", "#EAE6DE", "#BDB5A8"
CNY, CNH, EDGE = "#A8443A", "#4A6A8A", "#94702B"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AX, "axes.labelcolor": "#4F4742",
    "axes.labelsize": 9, "axes.linewidth": .7, "grid.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "axes.axisbelow": True,
    "pdf.fonttype": 42})
SHOW = {"vol_near_CNY": "Onshore vol near the edge (vol points)", "rr_slope_CNY": "Onshore risk reversal per 1% (vol points)",
        "tzfit_gap_near": "Truncated-plus-jump fit gap near the edge (vol)", "spot_gap_slope": "CNH minus CNY spot per 1% (bp)"}
f, ax = plt.subplots(2, 2, figsize=(6.3, 4.6), layout="constrained")
for a, (k, lab) in zip(ax.flat, SHOW.items()):
    t = R[R.result == k].reset_index(drop=True)
    yy = np.arange(len(t))[::-1]
    for y, (_, r) in zip(yy, t.iterrows()):
        c = CNY if r.significant_5pct else AX
        a.plot([r.ci_lo, r.ci_hi], [y, y], color=c, lw=1.3)
        a.plot(r.coef, y, "o", color=c, ms=3.5)
    a.axvline(0, color=MUT, lw=.7)
    a.set_yticks(yy, t.variant if a in ax[:, 0] else [""] * len(t))
    a.set_xlabel(lab)
f.savefig(ROOT / "report/figs/fig18_robustness.png", dpi=300); f.savefig(ROOT / "report/figs/fig18_robustness.pdf"); plt.close(f)
