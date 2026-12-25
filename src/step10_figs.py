"""Step 10 report figure: gap paths around the dated episodes (LaTeX, Computer Modern)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from step10_gap_events import EPISODES, window

ROOT = Path(__file__).resolve().parents[1]
G = pd.read_csv(ROOT / "data/processed/step10_gaps.csv", parse_dates=["date"])
x = G[G.tenor == "1M"].set_index("date")
INK, MUT, GRID, AX = "#2B2623", "#6F665E", "#EAE6DE", "#BDB5A8"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AX, "axes.labelcolor": "#4F4742",
    "axes.labelsize": 10, "axes.labelpad": 4, "axes.linewidth": .7, "grid.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42, "lines.solid_capstyle": "round"})
# muted Chinese palette: cinnabar, porcelain blue, antique gold, jade, ink grey, plum
C = ["#A8443A", "#4A6A8A", "#94702B", "#4F7F6A", "#6F665E", "#7A4E6B"]
LBL = {"2015-08-11": "Aug 2015", "2019-08-05": "Aug 2019", "2022-09-23": "Sep 2022",
       "2023-08-15": "Aug 2023", "2024-03-22": "Mar 2024", "2024-12-19": "Dec 2024"}
f, ax = plt.subplots(1, 3, figsize=(6.3, 3.0), sharex=True, layout="constrained")
for a, (y, yl) in zip(ax, (("spot", "CNH minus CNY spot (bp)"), ("p", "Break-probability gap (pp)"),
                           ("p_shape", "Same, shape only (pp)"))):
    for c, t0 in zip(C, EPISODES):
        w = window(x[y], pd.Timestamp(t0))
        if len(w):
            a.plot(w.index, w.values, color=c, lw=1.1, label=LBL[t0])
    a.axvline(0, color=AX, lw=.7, ls=(0, (4, 3))); a.axhline(0, color=AX, lw=.7)
    a.set_ylabel(yl); a.set_xlabel("Days from event")
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=6)
f.savefig(ROOT / "report/figs/fig17_event_gaps.png", dpi=300); f.savefig(ROOT / "report/figs/fig17_event_gaps.pdf"); plt.close(f)
