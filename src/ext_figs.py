"""Extension figures (LaTeX, Computer Modern): fig19 fix surprises, fig20 HKD peg check."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PR, TAB, FIG = ROOT / "data/processed", ROOT / "outputs/tables", ROOT / "report/figs"
INK, MUT, GRID, AX = "#2B2623", "#6F665E", "#EAE6DE", "#BDB5A8"
CNY, CNH, EDGE = "#A8443A", "#4A6A8A", "#94702B"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AX, "axes.labelcolor": "#4F4742",
    "axes.labelsize": 9, "axes.linewidth": .7, "grid.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "pdf.fonttype": 42,
    "legend.frameon": False, "legend.fontsize": 8})


def save(f, name):
    f.savefig(FIG / f"{name}.png", dpi=300); f.savefig(FIG / f"{name}.pdf"); plt.close(f)


def fig19():
    f_ = pd.read_csv(PR / "ext_fix_surprise.csv", parse_dates=["date"]).set_index("date")
    R = pd.read_csv(TAB / "ext_fix_surprise_regressions.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    a.axhline(0, color=MUT, lw=.7)
    a.fill_between(f_.index, 0, f_.lean, where=f_.lean < 0, color=CNY, alpha=.35, lw=0, label="fix stronger than survey")
    a.fill_between(f_.index, 0, f_.lean, where=f_.lean > 0, color=CNH, alpha=.35, lw=0, label="fix weaker than survey")
    a.plot(f_.index, f_.lean, color=INK, lw=.6)
    a.set_ylabel("fix minus survey, 20-day mean (100 pips)")
    a.legend(loc="lower left")
    a = ax[1]
    b = R[(R.test == "B daily change") & (R.term.str.startswith("innovation (")) & R.outcome.isin(["pi_CNY", "pi_CNH", "pmove_CNY", "pmove_CNH"])]
    lab = {"pmove_CNY": "moving-fix\nbreak prob.", "pi_CNY": "break\nweight $\pi$"}
    for i, base in enumerate(["pmove", "pi"]):
        for j, (m, c) in enumerate((("CNY", CNY), ("CNH", CNH))):
            r = b[b.outcome == f"{base}_{m}"].iloc[0]
            se = r.coef / r.t
            x = i + (j - .5) * .32
            a.bar(x, r.coef, .3, color=c, label=("onshore" if m == "CNY" else "offshore") if i == 0 else None)
            a.plot([x, x], [r.coef - 1.96 * se, r.coef + 1.96 * se], color=INK, lw=.8)
    a.axhline(0, color=MUT, lw=.7)
    a.set_xticks([0, 1], ["moving-fix\nbreak prob.", "break\nweight $\pi$"])
    a.set_ylabel("same-day change per 100 pips (pp)")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper left")
    save(fig, "fig19_fix_surprise")


def fig20():
    h = pd.read_csv(PR / "ext_hkd_peg.csv", parse_dates=["date"]).set_index("date")
    fig, ax = plt.subplots(2, 1, figsize=(6.3, 3.9), layout="constrained", sharex=True, gridspec_kw={"height_ratios": [1, 1.5]})
    a = ax[0]
    a.plot(h.index, h.S, color=INK, lw=.7)
    a.axhline(7.85, color=EDGE, lw=1); a.axhline(7.75, color=EDGE, lw=1, ls="--")
    a.text(h.index[5], 7.853, "weak-side limit 7.85", color=EDGE, fontsize=8, va="bottom")
    a.text(h.index[-1], 7.7485, "strong-side limit 7.75", color=EDGE, fontsize=8, va="top", ha="right")
    a.set_ylim(7.737, 7.858)
    a.set_ylabel("USD/HKD")
    a = ax[1]
    m = lambda s: 100 * s.rolling(21, min_periods=10).mean()
    a.plot(h.index, m(h.flat_touch), color=MUT, lw=.9, label="flat vol, touches 7.85 within 3M")
    a.plot(h.index, m(h.flat_end), color=CNH, lw=.9, label="flat vol, ends above 7.85")
    a.plot(h.index, m(h.svi_end), color=CNY, lw=.9, label="SVI smile, ends above 7.85")
    a.plot(h.index, m(h.tz_pi), color=EDGE, lw=1.1, label="credible-band mixture, break weight $\pi$")
    a.set_ylabel("3M probability, 21-day mean (%)")
    a.set_ylim(0, 128); a.set_yticks([0, 20, 40, 60, 80, 100])
    a.legend(loc="upper left", ncol=2)
    save(fig, "fig20_hkd_peg")


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ["19", "20"]:
        {"19": fig19, "20": fig20}[n]()
