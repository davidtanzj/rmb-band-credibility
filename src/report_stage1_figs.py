"""Report-style Stage 1 figures (preview). PNG and vector PDF into report/figs.
Colour meaning throughout: cinnabar red = onshore CNY, porcelain blue = offshore CNH, antique gold = weak band
edge (muted Chinese palette). Computer Modern
(the cmr10/cmb10 files Matplotlib ships), 6.3 in wide for LaTeX text width, white page, no titles:
the captions are in report/stage1_figures.tex."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from smile_models import implied_sd, vv_call

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report/figs"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, MUT, GRID, AX = "#2B2623", "#4F4742", "#6F665E", "#EAE6DE", "#BDB5A8"
PAPER = "#FFFFFF"
CNY, CNH, EDGE = "#A8443A", "#4A6A8A", "#94702B"
NM = {"CNY": "Onshore (CNY)", "CNH": "Offshore (CNH)"}
COL = {"CNY": CNY, "CNH": CNH}
plt.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "pdf.fonttype": 42, "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AX, "axes.labelcolor": INK2,
    "axes.labelsize": 10, "axes.labelpad": 4, "axes.linewidth": .7, "grid.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK2})


def fig(rows=1, cols=1, h=3.3, **kw):
    return plt.subplots(rows, cols, figsize=(6.3, h), layout="constrained", **kw)


def save(f, n):
    f.savefig(OUT / f"{n}.png", dpi=300)
    f.savefig(OUT / f"{n}.pdf")
    plt.close(f)


def svi_vol(r, K):
    k = np.log(K / r.F)
    return 100 * np.sqrt((r.svi_a + r.svi_b * (r.svi_rho * (k - r.svi_m) + np.sqrt((k - r.svi_m) ** 2 + r.svi_s ** 2))) / r["T"])


P = pd.read_csv(ROOT / "data/processed/panel_daily_union_clean.csv", parse_dates=["date"]).set_index("date")["2015-08-11":]
S = pd.read_csv(ROOT / "data/processed/step05_smiles.csv", parse_dates=["date"], low_memory=False)
S = S[S.is_default.astype(str).eq("True") & (S.date >= "2015-08-11")]
FY = pd.read_csv(ROOT / "data/processed/forwards_yields.csv", parse_dates=["date"])
PL = ["10P", "25P", "ATM", "25C", "10C"]
LAB = ["10D put", "25D put", "ATM", "25D call", "10D call"]
get = lambda dt, m, t: S[(S.date == dt) & (S.market == m) & (S.tenor == t)].iloc[0]

# 1. spot in the band
x = P.dev_1630_fix_pct.dropna()
n = int((P.loc[x.index, "band_U"].div(P.loc[x.index, "CNY_1630"]).apply(np.log) < .0025).sum())
f, ax = fig(h=3.2)
ax.plot(x.index, x, color=CNY, lw=.7)
ax.axhline(0, color=INK, lw=.7)
for y, l in ((2, "Weak edge (+2%)"), (-2, "Strong edge (-2%)")):
    ax.axhline(y, color=EDGE if y > 0 else MUT, lw=1.1, ls=(0, (5, 3)))
    ax.text(x.index[0], y + .08, l, color=EDGE if y > 0 else MUT, size=9, fontfamily="cmb10", va="bottom")
mx = x.idxmax()
ax.set_ylim(-2.4, 2.5); ax.set_ylabel("Close versus fix (%)")
print("VERIFY 1:", n, mx.date(), x[mx], x.groupby(x.index.year).apply(lambda s: (s > 1.75).sum()).to_dict())
save(f, "fig1_spot_in_band")

# 2. implied yields
Y = FY[(FY.tenor == "3M") & (FY.date >= "2015-08-11")].pivot(index="date", columns="market", values="r_impl_simple")
pk = Y.CNH.idxmax()
f, ax = fig(h=3.2)
for m in ("CNH", "CNY"):
    y = Y[m].dropna()
    ax.plot(y.index, y, color=COL[m], lw=.9, label=NM[m], zorder=3 if m == "CNY" else 2)
ax.legend(loc="upper right")
ax.axhline(0, color=INK, lw=.7); ax.set_ylabel("Implied yield (%)")
print("VERIFY 2:", pk.date(), Y.CNH[pk])
save(f, "fig2_implied_yields")

# 3. ATM vol and risk reversal
f, ax = fig(2, 1, h=3.9, sharex=True)
for m in ("CNH", "CNY"):
    for a, c in zip(ax, ("ATM", "RR25")):
        y = P[f"{m}_1M_{c}"].dropna(); a.plot(y.index, y, color=COL[m], lw=.8, label=NM[m], zorder=3 if m == "CNY" else 2)
ax[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2); ax[0].set_ylabel("ATM vol (%)"); ax[1].set_ylabel("25D RR (vol pts)"); ax[1].axhline(0, color=INK, lw=.7)
save(f, "fig3_vol_and_skew")

# 4. the smile with the edge, on the tightest day
dt = pd.Timestamp("2025-01-15"); U = P.band_U[dt]; sp = P.CNY_1630[dt]
f, ax = fig(h=3.3)
for m in ("CNY", "CNH"):
    r = get(dt, m, "1M"); K = np.linspace(r.K_10P - .04, r.K_10C + .05, 250)
    ax.plot(K, svi_vol(r, K), color=COL[m], lw=1.6, label=NM[m])
    ax.plot([r[f"K_{p}"] for p in PL], [r[f"vol_{p}"] for p in PL], "o", color=COL[m], ms=4.5, mec=PAPER)
lo, hi = ax.get_ylim()
ax.axvspan(U, ax.get_xlim()[1], color=EDGE, alpha=.10, lw=0); ax.set_xlim(right=7.57)
ax.axvline(U, color=EDGE, lw=1.1, ls=(0, (5, 3)))
ax.text(U + .006, hi - .03, f"Weak edge, {U:.4f}", color=EDGE, size=9, fontfamily="cmb10", va="top")
ax.legend(loc="upper center", bbox_to_anchor=(.4, 1)); ax.set_xlabel("Strike (yuan per dollar)"); ax.set_ylabel("Implied volatility (%)")
print("VERIFY 4:", U, sp)
save(f, "fig4_smile_and_edge")

# 5. surfaces
ts = ["1M", "2M", "3M", "6M", "9M", "1Y"]; dt = pd.Timestamp("2022-09-28")
A = {m: np.array([[get(dt, m, t)[f"vol_{p}"] for p in PL] for t in ts]) for m in ("CNY", "CNH")}
A["gap"] = A["CNH"] - A["CNY"]
f, ax = fig(1, 3, h=3.1)
cm = {k: LinearSegmentedColormap.from_list(k, [PAPER, c]) for k, c in (("CNY", CNY), ("CNH", CNH), ("gap", "#C9A55C"))}
vm = (min(A["CNY"].min(), A["CNH"].min()) - 1, max(A["CNY"].max(), A["CNH"].max()))
for a, (k, t) in zip(ax, (("CNY", "Onshore (CNY)"), ("CNH", "Offshore (CNH)"), ("gap", "Gap (CNH - CNY)"))):
    v = (min(0, A[k].min()), A[k].max()) if k == "gap" else vm
    a.imshow(A[k], cmap=cm[k], vmin=v[0], vmax=v[1], aspect="auto"); a.grid(False)
    for i in range(6):
        for j in range(5):
            z = (A[k][i, j] - v[0]) / (v[1] - v[0])
            a.text(j, i, f"{A[k][i, j]:.1f}" if k != "gap" else f"{A[k][i, j]:+.1f}", ha="center", va="center", size=8.5, color="white" if z > .6 and k != "gap" else INK)
    a.set_xticks(range(5), ["10D\nput", "25D\nput", "ATM", "25D\ncall", "10D\ncall"], size=8); a.set_yticks(range(6), ts)
    a.set_title(t, size=9, fontfamily="cmb10", color=INK, loc="left"); a.tick_params(length=0)
    for s_ in a.spines.values(): s_.set_visible(False)
ax[0].set_ylabel("Tenor")
print("VERIFY 5: gap min/max", A["gap"].min(), A["gap"].max())
save(f, "fig5_surfaces")

# 6. SVI against vanna-volga in the wing
r = get("2026-11-25", "CNY", "1M"); U = r.F * np.exp(r.x_U * r.v); K = np.linspace(r.F * np.exp(-2.6 * r.v), U + .015, 220)
K3 = np.array([r.K_25P, r.K_ATM, r.K_25C]); s3 = np.array([r.vol_25P, r.vol_ATM, r.vol_25C]) / 100 * np.sqrt(r["T"])
vv = np.array([implied_sd(float(vv_call(q, r.F, K3, s3)), q, r.F) for q in K]) / np.sqrt(r["T"]) * 100
f, ax = fig(h=3.3)
ax.plot(K, svi_vol(r, K), color=CNY, lw=1.6, label="SVI (main model)"); ax.plot(K, vv, color=MUT, lw=1.3, ls=(0, (5, 3)), label="Vanna-volga (robustness check)")
ax.plot([r[f"K_{p}"] for p in PL], [r[f"vol_{p}"] for p in PL], "o", color=CNY, ms=4.5, mec=PAPER, zorder=4)
ax.axvline(U, color=EDGE, lw=1.1, ls=(0, (5, 3)))
ax.axvspan(r.K_10C, K[-1], color=MUT, alpha=.07, lw=0); ax.text((r.K_10C + U) / 2, ax.get_ylim()[0] + .05, "No quotes here", color=MUT, size=9, ha="center")
for y, l, c in ((r.edge_vol_svi, "SVI", CNY), (r.edge_vol_vv, "Vanna-volga", MUT)):
    ax.plot(U, y, "o", color=c, ms=4.5, mec=PAPER, zorder=5); ax.text(U - .006, y + (.03 if l == "SVI" else -.09), f"{l} {y:.1f}%", ha="right", va="bottom" if l == "SVI" else "top", size=8.5, fontfamily="cmb10", color=INK)
ax.text(U + .003, ax.get_ylim()[0] + .05, "Weak edge", color=EDGE, size=9, fontfamily="cmb10", rotation=90, va="bottom")
ax.set_xlim(K[0], K[-1]); ax.legend(loc="upper left"); ax.set_xlabel("Strike (yuan per dollar)"); ax.set_ylabel("Implied volatility (%)")
print("VERIFY 6:", U, r.edge_vol_svi, r.edge_vol_vv)
save(f, "fig6_svi_vs_vv")
