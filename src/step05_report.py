"""Step 5 analysis: status flags, tables, figures, and report from step05_smiles.csv.

status: ok        passes every test as first fitted
        repaired  refitted with the butterfly or calendar constraint, fit error within 0.10 vol
        flagged   largest pillar error, or market-strangle error, above 0.10 vol, or arbitrage left
three_point is a separate marker for days fitted on 25P/ATM/25C only.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smile_models import implied_sd, vv_call

ROOT = Path(__file__).resolve().parents[1]
SM = ROOT / "data/processed/step05_smiles.csv"
TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
OKV = 0.10
d = pd.read_csv(SM, parse_dates=["date"], low_memory=False)
for c in ("is_default", "bf_raw_ok", "cal_repaired", "vv_neg_price"):
    d[c] = d[c].astype(str).eq("True")
d["three_point"] = d["n_pts"] == 3
ms = d[["ms_err_25", "ms_err_10"]].abs()
ms.loc[d["three_point"], "ms_err_10"] = 0
d["bad"] = ((d["max_err"] > OKV) | (ms.max(axis=1) > OKV) | (d["g_min_final"] < -1e-9)
            | (d[["cal_q_final", "cal_5sd_final"]].max(axis=1) > 1e-3))
d["status"] = np.where(d["bad"], "flagged", np.where(~d["bf_raw_ok"] | d["cal_repaired"], "repaired", "ok"))
d.drop(columns="bad").to_csv(SM, index=False, float_format="%.8g")

pct = lambda f: (lambda s: round(100 * f(s).mean(), 2))
def arb(x):
    return x.groupby(["market", "tenor"]).agg(
        smiles=("F", "size"),
        svi_butterfly_fail_before_pct=("bf_raw_ok", pct(lambda s: ~s)),
        svi_fail_before_inside_quotes_pct=("g_raw_q", pct(lambda s: s < 0)),
        svi_butterfly_fail_after_pct=("g_min_final", pct(lambda s: s < 0)),
        vv_density_neg_pct=("vv_dmin", pct(lambda s: s < -1e-3)),
        vv_density_neg_inside_quotes_pct=("vv_dmin_q", pct(lambda s: s < -1e-3)),
        calendar_fail_quoted_pct=("cal_q", pct(lambda s: s > 1e-3)),
        calendar_fail_5sd_pct=("cal_5sd", pct(lambda s: s > 1e-3)),
        calendar_fail_after_pct=("cal_5sd_final", pct(lambda s: s > 1e-3)))
h = d[(d.date >= "2015-08-11") & d.is_default]
full = d[d.is_default]
st = lambda x: x.groupby(["market", "tenor"])["status"].value_counts().unstack(fill_value=0)
flag = h[h.status == "flagged"]
E = ["vv_err_10P", "vv_err_10C", "svi3_err_10P", "svi3_err_10C"]
oos = h.groupby(["market", "tenor"])[E].agg(lambda s: s.abs().median()).round(3)
oos95 = h.groupby(["market", "tenor"])[E].agg(lambda s: s.abs().quantile(.95)).round(3)
c = h[h.market == "CNH"]
D = [f"d_step4_{p}" for p in ("10P", "25P", "25C", "10C")]
corr = pd.concat({"median": c.groupby("tenor")[D].median(), "p95_abs": c.groupby("tenor")[D].agg(lambda s: s.abs().quantile(.95))}, axis=1).round(3)
corr.columns = ["_".join(x) for x in corr.columns]
# the two butterfly readings, after the corrected conversion
k = ["date", "market", "tenor"]
w = d[(d.date >= "2015-08-11") & (d.n_pts == 5)]
w = w[w.reading == "market"].merge(w[w.reading == "smile"], on=k, suffixes=("_m", "_s"))
rd = []
for p in ("25C", "10C"):
    w["dv"], w["dk"] = w[f"vol_{p}_m"] - w[f"vol_{p}_s"], (w[f"K_{p}_m"] - w[f"K_{p}_s"]) * 1e4
    rd.append(w.groupby(["market", "tenor"]).agg(**{f"{p}_vol_med": ("dv", "median"), f"{p}_vol_p95abs": ("dv", lambda s: s.abs().quantile(.95)),
              f"{p}_pips_med": ("dk", "median"), f"{p}_pips_maxabs": ("dk", lambda s: s.abs().max())}))
rd = pd.concat(rd, axis=1).round(3)
e = h[(h.market == "CNY") & h.tenor.isin(["1M", "3M"])].copy()
zone = e.groupby(["tenor", "edge_zone"]).size().unstack()
zone_y = e.groupby(["tenor", e.date.dt.year])["edge_zone"].value_counts(normalize=True).unstack(fill_value=0).round(3)
for m in ("vv", "svi3", "flat"):
    e[f"dv_{m}"] = e[f"edge_vol_{m}"] - e["edge_vol_svi"]
wing = e.groupby(["tenor", "edge_zone"]).agg(
    n=("F", "size"), x_U=("x_U", "median"), svi_vol=("edge_vol_svi", "median"),
    vv_minus_svi_med=("dv_vv", "median"), vv_minus_svi_p5=("dv_vv", lambda s: s.quantile(.05)), vv_minus_svi_p95=("dv_vv", lambda s: s.quantile(.95)),
    flat_minus_svi_med=("dv_flat", "median"), call_pips_svi=("edge_call_pips_svi", "median"),
    call_pips_vv=("edge_call_pips_vv", "median"), call_pips_flat=("edge_call_pips_flat", "median")).round(3)
b = e[e.edge_zone == "beyond 10C"].copy()
b["sd_bin"] = pd.cut(b["x_U"], [0, 2, 3, 4, 10], labels=["under 2 sd", "2-3 sd", "3-4 sd", "over 4 sd"])
far = b.groupby(["tenor", "sd_bin"], observed=True).agg(n=("F", "size"), **{f"call_pips_{m}": (f"edge_call_pips_{m}", "median") for m in ("svi", "svi3", "vv", "flat")},
    vv_neg_density_pct=("vv_dmin", pct(lambda s: s < -1e-3))).round(3)
near = e[e.d_weak_1630 < .0025].groupby("tenor").agg(n=("F", "size"), vv_absdiff_med=("dv_vv", lambda s: s.abs().median()), vv_absdiff_p95=("dv_vv", lambda s: s.abs().quantile(.95))).round(3)
T = {"arbitrage_headline": arb(h), "arbitrage_full": arb(full), "status_headline": st(h), "status_full": st(full),
     "flagged_headline": flag[["date", "market", "tenor", "ATM", "max_err", "ms_err_25", "ms_err_10", "three_point"]].reset_index(drop=True).round(3),
     "oos_10d_median_abs": oos, "oos_10d_p95_abs": oos95, "cnh_10d_correction": corr, "reading_gap_corrected": rd,
     "edge_zone": zone, "edge_zone_by_year": zone_y, "edge_wing": wing, "edge_far_wing": far, "near_edge": near,
     "three_point_days": h[h.three_point][["date", "tenor", "max_err", "ms_err_25", "ms_err_10", "direct5_score"]].reset_index(drop=True).round(3)}
with open(ROOT / "outputs/step05_smiles_report.md", "w", encoding="utf-8") as f:
    f.write("# Step 5: smiles (auto-generated by src/step05_report.py)\n\nHeadline sample from 2015-08-11, default conventions, unless a table says otherwise.\n\n")
    for n, t in T.items():
        t.to_csv(TAB / f"step05_{n}.csv")
        x = t.reset_index() if not isinstance(t.index, pd.RangeIndex) else t
        f.write(f"## {n}\n\n| " + " | ".join(map(str, x.columns)) + " |\n|" + "---|" * x.shape[1] + "\n")
        f.writelines("| " + " | ".join("" if pd.isna(v) else str(v).replace(" 00:00:00", "") for v in r) + " |\n" for r in x.values)
        f.write("\n")
        if n not in ("flagged_headline", "three_point_days"):
            print("==", n); print(t.to_string())

# figure: a calm day with the edge far out, and a stressed offshore day before/after the correction
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
P4 = pd.read_csv(ROOT / "data/processed/step04_pillars.csv", low_memory=False)
def panel(ax, r, title, xs):
    F, v, TT = r.F, r.v, r["T"]
    k_ = xs * v
    ww = r.svi_a + r.svi_b * (r.svi_rho * (k_ - r.svi_m) + np.sqrt((k_ - r.svi_m) ** 2 + r.svi_s ** 2))
    K = F * np.exp(k_)
    ax.plot(K, 100 * np.sqrt(ww / TT), color="#1f2a44", label="SVI (five points)")
    K3 = np.array([r.K_25P, r.K_ATM, r.K_25C]); s3 = np.array([r.vol_25P, r.vol_ATM, r.vol_25C]) / 100 * np.sqrt(TT)
    ax.plot(K, [implied_sd(float(vv_call(q, F, K3, s3)), q, F) / np.sqrt(TT) * 100 for q in K], color="#d1495b", ls="--", label="Vanna-volga (25D and ATM)")
    pp = ["10P", "25P", "ATM", "25C", "10C"]
    ax.plot([r[f"K_{p}"] for p in pp], [r[f"vol_{p}"] for p in pp], "o", color="#1f2a44", ms=5, label="Pillars")
    ax.set_title(title, loc="left"); ax.set_xlabel("Strike"); ax.set_ylabel("Implied vol (%)")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
r = e[(e.tenor == "1M")].sort_values("date").iloc[-1]
panel(ax[0], r, f"CNY 1M, {r.date.date()}: the band edge is far past the quotes", np.linspace(-3, r.x_U + .4, 160))
U = r.F * np.exp(r.x_U * r.v)
ax[0].axvline(U, color="grey", lw=1, ls=":"); ax[0].text(U, ax[0].get_ylim()[0], " weak edge", ha="right", va="bottom", rotation=90, color="grey")
q = c[(c.tenor == "3M") & (c.n_pts == 5) & (c.status != "flagged")]
r = q.loc[q.d_step4_10C.idxmin()]
panel(ax[1], r, f"CNH 3M, {r.date.date()}: Step 4's 10D points were too high", np.linspace(-2.2, 3, 120))
o = P4[(P4.date == str(r.date.date())) & (P4.market == "CNH") & (P4.tenor == "3M") & (P4.reading == "market")].iloc[0]
ax[1].plot([o.K_10P, o.K_10C], [o.vol_10P, o.vol_10C], "x", color="#e08e2b", ms=8, mew=2, label="Step 4's 10D points")
for a in ax: a.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "step05_smiles.png", dpi=160)
