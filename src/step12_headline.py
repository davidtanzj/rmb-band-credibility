"""Step 12: collect the headline numbers from every step into one table, read from the step
outputs so that the summary and the report quote the same figures.

Writes outputs/tables/step12_headline_numbers.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PR, TAB = ROOT / "data/processed", ROOT / "outputs/tables"
rows = []
add = lambda step, what, value, unit, source: rows.append(dict(step=step, result=what, value=value, unit=unit, source=source))

# Step 5-6: smiles and densities
S = pd.read_csv(PR / "step05_smiles.csv", parse_dates=["date"], low_memory=False)
H = S[(S.date >= "2015-08-11") & S.is_default.astype(str).eq("True")]
add(5, "smiles fitted (headline sample, default reading)", len(H), "count", "step05_smiles.csv")
add(5, "smiles flagged", int((H.status == "flagged").sum()), "count", "step05_smiles.csv")
D6 = pd.read_csv(PR / "step06_densities.csv", parse_dates=["date"], low_memory=False)
add(6, "densities failing mass/forward check (all smiles)", int((~D6.density_ok.astype(str).eq("True")).sum()), "count", "step06_densities.csv")
d6 = D6[(D6.date >= "2015-08-11") & D6.is_default.astype(str).eq("True")]
for m in ("CNY", "CNH"):
    g = d6[(d6.market == m) & (d6.tenor == "1M")]
    add(6, f"1M sd of S_T/F, median, {m}", g.svi_sd_pct.median(), "%", "step06_densities.csv")
    for y in (2024, 2025):
        add(6, f"1M quantile skew, median {y}, {m}", g[g.date.dt.year == y].svi_bowley.median(), "", "step06_densities.csv")
# Step 7
B = pd.read_csv(PR / "step07_break_probs.csv", parse_dates=["date"])
b = B[(B.date >= "2015-08-11") & B.is_default.astype(str).eq("True") & (B.tenor == "1M")]
b = b.assign(dbp=1e4 * np.log(b.band_U / b.CNY_1630))
for m in ("CNY", "CNH"):
    g = b[b.market == m]
    add(7, f"1M frozen-fix break probability, median, {m}", 100 * g.p_svi.median(), "%", "step07_break_probs.csv")
    add(7, f"1M moving-fix break probability, mean, {m}", 100 * g.p_move.mean(), "%", "step07_break_probs.csv")
    add(7, f"1M frozen-fix break probability, median within 25 bp, {m}", 100 * g[g.dbp < 25].p_svi.median(), "%", "step07_break_probs.csv")
    z = g.dropna(subset=["broke_frozen"])
    add(7, f"1M frozen fix: priced mean, {m}", 100 * z.p_svi.mean(), "%", "step07_break_probs.csv")
    add(7, f"1M frozen fix: realised share, {m}", 100 * z.broke_frozen.mean(), "%", "step07_break_probs.csv")
add(7, "days within 25 bp of the edge", int((b[b.market == "CNY"].dbp < 25).sum()), "count", "step07_break_probs.csv")
# Step 8
D8 = pd.read_csv(PR / "step08_realignment.csv", parse_dates=["date"])
d8 = D8[D8.tenor == "1M"].assign(dbp=lambda x: 1e4 * np.log(x.band_U / x.CNY_1630))
for m in ("CNY", "CNH"):
    g = d8[d8.market == m]
    add(8, f"1M break weight pi, median, {m}", 100 * g.tz_pi.median(), "%", "step08_realignment.csv")
    add(8, f"1M break weight pi, median within 25 bp, {m}", 100 * g[g.dbp < 25].tz_pi.median(), "%", "step08_realignment.csv")
    add(8, f"1M Campa-Chang rejects frozen band, {m}", 100 * (g.cc_viol_pips > 0).mean(), "% of days", "step08_realignment.csv")
# Steps 9-11
R = pd.read_csv(TAB / "step11_robustness.csv")
for k in ("tzfit_gap_near", "spot_gap_slope", "rr_slope_CNY", "vol_near_CNY", "vol_near_CNH"):
    r = R[(R.result == k)]
    base = r[r.variant == "baseline (NW 21)"].iloc[0]
    add(11, f"{k}: baseline coefficient", base.coef, "", "step11_robustness.csv")
    add(11, f"{k}: baseline t (Newey-West 21)", base.t, "", "step11_robustness.csv")
    add(11, f"{k}: variants significant at 5%", f"{int(r.significant_5pct.sum())} of {len(r)}", "", "step11_robustness.csv")
near = pd.read_csv(TAB / "step11_near_edge_days_by_year.csv")
add(11, "near-edge days (within 0.5%)", int(near.days.sum()), "count", "step11_near_edge_days_by_year.csv")
add(11, "near-edge days in 2023-24", int(near[near.date.isin([2023, 2024])].days.sum()), "count", "step11_near_edge_days_by_year.csv")
out = pd.DataFrame(rows)
out["value"] = out["value"].apply(lambda v: round(v, 3) if isinstance(v, (float, np.floating)) else v)
out.to_csv(TAB / "step12_headline_numbers.csv", index=False)
print(out.to_string())
