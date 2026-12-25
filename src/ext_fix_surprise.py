"""Extension B: the fix surprise as a daily signal of how hard the PBoC leans.

Surprise_t = CNY_FIX - FIX_SURVEY (pips; negative = fix set stronger for the yuan than the
analysts' model predicted, i.e. the PBoC leaning against weakness). Survey from 2018-06-01.
  innovation_t = surprise_t minus its trailing 20-day median (the news in today's fix)
  lean_t       = mean surprise over the last 20 days (how hard the PBoC has been leaning)
Outcomes (1M): onshore and offshore moving-fix break probability (Step 7, %), onshore and
offshore break weight pi (Step 8, %), CNH-CNY spot gap (bp), and 25D risk reversals.
  A. levels:  y_t = a + b*lean_t + c*d_t (+ year effects), Newey-West lag 21
  B. daily:   dy_t = a + b*innovation_t + g*innovation_t*near_t + h*near_t, Newey-West lag 5
     (fix at 09:15 Beijing, both closes later the same day, so the same-day change is the response)
Units: lean and innovation in 100 pips (0.01 CNY).

Writes outputs/tables/ext_fix_surprise_regressions.csv, outputs/tables/ext_fix_surprise_by_year.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from hac import ols_hac

ROOT = Path(__file__).resolve().parents[1]
PR, TAB = ROOT / "data/processed", ROOT / "outputs/tables"


def build():
    P = pd.read_csv(PR / "panel_daily_union_clean.csv", parse_dates=["date"]).set_index("date")
    s = (1e4 * (P.CNY_FIX - P.FIX_SURVEY)).dropna()
    f = pd.DataFrame({"surprise": s})
    f["innov"] = (s - s.rolling(20, min_periods=10).median().shift(1)) / 100
    f["lean"] = s.rolling(20, min_periods=10).mean() / 100
    B = pd.read_csv(PR / "step07_break_probs.csv", parse_dates=["date"])
    B = B[B.is_default.astype(str).eq("True") & (B.tenor == "1M")]
    M = pd.read_csv(PR / "step08_realignment.csv", parse_dates=["date"])
    M = M[M.tenor == "1M"]
    G = pd.read_csv(PR / "step09_dataset.csv", parse_dates=["date"])
    G = G[G.tenor == "1M"].set_index("date")
    for m in ("CNY", "CNH"):
        f[f"pmove_{m}"] = 100 * B[B.market == m].set_index("date").p_move
        f[f"pi_{m}"] = 100 * M[M.market == m].set_index("date").tz_pi
        f[f"rr_{m}"] = G[f"rr_{m}"]
    f["spot_gap"], f["d"], f["near"] = G.spot_gap, G.d, G.near
    return f


def main():
    f = build()
    ys = ["pmove_CNY", "pmove_CNH", "pi_CNY", "pi_CNH", "spot_gap", "rr_CNY", "rr_CNH"]
    rows = []
    for y in ys:
        # A. levels
        for fe in (False, True):
            z = f[[y, "lean", "d"]].dropna()
            X = z[["lean", "d"]]
            if fe:
                X = X.join(pd.get_dummies(z.index.year, prefix="y", drop_first=True, dtype=float).set_index(z.index))
            r = ols_hac(z[y], X, 21)
            rows.append(dict(outcome=y, test="A levels" + (" + year effects" if fe else ""), term="lean (per 100 pips)",
                             coef=r.coef["lean"], t=r.t["lean"], n=r.attrs["n"], r2=r.attrs["r2"]))
        # B. daily changes
        z = f[[y, "innov", "near"]].assign(dy=f[y].diff()).dropna()
        X = pd.DataFrame({"innov": z.innov, "innov_near": z.innov * z.near, "near": z.near})
        r = ols_hac(z.dy, X, 5)
        for c, nm in (("innov", "innovation (per 100 pips)"), ("innov_near", "innovation x near edge")):
            rows.append(dict(outcome=y, test="B daily change", term=nm, coef=r.coef[c], t=r.t[c], n=r.attrs["n"], r2=r.attrs["r2"]))
    R = pd.DataFrame(rows)
    R.to_csv(TAB / "ext_fix_surprise_regressions.csv", index=False, float_format="%.4g")
    yr = f.groupby(f.index.year).agg(surprise_mean=("surprise", "mean"), surprise_sd=("surprise", "std"),
                                     pi_CNY=("pi_CNY", "median"), pmove_CNY=("pmove_CNY", "mean"),
                                     spot_gap=("spot_gap", "mean"), near_days=("near", "sum"), days=("surprise", "count"))
    yr.to_csv(TAB / "ext_fix_surprise_by_year.csv", float_format="%.3g")
    f.to_csv(PR / "ext_fix_surprise.csv", float_format="%.6g")
    print(R.round(3).to_string()); print(yr.round(2).to_string())


if __name__ == "__main__":
    main()
