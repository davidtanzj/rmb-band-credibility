"""Step 11 of the 12-step outline: robustness of the Stage 3 results (T22).

Headline results re-estimated, all 1M:
  vol_near_CNY, vol_near_CNH  ATM vol shift within 0.5% of the edge (Step 9)
  rr_slope_CNY, rr_slope_CNH  risk reversal per 1% of distance (Step 9)
  tzfit_gap_near              onshore minus offshore wall-plus-jump fit error near the edge (Steps 9, 10)
  spot_gap_slope              CNH minus CNY spot (bp) per 1% of distance (Step 10)
  pshape_gap_near             shape-only break-probability gap near the edge (Step 10)
Variants: Newey-West lags 21 (baseline), 42, 63; moving-block bootstrap (blocks of 21 and 63
trading days, 999 draws, percentile 95% intervals); year fixed effects; dropping 2023-24;
dropping 2015-16; live onshore spot (CNY_SPOT) instead of the 16:30 close for distance and gap.
Controls throughout: CVIX, CNH 3M implied yield, 21-day broad-dollar change.

Reads   data/processed/step09_dataset.csv, step10_gaps.csv, panel_daily_union_clean.csv
Writes  outputs/tables/step11_robustness.csv, outputs/step11_robustness_report.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hac import ols_hac

ROOT = Path(__file__).resolve().parents[1]
PR = ROOT / "data/processed"
CTRL = ["cvix", "cnh_yield", "dxy_21d"]
RNG = np.random.default_rng(20261209)


def data(spot_col: str = "CNY_1630") -> pd.DataFrame:
    X = pd.read_csv(PR / "step09_dataset.csv", parse_dates=["date"])
    X = X[X.tenor == "1M"].set_index("date")
    G = pd.read_csv(PR / "step10_gaps.csv", parse_dates=["date"])
    G = G[G.tenor == "1M"].set_index("date")
    P = pd.read_csv(PR / "panel_daily_union_clean.csv", parse_dates=["date"]).set_index("date")
    X["p_shape"] = G.p_shape.reindex(X.index)
    S = P[spot_col].reindex(X.index)
    X["d"] = 100 * np.log(P.band_U.reindex(X.index) / S)
    X["near"] = (X.d < 0.5).astype(float)
    X["spot_gap"] = 1e4 * np.log(P.CNH_SPOT.reindex(X.index) / S)
    X["tzfit_gap"] = X.tzfit_CNY - X.tzfit_CNH
    return X


# (name, y, regressors, coefficient reported)
SPECS = [("vol_near_CNY", "atm_CNY", ["d", "near"], "near"), ("vol_near_CNH", "atm_CNH", ["d", "near"], "near"),
         ("rr_slope_CNY", "rr_CNY", ["d"], "d"), ("rr_slope_CNH", "rr_CNH", ["d"], "d"),
         ("tzfit_gap_near", "tzfit_gap", ["d", "near", "spot_gap"], "near"),
         ("spot_gap_slope", "spot_gap", ["d"], "d"), ("pshape_gap_near", "p_shape", ["d", "near"], "near")]


def est(X, y, cols, lag=21, fe=False):
    Z = X[cols + CTRL].copy()
    if fe:
        Z = Z.join(pd.get_dummies(X.index.year, prefix="y", drop_first=True, dtype=float).set_index(X.index))
    return ols_hac(X[y], Z, lag)


def block_boot(X, y, cols, v, block, reps=999):
    d = pd.concat([X[y], X[cols + CTRL]], axis=1).dropna()
    n = len(d)
    Y, Z = d[y].to_numpy(), np.column_stack([np.ones(n), d[cols + CTRL].to_numpy()])
    j = 1 + cols.index(v)
    starts = np.arange(n - block + 1)
    out = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate([np.arange(s, s + block) for s in RNG.choice(starts, n // block + 1)])[:n]
        b, *_ = np.linalg.lstsq(Z[idx], Y[idx], rcond=None)
        out[r] = b[j]
    return np.percentile(out, [2.5, 97.5])


def main():
    X, XS = data(), data("CNY_SPOT")
    rows = []
    for name, y, cols, v in SPECS:
        def add(variant, o, lo=np.nan, hi=np.nan, n=None):
            rows.append(dict(result=name, variant=variant, coef=o.coef[v], se=o.se[v], t=o.t[v], ci_lo=lo, ci_hi=hi,
                             n=o.attrs["n"] if n is None else n))
        base = est(X, y, cols)
        add("baseline (NW 21)", base, base.coef[v] - 1.96 * base.se[v], base.coef[v] + 1.96 * base.se[v])
        for lag in (42, 63):
            o = est(X, y, cols, lag); add(f"NW {lag}", o, o.coef[v] - 1.96 * o.se[v], o.coef[v] + 1.96 * o.se[v])
        for blk in (21, 63):
            lo, hi = block_boot(X, y, cols, v, blk)
            add(f"block bootstrap {blk}d", base, lo, hi)
        o = est(X, y, cols, fe=True); add("year fixed effects", o, o.coef[v] - 1.96 * o.se[v], o.coef[v] + 1.96 * o.se[v])
        for lab, m in (("drop 2023-24", ~X.index.year.isin([2023, 2024])), ("drop 2015-16", ~X.index.year.isin([2015, 2016]))):
            try:
                o = est(X[m], y, cols); add(lab, o, o.coef[v] - 1.96 * o.se[v], o.coef[v] + 1.96 * o.se[v])
            except np.linalg.LinAlgError:
                pass
        o = est(XS, y, cols); add("live onshore spot", o, o.coef[v] - 1.96 * o.se[v], o.coef[v] + 1.96 * o.se[v])
    R = pd.DataFrame(rows)
    R["significant_5pct"] = (R.ci_lo > 0) | (R.ci_hi < 0)
    R.round(4).to_csv(ROOT / "outputs/tables/step11_robustness.csv", index=False)
    near = X[X.near == 1].groupby(X[X.near == 1].index.year).size()
    near.to_csv(ROOT / "outputs/tables/step11_near_edge_days_by_year.csv", header=["days"])
    with open(ROOT / "outputs/step11_robustness_report.md", "w", encoding="utf-8") as f:
        f.write("# Step 11: robustness (auto-generated by src/step11_robustness.py)\n\n1M. 95% intervals: normal (Newey-West) or "
                "percentile (block bootstrap). Near-edge days (d < 0.5%) by year: " + ", ".join(f"{k}: {v}" for k, v in near.items()) + ".\n\n")
        z = R.round(4)
        f.write("| " + " | ".join(z.columns) + " |\n|" + "---|" * len(z.columns) + "\n")
        f.writelines("| " + " | ".join(str(v) for v in r) + " |\n" for r in z.values)
    print(near.to_dict()); print(R.round(3).to_string())


if __name__ == "__main__":
    main()
