"""Step 10 of the 12-step outline: the onshore-offshore smile gap and event studies (T21).

Daily gaps, CNY minus CNH, 1M (3M as robustness):
  atm      ATM vol gap (vol points)
  rr       25D risk reversal gap (vol points)
  p        frozen-fix break probability gap (pp, Step 7)
  p_shape  the same, with the CNH density shifted to the CNY forward, so it compares smile shape
           only and not CNH's weaker level (pp)
  tzfit    wall-plus-jump fit error gap (vol points, Step 8)
  spot     CNH minus CNY spot (bp), the level effect itself
Test: gap on distance to the edge, a near-edge dummy (d < 0.5%), and the Step 9 controls, with
Newey-West errors (21 or 63 lags).
Events (T21): the five dated episodes (first day within 50 bp of the edge after at least 40
trading days away, plus 2015-08-11) and large fix surprises. Fix surprise = CNY_FIX minus the
Bloomberg survey (from 2018-06); it is persistent (the counter-cyclical factor), so the event
is a surprise innovation (surprise minus its trailing 20-day median) in the top or bottom 1%,
at least 20 days apart. Windows run from -20 to +20 trading days; the baseline is the mean of
days -20 to -6.

Reads   data/processed/panel_daily_union_clean.csv, step05_smiles.csv, step07_break_probs.csv,
        step08_realignment.csv, step09_dataset.csv
Writes  data/processed/step10_gaps.csv, outputs/tables/step10_*.csv, outputs/step10_gap_events_report.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hac import ols_hac
from step07_break_probs import svi_tail

ROOT = Path(__file__).resolve().parents[1]
PR, TAB = ROOT / "data/processed", ROOT / "outputs/tables"
LAGS = {"1M": 21, "3M": 63}
SV = ["svi_a", "svi_b", "svi_rho", "svi_m", "svi_s"]
EPISODES = {"2015-08-11": "Fix reform and devaluation", "2019-08-05": "USD/CNY above 7.0",
            "2022-09-23": "Spot near the edge, Sep 2022", "2023-08-15": "Near the edge, Aug 2023",
            "2024-03-22": "Near the edge, Mar 2024", "2024-12-19": "Near the edge, Dec 2024"}
GAPS = ["atm", "rr", "p", "p_shape", "tzfit", "spot"]


def gaps() -> pd.DataFrame:
    P = pd.read_csv(PR / "panel_daily_union_clean.csv", parse_dates=["date"]).set_index("date")
    B = pd.read_csv(PR / "step07_break_probs.csv", parse_dates=["date"])
    B = B[B.is_default.astype(str).eq("True") & B.tenor.isin(LAGS)]
    S = pd.read_csv(PR / "step05_smiles.csv", parse_dates=["date"], low_memory=False, usecols=["date", "market", "tenor", "reading"] + SV)
    D8 = pd.read_csv(PR / "step08_realignment.csv", parse_dates=["date"])
    X9 = pd.read_csv(PR / "step09_dataset.csv", parse_dates=["date"])
    out = []
    for tn in LAGS:
        b = B[B.tenor == tn].merge(S, on=["date", "market", "tenor", "reading"])
        c, y = b[b.market == "CNH"].set_index("date"), b[b.market == "CNY"].set_index("date")
        i = c.index.intersection(y.index)
        c, y = c.loc[i], y.loc[i]
        shape = svi_tail({k: c[k].to_numpy() for k in SV}, np.log(y.band_U / y.F).to_numpy())
        g = X9[X9.tenor == tn].set_index("date")
        # from 2015-06 so the August 2015 event has a pre-event baseline (Step 7/8 series start later or are NaN there)
        Q = P[P.index >= "2015-06-01"]
        o = pd.DataFrame(index=Q.index)
        o["tenor"] = tn
        o["d"] = 100 * np.log(Q.band_U / Q.CNY_1630)
        o["near"] = (o.d < 0.5).astype(float)
        o[["cvix", "cnh_yield", "dxy_21d"]] = g[["cvix", "cnh_yield", "dxy_21d"]].reindex(o.index)
        o["atm"], o["rr"] = Q[f"CNY_{tn}_ATM"] - Q[f"CNH_{tn}_ATM"], Q[f"CNY_{tn}_RR25"] - Q[f"CNH_{tn}_RR25"]
        o["p"] = (100 * (y.p_svi - c.p_svi)).reindex(o.index)
        o["p_shape"] = pd.Series(100 * (y.p_svi.to_numpy() - shape), index=i).reindex(o.index)
        o["tzfit"] = (g.tzfit_CNY - g.tzfit_CNH).reindex(o.index)
        o["spot"] = 1e4 * np.log(P.CNH_SPOT / P.CNY_1630).reindex(o.index)
        out.append(o)
    return pd.concat(out).reset_index()


def fix_events(P: pd.DataFrame) -> pd.DataFrame:
    s = (1e4 * (P.CNY_FIX - P.FIX_SURVEY)).dropna()
    inn = (s - s.rolling(20, min_periods=10).median().shift(1)).dropna()
    lo, hi = inn.quantile(.01), inn.quantile(.99)
    ev, last = [], None
    for t, v in inn.items():
        if (v <= lo or v >= hi) and (last is None or (s.index.get_loc(t) - s.index.get_loc(last)) >= 20):
            ev.append((t, v, "strong (fix below survey)" if v < 0 else "weak (fix above survey)"))
            last = t
    return pd.DataFrame(ev, columns=["date", "innovation_pips", "side"])


def window(series: pd.Series, t0: pd.Timestamp, lo=-20, hi=20) -> pd.Series:
    series = series.dropna()
    idx = series.index
    k = idx.searchsorted(t0)
    if k - 20 < 0 or k + hi >= len(idx):
        return pd.Series(dtype=float)
    w = series.iloc[k + lo:k + hi + 1].to_numpy()
    base = series.iloc[k - 20:k - 5].mean()
    return pd.Series(w - base, index=range(lo, hi + 1))


def main():
    G = gaps()
    G.to_csv(PR / "step10_gaps.csv", index=False, float_format="%.6g")
    P = pd.read_csv(PR / "panel_daily_union_clean.csv", parse_dates=["date"]).set_index("date")
    # 1. do the gaps widen near the edge?
    res = []
    for tn, lag in LAGS.items():
        x = G[(G.tenor == tn) & (G.date >= "2015-08-11")].set_index("date")
        for y in GAPS:
            for spec, cols in (("linear", ["d"]), ("near_edge", ["d", "near"])):
                o = ols_hac(x[y], x[cols + ["cvix", "cnh_yield", "dxy_21d"]], lag)
                for v in cols:
                    res.append(dict(tenor=tn, gap=y, spec=spec, var=v, coef=o.coef[v], se=o.se[v], t=o.t[v], n=o.attrs["n"]))
    R = pd.DataFrame(res)
    desc = G.groupby("tenor")[GAPS].describe(percentiles=[.05, .5, .95]).stack(0, future_stack=True)
    # 2. events
    x = G[G.tenor == "1M"].set_index("date")
    ep = []
    for t0, nm in EPISODES.items():
        for y in GAPS:
            w = window(x[y], pd.Timestamp(t0))
            if len(w):
                ep.append(dict(event=nm, date=t0, gap=y, pre_level=x[y].dropna().iloc[x[y].dropna().index.searchsorted(pd.Timestamp(t0)) - 20:x[y].dropna().index.searchsorted(pd.Timestamp(t0)) - 5].mean(),
                               chg_day0=w[0], chg_day5=w[5], chg_day20=w[20]))
    EP = pd.DataFrame(ep)
    FE = fix_events(P)
    fe = []
    for side, grp in FE.groupby("side"):
        for y in GAPS:
            W = pd.DataFrame([w for w in (window(x[y], t) for t in grp.date) if len(w)])
            if len(W):
                m, s = W.mean(), W.std() / np.sqrt(len(W))
                fe.append(dict(side=side, gap=y, n=len(W), chg_day0=m[0], t_day0=m[0] / s[0], chg_day5=m[5], t_day5=m[5] / s[5],
                               chg_day20=m[20], t_day20=m[20] / s[20]))
    FS = pd.DataFrame(fe)
    T = {"gap_regressions": R, "gap_summary": desc, "episodes": EP, "fix_surprise_events": FE, "fix_surprise_paths": FS}
    with open(ROOT / "outputs/step10_gap_events_report.md", "w", encoding="utf-8") as f:
        f.write("# Step 10: onshore-offshore gap and event studies (auto-generated by src/step10_gap_events.py)\n\n"
                "Gaps are CNY minus CNH (spot: CNH minus CNY, bp). p and p_shape in pp. Event changes are relative to the mean of days -20 to -6.\n\n")
        for n, t in T.items():
            t = t.round(4); t.to_csv(TAB / f"step10_{n}.csv", index=not isinstance(t.index, pd.RangeIndex))
            z = t.reset_index() if not isinstance(t.index, pd.RangeIndex) else t
            cols = [str(c) for c in z.columns]
            f.write(f"## {n}\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
            f.writelines("| " + " | ".join("" if pd.isna(v) else str(v).replace(" 00:00:00", "") for v in r) + " |\n" for r in z.values)
            f.write("\n")
            print("==", n); print(t.round(3).to_string()[:5000])


if __name__ == "__main__":
    main()
