"""Extension A: the Hong Kong dollar peg as a check on the pipeline (T16, T18).

The HKD Linked Exchange Rate System has a fixed weak-side convertibility undertaking at
U = 7.85 HKD per USD, so here the edge does not move: the frozen-edge case is exact.
For every day with USD/HKD 3M quotes (from the same workbook), build the smile the same way
as for CNH (spot delta, premium-adjusted, DNS ATM, market-strangle butterflies, direct
calibration, SVI), then compute the 90-day risk-neutral probability of breaching 7.85:
  flat_end   Black-Scholes at the ATM vol, ending above 7.85
  flat_touch Black-Scholes at the ATM vol, touching 7.85 at any time before expiry
             (continuous first-passage formula; 1 when spot is at or above 7.85)
  svi_end    the SVI smile's probability of ending above 7.85 (Breeden-Litzenberger)
  tz_pi      the Step 8 credible-band mixture: break weight with the 'holds' part cut off at 7.85
Jermann, Wei and Yue (2025, NBER WP 34300) report that Black-Scholes applied to HKD options
implies an average 90-day probability of about 67% of breaching 7.85 (2007-2025 sample),
against about 3% in their target-zone model; the exact Black-Scholes definition is not in
the summaries available, so both the ending and the touching versions are reported.

Reads   data/processed/panel_daily_union_clean.csv
Writes  data/processed/ext_hkd_peg.csv
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

import step05_fit_smiles as s5
from densities import call, vega
from smile_models import fit_svi, svi
from step08_realignment import fit_trunc

ROOT = Path(__file__).resolve().parents[1]
U, T = 7.85, 0.25
s5.DEFAULTS["HKD"] = {"delta": "spot_pa", "atm": "dns", "butterfly": "market"}  # USD premium, as CNH


def one(r):
    out = {"date": r["date"]}
    S, F, at = r["S"], r["F"], r["ATM"]
    sat = at / 100 * np.sqrt(T)
    # flat Black-Scholes
    out["flat_end"] = ndtr((np.log(F / U) - sat ** 2 / 2) / sat)
    if S >= U:
        out["flat_touch"] = 1.0
    else:
        mu = np.log(F / S) / T - (at / 100) ** 2 / 2       # drift of ln S
        b, s = np.log(U / S), at / 100
        out["flat_touch"] = ndtr((-b + mu * T) / (s * np.sqrt(T))) + np.exp(2 * mu * b / s ** 2) * ndtr((-b - mu * T) / (s * np.sqrt(T)))
    try:
        best = s5.calibrate_market(r, 5)
        if best is None:
            return out
        _, q, e = best
        ps, K, vol, v, x = s5.prep(q)
        p, err, _, _ = fit_svi(x, vol, v, at, 5)
    except Exception:
        return out
    out["svi_max_err"], out["ms_err"] = float(np.abs(err).max()), float(np.abs(e).max())
    h = U * 1e-4
    sd = lambda k: np.sqrt(np.maximum(svi(p, np.log(k / F) / v), 1e-12)) * v
    out["svi_end"] = float(-(call(U + h, F, sd(U + h)) - call(U - h, F, sd(U - h))) / (2 * h))
    # credible-band mixture on the nine Step 8 strikes
    kp = np.log(K / F)
    k = np.sort(np.concatenate([kp, (kp[1:] + kp[:-1]) / 2]))
    Kk = F * np.exp(k)
    C = call(Kk, F, sd(Kk))
    try:
        out.update(fit_trunc({"T": T}, Kk, C, vega(Kk, F, sat), F, U, sat))
    except Exception:
        pass
    return out


def run(rows):
    return [one(r) for r in rows]


def main():
    P = pd.read_csv(ROOT / "data/processed/panel_daily_union_clean.csv", parse_dates=["date"]).set_index("date")
    h = P[["HKD_SPOT", "HKD_FWD_3M", "HKD_3M_ATM", "HKD_3M_RR25", "HKD_3M_BF25", "HKD_3M_RR10", "HKD_3M_BF10", "USD_3M"]].dropna()
    rows = [dict(date=t, market="HKD", S=x.HKD_SPOT, F=x.HKD_SPOT + x.HKD_FWD_3M / 1e4, T=T, df_f=np.exp(-x.USD_3M / 100 * T),
                 ATM=x.HKD_3M_ATM, RR25=x.HKD_3M_RR25, BF25=x.HKD_3M_BF25, RR10=x.HKD_3M_RR10, BF10=x.HKD_3M_BF10)
            for t, x in h.iterrows()]
    with Pool(8) as pool:
        res = pool.map(run, [rows[i::8] for i in range(8)])
    o = pd.DataFrame([z for ch in res for z in ch]).sort_values("date")
    o = o.merge(h.reset_index().rename(columns={"HKD_SPOT": "S", "HKD_3M_ATM": "ATM"})[["date", "S", "ATM"]], on="date")
    o.to_csv(ROOT / "data/processed/ext_hkd_peg.csv", index=False, float_format="%.7g")
    print(len(o), "days;", o.svi_end.notna().mean().round(3), "smiles fitted")


if __name__ == "__main__":
    main()
