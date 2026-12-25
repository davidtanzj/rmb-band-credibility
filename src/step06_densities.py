"""Step 6 of the 12-step outline: risk-neutral densities from the Step 5 smiles.

For every smile: the SVI density in closed form on +/-60 ATM standard deviations (3,681
points, finest inside +/-8), a Breeden-Litzenberger finite-difference check, mass and forward (martingale)
checks, moments and quantiles of S_T/F - 1, a mode count, and the vanna-volga density as the
robustness check. Band-break probabilities are Step 7.

Reads   data/processed/step05_smiles.csv
Writes  data/processed/step06_densities.csv (one row per smile)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from densities import XG, call, fd_density_k, moments, n_modes, svi_density_k, svi_w, vv_call

ROOT = Path(__file__).resolve().parents[1]
SM = ROOT / "data/processed/step05_smiles.csv"
OUT = ROOT / "data/processed/step06_densities.csv"
KEEP = ["date", "market", "tenor", "reading", "is_default", "status", "n_pts", "F", "T", "ATM", "v",
        "x_U", "d_weak_1630", "edge_zone"]


def block(d: pd.DataFrame) -> pd.DataFrame:
    r = {c: d[c].to_numpy()[:, None] for c in d.columns if c.startswith("svi_")}
    F, v = d["F"].to_numpy()[:, None], d["v"].to_numpy()[:, None]
    k = XG[None, :] * v
    p = svi_density_k(r, k)
    out = {f"svi_{a}": b for a, b in moments(p, k, F[:, 0]).items()}
    out["svi_pmin"] = (p / p.max(1, keepdims=True)).min(1)
    out["svi_modes"] = n_modes(p)
    # finite-difference Breeden-Litzenberger on the same grid, as a check on the closed form
    inner = np.abs(XG) <= 8
    ki = k[:, inner]
    K = F * np.exp(ki)
    pf = fd_density_k(call(K, F, np.sqrt(svi_w(r, ki))), K)
    out["bl_maxdiff"] = np.abs(pf - p[:, inner][:, 1:-1]).max(1) / p.max(1)
    # Step 5 enforced g >= 0 on +/-8 sd only; flag smiles whose density dips below zero
    # further out, or whose mean misses the forward by more than a pip
    out["density_ok"] = (out["svi_pmin"] >= -1e-6) & (np.abs(out["svi_mean_err_pips"]) <= 1)
    # vanna-volga on 25P, ATM, 25C
    sq = np.sqrt(d["T"].to_numpy())[:, None] / 100
    s1, s2, s3 = (d[f"vol_{q}"].to_numpy()[:, None] * sq for q in ("25P", "ATM", "25C"))
    k1, k2, k3 = (d[f"K_{q}"].to_numpy()[:, None] for q in ("25P", "ATM", "25C"))
    xv = XG[(XG >= -6) & (XG <= 6)][None, :]
    kv = xv * v
    Kv = F * np.exp(kv)
    with np.errstate(all="ignore"):
        pv = fd_density_k(vv_call(Kv, F, k1, k2, k3, s1, s2, s3), Kv)
        ok = np.isfinite(pv).all(1)
        pv = np.where(np.isfinite(pv), pv, 0)
        out["vv_negmass"] = np.clip(-pv, 0, None).sum(1) * (kv[:, 2] - kv[:, 1])
        out.update({f"vv_{a}": b for a, b in moments(np.clip(pv, 0, None), kv[:, 1:-1], F[:, 0]).items()})
    out["vv_finite"] = ok
    o = d[KEEP].reset_index(drop=True)
    return pd.concat([o, pd.DataFrame(out)], axis=1)


def main():
    d = pd.read_csv(SM, parse_dates=["date"], low_memory=False)
    res = [block(d.iloc[i:i + 2500]) for i in range(0, len(d), 2500)]
    res = pd.concat(res, ignore_index=True)
    res.to_csv(OUT, index=False, float_format="%.7g")
    print(len(res), "densities ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
