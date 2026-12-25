"""Step 7 of the 12-step outline: risk-neutral band-break probabilities (T19).

Frozen fix: the weak edge at expiry is today's U_t = 1.02 X_t, so
    p_t = Q(S_T > U_t) = -dC/dK at K = U_t (undiscounted, Breeden-Litzenberger).
For an SVI slice this has a closed form in k = ln(K/F):
    Q(S_T > K) = N(d2) - phi(d2) w'(k) / (2 sqrt(w)),   d2 = -k/sqrt(w) - sqrt(w)/2.
The same edge is applied to CNH, which has no band of its own, as the control.
Robustness: vanna-volga (finite difference of its call price) and a flat ATM lognormal.

Moving fix (David's choice): the fix follows spot by the trailing rule in
fix_rule.py, ln X_T = ln X_t + mu + beta (ln S_T - ln S_t) + eps. Spot breaks the edge at
expiry when ln S_T > [ln U_t + mu + eps - beta ln S_t] / (1 - beta), so
    p_t = E_eps[ Q(S_T > B(eps)) ],
with eps independent of S_T and integrated by 20-point Gauss-Hermite. S_t is each market's
own spot. Variants: mu = 0, and the full-sample beta instead of the trailing one.

Reads   data/processed/step05_smiles.csv, step06_densities.csv, panel_daily_union_clean.csv
Writes  data/processed/step07_break_probs.csv (one row per smile)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from densities import vv_call
from fix_rule import H, REFORM, rolling_rule

ROOT = Path(__file__).resolve().parents[1]
SM = ROOT / "data/processed/step05_smiles.csv"
DN = ROOT / "data/processed/step06_densities.csv"
PANEL = ROOT / "data/processed/panel_daily_union_clean.csv"
OUT = ROOT / "data/processed/step07_break_probs.csv"
MONTHS = {"1M": 1, "2M": 2, "3M": 3, "6M": 6, "9M": 9, "1Y": 12}


def svi_tail(d, k):
    """Q(ln(S_T/F) > k) for SVI rows d (arrays) at log-moneyness k."""
    a, b, rho, m, s = (d[c] for c in ("svi_a", "svi_b", "svi_rho", "svi_m", "svi_s"))
    q = np.sqrt((k - m) ** 2 + s * s)
    w = a + b * (rho * (k - m) + q)
    w1 = b * (rho + (k - m) / q)
    sw = np.sqrt(w)
    d2 = -k / sw - sw / 2
    return ndtr(d2) - np.exp(-d2 * d2 / 2) / np.sqrt(2 * np.pi) * w1 / (2 * sw)


def main():
    d = pd.read_csv(SM, parse_dates=["date"], low_memory=False)
    dn = pd.read_csv(DN, parse_dates=["date"], usecols=["date", "market", "tenor", "reading", "density_ok"])
    d = d.merge(dn, on=["date", "market", "tenor", "reading"], how="left")
    P = pd.read_csv(PANEL, parse_dates=["date"]).set_index("date")
    d = d.join(P[["band_U", "CNY_1630", "CNY_FIX"]], on="date")
    d = d[d.band_U.notna()].copy()
    F, U = d.F.to_numpy(), d.band_U.to_numpy()
    kU = np.log(U / F)
    d["kU_sd"] = kU / d.v
    d["p_svi"] = svi_tail({c: d[c].to_numpy() for c in ("svi_a", "svi_b", "svi_rho", "svi_m", "svi_s")}, kU)
    sq = np.sqrt(d["T"].to_numpy()) / 100
    s1, s2, s3 = (d[f"vol_{q}"].to_numpy() * sq for q in ("25P", "ATM", "25C"))
    k1, k2, k3 = (d[f"K_{q}"].to_numpy() for q in ("25P", "ATM", "25C"))
    h = U * 1e-4
    with np.errstate(all="ignore"):
        d["p_vv"] = -(vv_call(U + h, F, k1, k2, k3, s1, s2, s3) - vv_call(U - h, F, k1, k2, k3, s1, s2, s3)) / (2 * h)
    sd = d.ATM.to_numpy() * sq
    d["p_flat"] = ndtr(-kU / sd - sd / 2)
    # moving fix
    gx, gw = np.polynomial.hermite_e.hermegauss(20)
    gw = gw / gw.sum()
    sv = {c: d[c].to_numpy() for c in ("svi_a", "svi_b", "svi_rho", "svi_m", "svi_s")}
    spot_col = {"CNY": "CNY_1630", "CNH": "CNH_SPOT"}
    for c in ("beta", "mu", "sig", "beta_full"):
        d[c] = np.nan
    for mk, col in spot_col.items():
        for tn, h in H.items():
            rr = rolling_rule(P.CNY_FIX, P[col], h)
            x = P[["CNY_FIX", col]].dropna(); x = x[x.index >= REFORM]
            dy, dx = np.log(x.CNY_FIX).diff(h), np.log(x[col]).diff(h)
            bf = float(np.clip(np.cov(dy.dropna(), dx[dy.notna()])[0, 1] / dx[dy.notna()].var(), 0, .95))
            m = (d.market == mk) & (d.tenor == tn)
            j = rr.reindex(d.loc[m, "date"])
            d.loc[m, ["beta", "mu", "sig"]] = j[["beta", "mu", "sig"]].to_numpy()
            d.loc[m, "beta_full"] = bf
    d["S_t"] = np.where(d.market == "CNY", P.CNY_1630.reindex(d.date).to_numpy(), P.CNH_SPOT.reindex(d.date).to_numpy())
    lU, lS, lF = np.log(U), np.log(d.S_t.to_numpy()), np.log(F)

    def moving(beta, mu, sig):
        p = 0
        for z, wgt in zip(gx, gw):
            b = (lU + mu + sig * z - beta * lS) / (1 - beta)
            p = p + wgt * svi_tail(sv, b - lF)
        return p
    B, MU, SG = d.beta.to_numpy(), d.mu.to_numpy(), d.sig.to_numpy()
    d["p_move"] = moving(B, MU, SG)
    d["p_move_mu0"] = moving(B, 0 * MU, SG)
    d["p_move_full"] = moving(d.beta_full.to_numpy(), 0 * MU, SG)
    d["p_move_nonoise"] = moving(B, MU, 0 * SG)
    # what happened: 16:30 close (CNY) or spot (CNH) about one tenor later against the frozen edge
    spot = {"CNY": P["CNY_1630"].dropna(), "CNH": P["CNH_SPOT"].dropna() if "CNH_SPOT" in P else None}
    real = np.full(len(d), np.nan)
    for i, (dt, mk, tn) in enumerate(zip(d.date, d.market, d.tenor)):
        s = spot[mk]
        if s is None:
            continue
        tgt = dt + pd.DateOffset(months=MONTHS[tn])
        if tgt > s.index[-1]:
            continue
        real[i] = s.iloc[s.index.searchsorted(tgt, side="right") - 1]
    d["S_expiry"] = real
    d["broke_frozen"] = np.where(np.isfinite(real), real > U, np.nan)
    # and against the edge actually in force on that later day
    Ux = P["band_U"].dropna()
    ue = np.full(len(d), np.nan)
    for i, (dt, tn) in enumerate(zip(d.date, d.tenor)):
        tgt = dt + pd.DateOffset(months=MONTHS[tn])
        if tgt <= Ux.index[-1]:
            ue[i] = Ux.iloc[Ux.index.searchsorted(tgt, side="right") - 1]
    d["U_expiry"] = ue
    d["broke_moving"] = np.where(np.isfinite(real) & np.isfinite(ue), real > ue, np.nan)
    keep = ["date", "market", "tenor", "reading", "is_default", "status", "density_ok", "F", "T", "ATM", "v",
            "band_U", "CNY_1630", "CNY_FIX", "kU_sd", "p_svi", "p_vv", "p_flat", "S_t", "beta", "mu", "sig", "beta_full",
            "p_move", "p_move_mu0", "p_move_full", "p_move_nonoise", "S_expiry", "U_expiry", "broke_frozen", "broke_moving"]
    d[keep].to_csv(OUT, index=False, float_format="%.7g")
    print(len(d), "rows ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
