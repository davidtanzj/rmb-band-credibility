"""Step 8 of the 12-step outline: realignment risk (T15) and model-free bounds (T17).

Campa-Chang (1996), undiscounted: if S_T is sure to end in [L, U], convexity gives
    C(K) <= (F - L)(U - K) / (U - L)   for L <= K <= U.
cc_viol = max of C(K) minus that bound over the quoted strikes (10P to 10C) inside [L, U],
in pips; positive means the observed prices rule out a band (with today's edges) that holds
for sure. When F > U the bound is violated by construction (the forward is already outside).

Mixture (Malz 1996; a simplified Dumas-Jennergren-Naslund): S_T is lognormal "band holds"
with weight 1 - pi, or lognormal "break" with weight pi, whose mean lies at or beyond the
weak edge U. The mixture mean is the forward. Four free parameters (pi, s1, e2 = ln(E2/U) >= 0,
s2), fitted by least squares to the SVI call prices at nine strikes spanning the quotes
(10P to 10C), in vega units, with three starting values. 1M and 3M, default reading.

Main version (tz_*): the 'band holds' part is truncated at today's weak edge, so all
mass above U comes from the break part: the credible-band reading of T15. The untruncated
version (mix_*) is the robustness check: there the 'holds' part can also spill past U.

Reads   data/processed/step05_smiles.csv, step07_break_probs.csv
Writes  data/processed/step08_realignment.csv
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr

from densities import call, svi_w, vega

ROOT = Path(__file__).resolve().parents[1]
SM = ROOT / "data/processed/step05_smiles.csv"
BP = ROOT / "data/processed/step07_break_probs.csv"
OUT = ROOT / "data/processed/step08_realignment.csv"
SV = ("svi_a", "svi_b", "svi_rho", "svi_m", "svi_s")


def lncall(K, E, s):
    """Undiscounted call on a lognormal with mean E and log-sd s."""
    return call(K, E, s)


def fit_one(r):
    F, U, L = r["F"], r["band_U"], r["band_L"]
    sv = {c: r[c] for c in SV}
    # strikes: the five pillars and the four midpoints (in log-strike)
    kp = np.log(np.array([r[f"K_{q}"] for q in ("10P", "25P", "ATM", "25C", "10C")]) / F)
    if not np.isfinite(kp).all():
        kp = np.log(np.array([r[f"K_{q}"] for q in ("25P", "ATM", "25C")]) / F)
    k = np.sort(np.concatenate([kp, (kp[1:] + kp[:-1]) / 2]))
    K = F * np.exp(k)
    w = svi_w(sv, k)
    C = call(K, F, np.sqrt(w))
    sat = r["ATM"] / 100 * np.sqrt(r["T"])
    vg = vega(K, F, sat)  # dC/d(total sd): residuals are then errors in total sd
    # Campa-Chang on a fine grid across [L, U]
    out = {}
    # observed prices only: the quoted strike range inside [L, U]. A smooth smile always puts
    # some mass above U, so extrapolated strikes would reject every day by construction.
    lo, hi = max(L, K.min()), min(U, K.max())
    Kc = np.linspace(lo, hi, 201) if hi > lo else np.array([hi])
    kc = np.log(Kc / F)
    Cc = call(Kc, F, np.sqrt(svi_w(sv, kc)))
    bound = (F - L) * (U - Kc) / (U - L)
    v = Cc - bound
    i = int(np.argmax(v))
    out["cc_viol_pips"], out["cc_K"] = v[i] * 1e4, Kc[i]
    out["cc_edge_quoted"] = bool(U <= K.max())
    # mixture

    def resid(x):
        pi, s1, e2, s2 = x
        E2 = U * np.exp(e2)
        E1 = (F - pi * E2) / (1 - pi)
        if E1 <= 0:
            return np.full(len(K), 1e3)
        m = (1 - pi) * lncall(K, E1, s1) + pi * lncall(K, E2, s2)
        return (m - C) / vg

    best = None
    for p0 in (0.02, 0.1, 0.3):
        try:
            z = least_squares(resid, [p0, sat, 0.01, sat], bounds=([1e-6, 1e-4, 0, 1e-4], [0.6, 0.5, 0.5, 0.5]), xtol=1e-10, ftol=1e-12)
        except ValueError:
            continue
        if best is None or z.cost < best.cost:
            best = z
    pi, s1, e2, s2 = best.x
    E2 = U * np.exp(e2)
    E1 = (F - pi * E2) / (1 - pi)
    out.update(mix_pi=pi, mix_s1=s1, mix_e2=e2, mix_s2=s2, mix_E1=E1, mix_E2=E2,
               mix_rmse_vol=np.sqrt(np.mean(best.fun ** 2)) / np.sqrt(r["T"]) * 100,
               mix_pi_at_bound=bool(pi < 1e-4 or pi > 0.599),
               # total mixture probability above today's edge (both components)
               mix_p_above_U=(1 - pi) * ndtr((np.log(E1 / U) - s1 * s1 / 2) / s1) + pi * ndtr((np.log(E2 / U) - s2 * s2 / 2) / s2))
    out.update(fit_trunc(r, K, C, vg, F, U, sat))
    return out


def tl_parts(K, mu, s, U):
    """Truncated lognormal (log-mean mu, log-sd s) conditioned on X < U: call prices at K and mean."""
    ex = np.exp(mu + s * s / 2)
    PX = lambda a: ndtr((mu - np.log(a)) / s)                 # P(X > a)
    EX = lambda a: ex * ndtr((mu + s * s - np.log(a)) / s)    # E[X 1{X > a}]
    pU = 1 - PX(U)
    Kc = np.minimum(K, U)
    c = ((EX(Kc) - EX(U)) - Kc * (PX(Kc) - PX(U))) / pU
    return np.where(K >= U, 0.0, c), (ex - EX(U)) / pU


def fit_trunc(r, K, C, vg, F, U, sat):
    """Credible-band mixture: 'band holds' lognormal truncated at U, plus a 'break' lognormal
    whose mean is at or beyond U. Mean matched to F through a heavily weighted residual."""
    def resid(x):
        pi, m1, s1, e2, s2 = x
        E2 = U * np.exp(e2)
        cb, M1 = tl_parts(K, np.log(F) + m1, s1, U)
        m = (1 - pi) * cb + pi * call(K, E2, s2)
        return np.append((m - C) / vg, 50 * ((1 - pi) * M1 + pi * E2 - F) / (F * sat))
    best = None
    for p0 in (0.02, 0.1, 0.3):
        try:
            z = least_squares(resid, [p0, -0.25 * sat, sat, 0.01, sat],
                              bounds=([1e-6, -0.3, 1e-4, 0, 1e-4], [0.95, 0.3, 0.5, 0.5, 0.5]), xtol=1e-10, ftol=1e-12)
        except ValueError:
            continue
        if best is None or z.cost < best.cost:
            best = z
    pi, m1, s1, e2, s2 = best.x
    E2 = U * np.exp(e2)
    return dict(tz_pi=pi, tz_m1=m1, tz_s1=s1, tz_e2=e2, tz_s2=s2, tz_E2=E2,
                tz_rmse_vol=np.sqrt(np.mean(best.fun[:-1] ** 2)) / np.sqrt(r["T"]) * 100,
                tz_mean_err_pips=best.fun[-1] / 50 * F * sat * 1e4,
                tz_p_above_U=pi * ndtr((np.log(E2 / U) - s2 * s2 / 2) / s2))


def run(rows):
    return [fit_one(r) for r in rows]


def main():
    d = pd.read_csv(SM, parse_dates=["date"], low_memory=False)
    d = d[d.is_default.astype(str).eq("True") & d.tenor.isin(["1M", "3M"]) & (d.date >= "2015-08-11")]
    b = pd.read_csv(BP, parse_dates=["date"], usecols=["date", "market", "tenor", "reading", "band_U", "CNY_1630", "p_svi", "p_move", "density_ok"])
    d = d.merge(b, on=["date", "market", "tenor", "reading"])
    d["band_L"] = d.band_U * 0.98 / 1.02
    d = d.reset_index(drop=True)
    recs = d.to_dict("records")
    chunks = [recs[i::8] for i in range(8)]
    with Pool(8) as p:
        res = p.map(run, chunks)
    out = [None] * len(recs)
    for j, ch in enumerate(res):
        for i, o in enumerate(ch):
            out[j + 8 * i] = o
    o = pd.concat([d[["date", "market", "tenor", "reading", "status", "density_ok", "F", "T", "ATM", "band_U", "band_L", "CNY_1630",
                      "p_svi", "p_move"]], pd.DataFrame(out)], axis=1)
    o.to_csv(OUT, index=False, float_format="%.7g")
    print(len(o), "rows ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
