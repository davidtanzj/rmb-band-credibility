"""Step 5 of the 12-step outline: one smooth, arbitrage-free smile per day, tenor, and market.

Main model SVI on five pillars (three-parameter slice on days with only 25P/ATM/25C);
comparison model vanna-volga on 25P/ATM/25C. Tests butterfly arbitrage (density >= 0) and
calendar arbitrage (total variance rising with tenor at fixed ln(K/F)), repairs by refitting
with the constraint, and flags what is left. No densities or probabilities here (Step 6).

Reads   data/processed/step04_pillars.csv, panel_daily_union_clean.csv
Writes  data/processed/step05_smiles.csv (analysis: src/step05_report.py)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from qc_rules import SMILE_TENORS
from smile_models import (XG, call, density_x, fit_svi, implied_sd, otm, svi, svi_g, vega,
                          vv_call)
from fx_conventions import DEFAULTS, pillar_points, strike_from_delta

ROOT = Path(__file__).resolve().parents[1]
PIL = ROOT / "data/processed/step04_pillars.csv"
PANEL = ROOT / "data/processed/panel_daily_union_clean.csv"
OUT = ROOT / "data/processed/step05_smiles.csv"
P5 = ["10P", "25P", "ATM", "25C", "10C"]
XF = np.linspace(-6, 6, 481)          # fine grid, density test
XC = np.linspace(-5, 5, 81)           # calendar test grid, in sds of the shorter tenor
DENS_TOL = 1e-3                       # density per sd (a normal peaks at 0.40)
CAL_TOL = 1e-3                        # relative total-variance tolerance


def prep(r):
    ps = P5 if r["conv"] else ["25P", "ATM", "25C"]
    K = np.array([r[f"K_{p}"] for p in ps])
    vol = np.array([r[f"vol_{p}"] for p in ps])
    v = r["ATM"] / 100 * np.sqrt(r["T"])
    return ps, K, vol, v, np.log(K / r["F"]) / v


def strangle_errs(r, p, v):
    """Smile value minus broker value of the 25D and 10D market strangles, in vol points."""
    kd, F, T, at, out = DEFAULTS[r["market"]]["delta"], r["F"], r["T"], r["ATM"], []
    for dl, bf in ((0.25, r["BF25"]), (0.10, r["BF10"])):
        sm = (at + bf) / 100
        ks = np.array([strike_from_delta(-dl, F, T, sm, r["df_f"], False, kd),
                       strike_from_delta(dl, F, T, sm, r["df_f"], True, kd)])
        sdm = np.sqrt(np.maximum(svi(p, np.log(ks / F) / v), 1e-8)) * v
        tgt = otm(ks, F, np.full(2, sm * np.sqrt(T)))
        out.append((otm(ks, F, sdm) - tgt).sum() / vega(ks, F, sm * np.sqrt(T)).sum()
                   / np.sqrt(T) * 100)
    return np.array(out)


def calibrate_market(r, n):
    """Direct market-strangle calibration: find the smile butterflies whose fitted smile
    reprices the broker strangles (both with n = 5, only the 25D with n = 3).
    Step 4 did this with a separate parabola per delta, which is too crude for the 10D wing."""
    F, T, at = r["F"], r["T"], r["ATM"]
    v = at / 100 * np.sqrt(T)
    bf = np.array([r["BF25"], r["BF10"]], float)
    best, step = None, 1.0
    for it in range(25):
        pp = pillar_points(F, T, r["df_f"], at, r["RR25"], bf[0], r["RR10"], bf[1],
                           kind=DEFAULTS[r["market"]]["delta"],
                           atm_kind=DEFAULTS[r["market"]]["atm"], butterfly="smile")
        if not pp["conv"]:
            bf = bf + 0.05
            continue
        q = {**r, **pp, "conv": n == 5}
        ps, K, vol, v, x = prep(q)
        if not np.isfinite(K).all() or (np.diff(K) <= 0).any():
            bf = bf + 0.05
            continue
        p, err, _, _ = fit_svi(x, vol, v, at, n)
        e = strangle_errs(r, p, v)
        if n == 3:
            e[1] = 0.0
        score = max(np.abs(e).max(), np.abs(err).max())
        if best is None or score < best[0]:
            best = (score, q, e.copy())
        elif it > 8:
            step = max(step * 0.7, 0.2)
        if np.abs(e).max() < 0.002:
            break
        bf = bf - step * e
    return best


def cal_breach(p_s, v_s, p_l, v_l, kq):
    """Largest relative fall of total variance from the short to the long tenor:
    inside the shorter tenor's quoted range kq, and on +/-5 sd."""
    f = lambda k: 1 - svi(p_l, k / v_l) * v_l ** 2 / (svi(p_s, k / v_s) * v_s ** 2)
    return f(np.linspace(*kq, 41)).max(), f(XC * v_s).max()


def fit_group(rows):
    """One date, market, and reading: fit each tenor, then go up the curve."""
    out, prev = [], None
    for r in rows:
        dir5 = None
        if r["reading"] == "market":
            n0 = 5 if r["conv"] else 3
            best = calibrate_market(r, n0)
            if n0 == 3:
                dir5 = calibrate_market(r, 5)      # would five points work after all?
            s4 = {q: r[f"vol_{q}"] for q in P5}
            if best is not None:
                r = best[1]
        ps, K, vol, v, x = prep(r)
        n = 5 if len(ps) == 5 else 3
        F, T, at = r["F"], r["T"], r["ATM"]
        p, err, raw_ok, raw_err = fit_svi(x, vol, v, at, n)
        o = {k: r[k] for k in ["date", "market", "tenor", "reading", "is_default", "F", "T", "ATM"]}
        o.update(n_pts=n, v=v, bf_raw_ok=raw_ok, raw_max_err=raw_err,
                 bf_fit_max_err=np.abs(err).max())
        if r["reading"] == "market":
            o["direct_ok"] = best is not None
            o["direct5_score"] = np.nan if dir5 is None else dir5[0]
            for q in P5:
                o[f"d_step4_{q}"] = (r[f"vol_{q}"] - s4[q]) if q in ps else np.nan
        for q in P5:
            o[f"vol_{q}"], o[f"K_{q}"] = (r[f"vol_{q}"], r[f"K_{q}"]) if q in ps else (np.nan, np.nan)
        o["g_raw_q"] = svi_g(fit_svi(x, vol, v, at, n, butterfly=False)[0], np.linspace(x[0], x[-1], 61), v).min()
        cur = dict(p=p, v=v, kq=(x[0] * v, x[-1] * v), rawp=p)
        o["cal_q"] = o["cal_5sd"] = np.nan
        o["cal_repaired"] = False
        if prev is not None:
            o["cal_q"], o["cal_5sd"] = cal_breach(prev["rawp"], prev["v"], p, v, prev["kq"])
            o["cal_prev"] = prev["tenor"]
            now = cal_breach(prev["p"], prev["v"], p, v, prev["kq"])
            if max(now) > CAL_TOL:
                xs = XC * prev["v"] / v
                fl = svi(prev["p"], XC) * prev["v"] ** 2 / v ** 2
                p2, err2, _, _ = fit_svi(x, vol, v, at, n, floor=(xs, fl))
                cur["p"], err, o["cal_repaired"] = p2, err2, True
                o["atm_shift_repair"] = 100 * (np.sqrt(svi(p2, 0)) - np.sqrt(svi(p, 0))) * at / 100
        p2 = cur["p"]
        if prev is not None:
            o["cal_q_final"], o["cal_5sd_final"] = cal_breach(prev["p"], prev["v"], p2, v, prev["kq"])
        o["g_min_final"] = svi_g(p2, XG, v).min()
        o["max_err"], o["rmse"] = np.abs(err).max(), np.sqrt((err ** 2).mean())
        for q, e in zip(ps, err):
            o[f"err_{q}"] = e
        for nm, val, sc in zip(["a", "b", "rho", "m", "s"], p2, [v * v, v, 1, v, v]):
            o[f"svi_{nm}"] = val * sc
        for nm, val, sc in zip(["a", "b", "rho", "m", "s"], p, [v * v, v, 1, v, v]):
            o[f"raw_{nm}"] = val * sc

        # three-point models, judged on the 10D quotes they did not see
        K3 = np.array([r["K_25P"], r["K_ATM"], r["K_25C"]])
        sd3 = np.array([r["vol_25P"], r["vol_ATM"], r["vol_25C"]]) / 100 * np.sqrt(T)
        x3 = np.log(K3 / F) / v
        p3 = p if n == 3 else fit_svi(x3, sd3 / np.sqrt(T) * 100, v, at, 3)[0]
        if n == 5:
            for q in ("10P", "10C"):
                kk, mv = r[f"K_{q}"], r[f"vol_{q}"]
                o[f"vv_err_{q}"] = implied_sd(float(vv_call(kk, F, K3, sd3)), kk, F) / np.sqrt(T) * 100 - mv
                o[f"svi3_err_{q}"] = np.sqrt(svi(p3, np.log(kk / F) / v)) * at - mv

        # density on the fine grid: final SVI and vanna-volga
        Kf = F * np.exp(XF * v)
        Cs, Cv = call(Kf, F, np.sqrt(svi(p2, XF)) * v), vv_call(Kf, F, K3, sd3)
        xx = XF[1:-1]
        for nm, C in (("svi", Cs), ("vv", Cv)):
            d = density_x(C, Kf, v)
            o[f"{nm}_dmin"] = d.min()
            inside = (xx >= x[0]) & (xx <= x[-1])
            o[f"{nm}_dmin_q"] = d[inside].min()
            bad = xx[d < -DENS_TOL]
            o[f"{nm}_bad_lo"], o[f"{nm}_bad_hi"] = (bad.min(), bad.max()) if len(bad) else (np.nan, np.nan)
        o["vv_neg_price"] = bool((np.where(Kf >= F, Cv, Cv - F + Kf) < -1e-7).any())

        # does the smile reprice the broker strangle? (market reading only, error in vol points)
        if r["reading"] == "market":
            o["ms_err_25"], o["ms_err_10"] = strangle_errs(r, p2, v)

        # weak band edge, onshore only: where it sits and what each model says there
        if r["market"] == "CNY" and np.isfinite(r["band_U"]):
            U = r["band_U"]
            xu = np.log(U / F) / v
            o["x_U"], o["d_weak_1630"] = xu, np.log(U / r["CNY_1630"])
            top = "10C" if n == 5 else "25C"
            o["edge_zone"] = ("beyond 10C" if n == 5 and U > r["K_10C"] else
                              "25C to 10C" if U > r["K_25C"] else "inside 25C")
            o["edge_vol_svi"] = np.sqrt(svi(p2, xu)) * at
            o["edge_vol_svi3"] = np.sqrt(svi(p3, xu)) * at
            o["edge_vol_vv"] = implied_sd(float(vv_call(U, F, K3, sd3)), U, F) / np.sqrt(T) * 100
            o["edge_vol_flat"] = o["edge_vol_svi"] if U <= r[f"K_{top}"] else r[f"vol_{top}"]
            for nm in ("svi", "svi3", "vv", "flat"):
                s_ = o[f"edge_vol_{nm}"]
                o[f"edge_call_pips_{nm}"] = float(call(U, F, s_ / 100 * np.sqrt(T))) * 1e4 if s_ > 0 else np.nan
        # wing: vol at +/-3 and +/-4 ATM sds, each model
        for z in (-4, -3, 3, 4):
            kk = F * np.exp(z * v)
            o[f"w{z:+d}_svi"] = np.sqrt(svi(p2, z)) * at
            o[f"w{z:+d}_vv"] = implied_sd(float(vv_call(kk, F, K3, sd3)), kk, F) / np.sqrt(T) * 100
        out.append(o)
        prev = {**cur, "tenor": r["tenor"]}
    return out


def main():
    d = pd.read_csv(PIL, parse_dates=["date"])
    d = d[d["skip"].isna() & d["conv25"].astype(str).eq("True")].copy()
    d["conv"] = d["conv"].astype(str).eq("True")
    d["is_default"] = d["is_default"].astype(str).eq("True")
    pn = pd.read_csv(PANEL, parse_dates=["date"])[["date", "band_U", "CNY_1630"]]
    d = d.merge(pn, on="date", how="left")
    d["o"] = d["tenor"].map({t: i for i, t in enumerate(SMILE_TENORS)})
    d = d.sort_values(["market", "reading", "date", "o"])
    groups = [g.to_dict("records") for _, g in d.groupby(["market", "reading", "date"], sort=False)]
    with mp.Pool(max(1, mp.cpu_count() - 4)) as pool:
        res = pool.map(fit_group, groups, chunksize=20)
    df = pd.DataFrame([o for g in res for o in g])
    df.to_csv(OUT, index=False, float_format="%.8g")
    print(len(df), "smiles ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
