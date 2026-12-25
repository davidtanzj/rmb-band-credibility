"""FX option conventions layer: delta definitions, delta-to-strike, and ATM strikes.

All rates are continuously compounded on one ACT/365 clock (as saved by Step 2):
    F  = outright forward (CNY per USD)
    T  = year fraction to expiry
    df_f = exp(-r_f T), the USD (foreign) discount factor
Vols are decimals (0.04 = 4%).

Delta kinds (Reiswich and Wystup 2010), phi = +1 call, -1 put:
    "spot"     Delta = phi df_f N(phi d1)
    "fwd"      Delta = phi N(phi d1)
    "spot_pa"  Delta = phi df_f (K/F) N(phi d2)          premium-adjusted (premium in USD)
    "fwd_pa"   Delta = phi (K/F) N(phi d2)
ATM kinds:
    "dns"  delta-neutral straddle; K = F exp(+s^2 T/2) without premium adjustment,
           K = F exp(-s^2 T/2) with it
    "fwd"  K = F

The convention is a switch: every function takes `kind`. Nothing here decides which
convention a market uses; that is logged in WBTF_METHODS_LOG.md (Step 3).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

KINDS = ("spot", "fwd", "spot_pa", "fwd_pa")


def _d1d2(K, F, T, s):
    v = s * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return d1, d1 - v


def delta(K, F, T, s, df_f, call: bool, kind: str):
    phi = 1.0 if call else -1.0
    d1, d2 = _d1d2(K, F, T, s)
    if kind == "fwd":
        return phi * norm.cdf(phi * d1)
    if kind == "spot":
        return phi * df_f * norm.cdf(phi * d1)
    if kind == "fwd_pa":
        return phi * (K / F) * norm.cdf(phi * d2)
    if kind == "spot_pa":
        return phi * df_f * (K / F) * norm.cdf(phi * d2)
    raise ValueError(kind)


def strike_from_delta(dlt, F, T, s, df_f, call: bool, kind: str) -> float:
    """Strike for a signed delta (calls > 0, puts < 0). Scalar inputs.

    Unadjusted deltas invert in closed form. Premium-adjusted deltas are solved
    numerically. A premium-adjusted call delta is not monotone in K, so the root is
    taken on the out-of-the-money side of its maximum (Reiswich and Wystup)."""
    phi = 1.0 if call else -1.0
    v = s * np.sqrt(T)
    if kind in ("spot", "fwd"):
        a = dlt / (df_f if kind == "spot" else 1.0)
        return float(F * np.exp(-phi * norm.ppf(phi * a) * v + 0.5 * v * v))
    k_unadj = strike_from_delta(dlt, F, T, s, df_f, call, "spot" if kind == "spot_pa" else "fwd")
    f = lambda K: delta(K, F, T, s, df_f, call, kind) - dlt
    if call:
        # PA call delta peaks at K_max where d2 solves v N(d2) = n(d2); search right of it
        d2max = brentq(lambda x: v * norm.cdf(x) - norm.pdf(x), -8.0, 40.0)
        k_max = F * np.exp(-d2max * v - 0.5 * v * v)
        if f(k_max) < 0:
            return float("nan")          # delta not attainable
        return float(brentq(f, k_max, k_unadj))   # PA strike lies left of the unadjusted one
    # puts: PA delta is monotone; PA put strike lies left of the unadjusted one
    lo = F * np.exp(-12 * v)
    return float(brentq(f, lo, k_unadj))


def atm_strike(F, T, s, kind: str, atm: str = "dns") -> float:
    if atm == "fwd":
        return float(F)
    pa = kind.endswith("_pa")
    return float(F * np.exp((-0.5 if pa else 0.5) * s * s * T))


def pillar_strikes(F, T, df_f, atm, rr25, bf25, rr10, bf10, kind, atm_kind="dns"):
    """Strikes of the five quoted pillars, reading the quotes as a smile strangle
    (sigma_25C = ATM + BF25 + RR25/2, and so on). This is the CFETS reading of its own
    curve; the market-strangle calibration is Step 4. Vols in percent in, strikes out."""
    v = {"10P": atm + bf10 - rr10 / 2, "25P": atm + bf25 - rr25 / 2, "ATM": atm,
         "25C": atm + bf25 + rr25 / 2, "10C": atm + bf10 + rr10 / 2}
    v = {k: x / 100 for k, x in v.items()}
    out = {"10P": strike_from_delta(-0.10, F, T, v["10P"], df_f, False, kind),
           "25P": strike_from_delta(-0.25, F, T, v["25P"], df_f, False, kind),
           "ATM": atm_strike(F, T, v["ATM"], kind, atm_kind),
           "25C": strike_from_delta(0.25, F, T, v["25C"], df_f, True, kind),
           "10C": strike_from_delta(0.10, F, T, v["10C"], df_f, True, kind)}
    return out, v


# ----------------------------------------------------------------------------- pricing
def gk_fwd_price(K, F, T, s, call: bool):
    """Garman-Kohlhagen value in forward terms (CNY per 1 USD notional, undiscounted).
    Multiply by df_d = exp(-r_d T) for today's value."""
    phi = 1.0 if call else -1.0
    d1, d2 = _d1d2(K, F, T, s)
    return phi * (F * norm.cdf(phi * d1) - K * norm.cdf(phi * d2))


def _parabola(xs, ys):
    """Quadratic through three points (x, sigma); returns a callable."""
    c = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 2)
    return lambda x: np.polyval(c, x)


def _smile_from_bf(F, T, df_f, s_atm, rr, bf_ss, dlt, kind, atm_kind):
    """Three-point smile (put pillar, ATM, call pillar) for a smile-strangle bf_ss.
    Interpolated as a parabola in log-moneyness: used only to reprice the market
    strangle during calibration (the proper smile fit is Step 5)."""
    sc, sp = s_atm + bf_ss + rr / 2, s_atm + bf_ss - rr / 2
    kc = strike_from_delta(dlt, F, T, sc, df_f, True, kind)
    kp = strike_from_delta(-dlt, F, T, sp, df_f, False, kind)
    ka = atm_strike(F, T, s_atm, kind, atm_kind)
    xs = [np.log(kp / F), np.log(ka / F), np.log(kc / F)]
    return _parabola(xs, [sp, s_atm, sc]), (kp, ka, kc)


def market_strangle_to_smile_bf(F, T, df_f, s_atm, rr, bf_mkt, dlt, kind, atm_kind="dns"):
    """Convert a market (broker) strangle butterfly into the smile-strangle butterfly.

    Market strangle (Reiswich and Wystup 2010; Clark 2011): price a delta-dlt strangle at
    the single vol s_atm + bf_mkt, with its strikes found using that same vol. The smile
    must reprice that strangle at those strikes. We solve for the smile-strangle offset
    bf_ss such that the three-point smile through (put, ATM, call) with
    sigma_call/put = s_atm + bf_ss +/- rr/2 gives the same strangle value.
    Inputs and outputs are decimals. Returns (bf_ss, converged, n_brackets_tried)."""
    s_ms = s_atm + bf_mkt
    kc_ms = strike_from_delta(dlt, F, T, s_ms, df_f, True, kind)
    kp_ms = strike_from_delta(-dlt, F, T, s_ms, df_f, False, kind)
    target = gk_fwd_price(kc_ms, F, T, s_ms, True) + gk_fwd_price(kp_ms, F, T, s_ms, False)

    def gap(bf_ss):
        smile, _ = _smile_from_bf(F, T, df_f, s_atm, rr, bf_ss, dlt, kind, atm_kind)
        vc, vp = smile(np.log(kc_ms / F)), smile(np.log(kp_ms / F))
        if vc <= 0 or vp <= 0:
            return np.nan
        return gk_fwd_price(kc_ms, F, T, vc, True) + gk_fwd_price(kp_ms, F, T, vp, False) - target

    # bracket: scan outward from bf_mkt (bf_ss - bf_mkt grows roughly with rr^2, so the
    # root is usually just above bf_mkt); stop at the first sign change
    steps = [0.0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.015, 0.03, 0.05]
    grid = sorted({bf_mkt + s for s in steps} | {bf_mkt - s for s in steps[1:6]})
    vals = []
    for g in grid:
        try:
            vals.append(gap(g))
        except (ValueError, ZeroDivisionError):
            vals.append(np.nan)
    for (x0, g0), (x1, g1) in zip(zip(grid, vals), zip(grid[1:], vals[1:])):
        if np.isfinite(g0) and np.isfinite(g1) and g0 * g1 <= 0:
            if g0 == 0:
                return float(x0), True, 0
            return float(brentq(gap, x0, x1, xtol=1e-9)), True, 1
    return float("nan"), False, 0


def pillar_points(F, T, df_f, atm, rr25, bf25, rr10, bf10, kind, atm_kind="dns",
                  butterfly="smile"):
    """Five vol points and their strikes for one day, market, and tenor.

    Quotes in vol percent. butterfly="smile": sigma = ATM + BF +/- RR/2 directly.
    butterfly="market": first convert each BF (25D and 10D separately) to its
    smile-strangle equivalent with market_strangle_to_smile_bf, then do the same.
    Returns dict with vols (%), strikes, smile BFs (%), and a convergence flag."""
    a, r25, b25, r10, b10 = (x / 100 for x in (atm, rr25, bf25, rr10, bf10))
    c25 = c10 = True
    if butterfly == "market":
        b25s, c25, _ = market_strangle_to_smile_bf(F, T, df_f, a, r25, b25, 0.25, kind, atm_kind)
        b10s, c10, _ = market_strangle_to_smile_bf(F, T, df_f, a, r10, b10, 0.10, kind, atm_kind)
    elif butterfly == "smile":
        b25s, b10s = b25, b10
    else:
        raise ValueError(butterfly)
    # conv25: ATM and both 25D points exist; conv: all five points exist. When only the 10D
    # conversion fails, the ATM and 25D pillars are still returned and the 10D ones are NaN.
    out = {"conv": False, "conv25": False, "bf25_smile": b25s * 100, "bf10_smile": b10s * 100}
    if not c25:
        return out
    v = {"25P": a + b25s - r25 / 2, "ATM": a, "25C": a + b25s + r25 / 2}
    if c10:
        v.update({"10P": a + b10s - r10 / 2, "10C": a + b10s + r10 / 2})
    if min(v[p] for p in ("25P", "ATM", "25C")) <= 0:
        return out
    out["conv25"] = True
    if c10 and min(v["10P"], v["10C"]) <= 0:
        v.pop("10P"); v.pop("10C")
    out["conv"] = "10P" in v
    for p in ("10P", "25P", "ATM", "25C", "10C"):
        if p not in v:
            continue
        if p == "ATM":
            k = atm_strike(F, T, v[p], kind, atm_kind)
        else:
            dl = 0.10 if p.startswith("10") else 0.25
            call = p.endswith("C")
            k = strike_from_delta(dl if call else -dl, F, T, v[p], df_f, call, kind)
        out[f"vol_{p}"] = v[p] * 100
        out[f"K_{p}"] = k
        out[f"C_{p}"] = gk_fwd_price(k, F, T, v[p], True)   # forward call value at the pillar
    return out


# ----------------------------------------------------------------------------- project defaults
# Chosen in Step 3. Change here to rerun
# every downstream step under another convention.
DEFAULTS = {
    "CNY": {"delta": "spot", "atm": "dns", "butterfly": "smile"},      # CFETS formula, premium in CNY
    "CNH": {"delta": "spot_pa", "atm": "dns", "butterfly": "market"},  # premium in USD
}
ROBUSTNESS = {
    "CNY": {"delta": "spot", "atm": "dns", "butterfly": "market"},
    "CNH": {"delta": "spot_pa", "atm": "dns", "butterfly": "smile"},
    "CNH_fwd_delta": {"delta": "fwd_pa", "atm": "dns", "butterfly": "market"},
}
