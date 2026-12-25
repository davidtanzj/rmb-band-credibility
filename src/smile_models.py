"""Smile models for Step 5: SVI (five points), a three-parameter SVI slice, and vanna-volga.

Everything is fitted in scaled units: x = ln(K/F) / v and wt = w / v^2, with v = sATM sqrt(T)
and w = sigma^2 T (total variance). Raw SVI (Gatheral):
    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2))
Scaled and raw parameters are linked by a = a~ v^2, b = b~ v, m = m~ v, s = s~ v.

Butterfly arbitrage (Durrleman): the density is non-negative where g >= 0,
    g = (1 - k w'/(2w))^2 - w'^2/4 (1/w + 1/4) + w''/2.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr

XG = np.linspace(-8, 8, 161)       # strike grid in ATM standard deviations, butterfly test
VOL_UNIT = 0.02                    # vol points: residual scale of the pillar errors
G_MARGIN, G_UNIT, CAL_UNIT = 0.005, 0.002, 0.002


# ---------------------------------------------------------------- SVI in scaled units
def svi(p, x):
    a, b, rho, m, s = p
    return a + b * (rho * (x - m) + np.sqrt((x - m) ** 2 + s * s))


def svi_g(p, x, v):
    a, b, rho, m, s = p
    r = np.sqrt((x - m) ** 2 + s * s)
    w = np.maximum(a + b * (rho * (x - m) + r), 1e-8)
    w1 = b * (rho + (x - m) / r)
    w2 = b * s * s / r ** 3
    return (1 - x * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + v * v / 4) + w2 / 2


def _unpack5(q):
    b, rho, m, s = np.exp(q[1]), np.tanh(q[2]), 4 * np.tanh(q[3] / 4), 0.05 + np.exp(q[4])
    wmin = np.exp(q[0])
    return np.array([wmin - b * s * np.sqrt(1 - rho * rho), b, rho, m, s])


def _unpack3(q):
    """Three-parameter slice (the SSVI form) written as raw SVI."""
    th, rho, phi = np.exp(q[0]), np.tanh(q[1]), np.exp(q[2])
    return np.array([th / 2 * (1 - rho * rho), th * phi / 2, rho, -rho / phi,
                     np.sqrt(1 - rho * rho) / phi])


def fit_svi(x, vol, v, sT, n_par=5, floor=None, butterfly=True):
    """Fit to pillar vols (vol points) at scaled log-moneyness x. sT = ATM vol in points.
    floor = (x grid, scaled total variance) the slice must stay above (calendar repair).
    Returns scaled params, vol errors, and whether the unconstrained fit already passed."""
    un = _unpack5 if n_par == 5 else _unpack3
    sk = np.clip((vol[-1] - vol[0]) / (vol[-1] + vol[0]) * 2, -0.8, 0.8)
    if n_par == 5:
        starts = [np.array([np.log(0.8), np.log(0.3), np.arctanh(sk * .8), -sk, np.log(1.0)]),
                  np.array([np.log(0.9), np.log(0.15), np.arctanh(sk * .5), 0., np.log(0.4)])]
        prior0, pw = np.array([np.log(.8), np.log(.3), 0, 0, np.log(1.)]), 0.02
    else:
        starts = [np.array([0., np.arctanh(sk * .8), np.log(0.7)])]
        prior0, pw = starts[0], 0.002

    def resid(q, con):
        p = un(q)
        e = (np.sqrt(np.maximum(svi(p, x), 1e-8)) * sT - vol) / VOL_UNIT
        out = [e, pw * (q - prior0)]
        if con and butterfly:
            out.append(np.minimum(svi_g(p, XG, v) - G_MARGIN, 0) / G_UNIT)
        if floor is not None:
            out.append(np.minimum(svi(p, floor[0]) / floor[1] - 1.001, 0) / CAL_UNIT)
        return np.concatenate(out)

    def solve(con, q0s):
        best = None
        for q0 in q0s:
            try:
                r = least_squares(resid, q0, args=(con,), max_nfev=200)
            except ValueError:
                continue
            if best is None or r.cost < best.cost:
                best = r
            if best.cost < 0.5:
                break
        return best

    r = solve(False, starts)
    raw_ok = bool(svi_g(un(r.x), XG, v).min() >= 0)
    raw_err = np.abs(np.sqrt(np.maximum(svi(un(r.x), x), 1e-8)) * sT - vol).max()
    if butterfly and not raw_ok:
        r = solve(True, [r.x] + starts)
    p = un(r.x)
    err = np.sqrt(np.maximum(svi(p, x), 1e-8)) * sT - vol
    return p, err, raw_ok, float(raw_err)


# ---------------------------------------------------------------- pricing and vanna-volga
def call(K, F, sd):
    d1 = np.log(F / K) / sd + sd / 2
    return F * ndtr(d1) - K * ndtr(d1 - sd)


def otm(K, F, sd):
    c = call(K, F, sd)
    return np.where(K >= F, c, c - F + K)


def vega(K, F, sd):
    d1 = np.log(F / K) / sd + sd / 2
    return F * np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi)      # per unit of total sd


def vv_call(K, F, K3, sd3):
    """Castagna-Mercurio vanna-volga call (forward value), pivots 25P, ATM, 25C."""
    k1, k2, k3 = K3
    s = sd3[1]
    L, lk = np.log, np.log(K)
    vg = vega(K, F, s)
    x1 = vg / vega(k1, F, s) * (L(k2) - lk) * (L(k3) - lk) / (L(k2 / k1) * L(k3 / k1))
    x3 = vg / vega(k3, F, s) * (lk - L(k1)) * (lk - L(k2)) / (L(k3 / k1) * L(k3 / k2))
    return (call(K, F, s) + x1 * (call(k1, F, sd3[0]) - call(k1, F, s))
            + x3 * (call(k3, F, sd3[2]) - call(k3, F, s)))


def implied_sd(c, K, F):
    """Total implied sd (sigma sqrt T) from a forward call value; NaN if none exists."""
    lo, hi = 1e-5, 2.0
    f = lambda sd: float(call(K, F, sd)) - c
    if not (f(lo) < 0 < f(hi)):
        return np.nan
    return brentq(f, lo, hi, xtol=1e-10)


def density_x(C, K, v):
    """Density per unit of x from call values on a strike grid (second differences)."""
    sl = np.diff(C) / np.diff(K)
    km = (K[1:] + K[:-1]) / 2
    return np.diff(sl) / np.diff(km) * K[1:-1] * v
