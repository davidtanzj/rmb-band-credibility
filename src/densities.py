"""Risk-neutral densities from fitted smiles (Step 6).

Breeden-Litzenberger: the forward-measure density of S_T is q(K) = d2C/dK2, with C the
undiscounted (forward) call value. For an SVI slice it has a closed form in k = ln(K/F)
(Gatheral 2004): p(k) = g(k) / sqrt(2 pi w) exp(-d2^2 / 2), d2 = -k / sqrt(w) - sqrt(w) / 2,
with g the Durrleman function, so p >= 0 wherever the butterfly test passed. p is the
density of ln(S_T / F); the density of S_T is p(k) / K.

All functions take arrays of rows (n, 1) against a grid (1, m), so a block of smiles is
done at once.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

# grid in ATM standard deviations: 0.01 apart inside +/-8, 0.05 apart out to +/-60. The far
# tails matter for the mean: on a +/-12 grid the heaviest 2015 1Y smiles lose up to 87 pips.
XG = np.unique(np.round(np.concatenate([np.arange(-60, -8, .05), np.arange(-8, 8.0001, .01), np.arange(8, 60.0001, .05)]), 4))


def svi_w(r, k):
    a, b, rho, m, s = (r[c] for c in ("svi_a", "svi_b", "svi_rho", "svi_m", "svi_s"))
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))


def svi_density_k(r, k):
    """Density of k = ln(S_T/F) under the SVI slice (rows of r against grid k)."""
    a, b, rho, m, s = (r[c] for c in ("svi_a", "svi_b", "svi_rho", "svi_m", "svi_s"))
    q = np.sqrt((k - m) ** 2 + s * s)
    w = a + b * (rho * (k - m) + q)
    w1 = b * (rho + (k - m) / q)
    w2 = b * s * s / q ** 3
    g = (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    return g / np.sqrt(2 * np.pi * w) * np.exp(-d2 * d2 / 2)


def call(K, F, sd):
    d1 = np.log(F / K) / sd + sd / 2
    return F * ndtr(d1) - K * ndtr(d1 - sd)


def vega(K, F, sd):
    d1 = np.log(F / K) / sd + sd / 2
    return F * np.exp(-d1 * d1 / 2) / np.sqrt(2 * np.pi)


def vv_call(K, F, k1, k2, k3, s1, s2, s3):
    """Vanna-volga forward call value (rows broadcast against a strike grid)."""
    L, lk = np.log, np.log(K)
    vg = vega(K, F, s2)
    x1 = vg / vega(k1, F, s2) * (L(k2) - lk) * (L(k3) - lk) / (L(k2 / k1) * L(k3 / k1))
    x3 = vg / vega(k3, F, s2) * (lk - L(k1)) * (lk - L(k2)) / (L(k3 / k1) * L(k3 / k2))
    return (call(K, F, s2) + x1 * (call(k1, F, s1) - call(k1, F, s2))
            + x3 * (call(k3, F, s3) - call(k3, F, s2)))


def fd_density_k(C, K):
    """Breeden-Litzenberger by second differences on a (rows, m) strike grid; density in k."""
    sl = np.diff(C, axis=1) / np.diff(K, axis=1)
    km = (K[:, 1:] + K[:, :-1]) / 2
    q = np.diff(sl, axis=1) / np.diff(km, axis=1)
    return q * K[:, 1:-1]


def moments(p, k, F):
    """Mass, forward error, and moments of S_T/F - 1 from a density in k on grid k (rows, m)."""
    dk = np.gradient(k, axis=1)
    pw = p * dk
    mass = pw.sum(1)
    u = np.exp(k) - 1                                   # S_T/F - 1
    pn = pw / mass[:, None]
    mu = (pn * u).sum(1)
    sd = np.sqrt((pn * (u - mu[:, None]) ** 2).sum(1))
    z = (u - mu[:, None]) / sd[:, None]
    cdf = np.cumsum(pn, axis=1)
    qs = {f"q{int(100 * a):02d}": np.array([np.interp(a, c, uu) for c, uu in zip(cdf, u)])
          for a in (0.01, 0.05, 0.50, 0.95, 0.99)}
    return dict(mass=mass, mean_err_pips=(pw * u).sum(1) * F * 1e4, sd_pct=100 * sd,
                skew=(pn * z ** 3).sum(1), exkurt=(pn * z ** 4).sum(1) - 3,
                **{q: 100 * v for q, v in qs.items()})


def n_modes(p, rel=0.02):
    """Local maxima of each density above rel x its peak (a crude bimodality count)."""
    pk = p.max(1, keepdims=True)
    mid = p[:, 1:-1]
    is_max = (mid > p[:, :-2]) & (mid >= p[:, 2:]) & (mid > rel * pk)
    return is_max.sum(1)
