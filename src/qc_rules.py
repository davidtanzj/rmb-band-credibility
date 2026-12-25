"""Shared data rules for every step after Step 1 (see the methods log).

Rule 1 (tenors): 1W is excluded from smile and density work. 1M and 3M are the headline
tenors; 2M, 6M, 9M, and 1Y are context.

Rule 2 (isolated reversals): a value is dropped (set to missing) when
  * its day-on-day change has robust |z| > Z_JUMP,
  * the next day's change also has robust |z| > Z_JUMP with the opposite sign
    (the series jumps and comes straight back), and
  * no peer moved: the adjacent tenors of the same quote and market, and the same tenor
    in the other market, all have robust |z| < Z_PEER that day.
Each drop is logged. Robust z uses a centred 250-day rolling median and MAD of the
daily changes, so it adapts to calm and stressed periods.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ALL_TENORS = ["1W", "1M", "2M", "3M", "6M", "9M", "1Y"]
HEADLINE_TENORS = ["1M", "3M"]
CONTEXT_TENORS = ["2M", "6M", "9M", "1Y"]
SMILE_TENORS = HEADLINE_TENORS[:1] + ["2M"] + HEADLINE_TENORS[1:] + ["6M", "9M", "1Y"]  # 1W out
MARKETS = ["CNY", "CNH"]
QUOTES = ["ATM", "RR25", "BF25", "RR10", "BF10"]
Z_JUMP = 6.0
Z_PEER = 3.0


def robust_z(dx: pd.Series, window: int = 250) -> pd.Series:
    med = dx.rolling(window, min_periods=60, center=True).median()
    mad = (dx - med).abs().rolling(window, min_periods=60, center=True).median() * 1.4826
    return (dx - med) / mad.replace(0, np.nan)


def _families(panel: pd.DataFrame) -> list[tuple[str, dict[tuple[str, str], str]]]:
    """Groups of columns that are each other's peers: {(market, tenor): column}."""
    fams = []
    for q in QUOTES:
        fams.append((q, {(m, t): f"{m}_{t}_{q}" for m in MARKETS for t in ALL_TENORS}))
    fams.append(("FWD", {(m, t): f"{m}_FWD_{t}" for m in MARKETS for t in ALL_TENORS}))
    return [(n, {k: v for k, v in f.items() if v in panel.columns}) for n, f in fams]


def drop_isolated_reversals(panel: pd.DataFrame, day_mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply rule 2 on the days in day_mask. Returns (cleaned panel, drop log)."""
    clean = panel.copy()
    log = []
    days = panel.index[day_mask]
    for fam, cols in _families(panel):
        Z = {}
        for key, col in cols.items():
            s = panel.loc[days, col].dropna()
            Z[key] = robust_z(s.diff()).reindex(days)
        for (m, t), col in cols.items():
            z = Z[(m, t)]
            s = panel.loc[days, col]
            # next valid change: align on the non-missing observations of this series
            valid = s.dropna().index
            zv = z.reindex(valid)
            nzv = zv.shift(-1)
            jump = (zv.abs() > Z_JUMP) & (nzv.abs() > Z_JUMP) & (np.sign(zv) != np.sign(nzv))
            i = ALL_TENORS.index(t)
            other = "CNH" if m == "CNY" else "CNY"
            peers = [Z[(m, ALL_TENORS[j])] for j in (i - 1, i + 1)
                     if 0 <= j < len(ALL_TENORS) and (m, ALL_TENORS[j]) in Z]
            if (other, t) in Z:
                peers.append(Z[(other, t)])
            peer_max = pd.concat(peers, axis=1).abs().max(axis=1).reindex(valid).fillna(0)
            hit = jump & (peer_max < Z_PEER)
            for d in hit[hit].index:
                k = valid.get_loc(d)
                log.append({"date": d.date(), "column": col, "family": fam,
                            "prev": s.loc[valid[k - 1]] if k > 0 else np.nan,
                            "value_dropped": s.loc[d],
                            "next": s.loc[valid[k + 1]] if k + 1 < len(valid) else np.nan,
                            "z_change": round(float(zv.loc[d]), 1),
                            "z_next_change": round(float(nzv.loc[d]), 1),
                            "max_peer_z": round(float(peer_max.loc[d]), 1)})
                clean.loc[d, col] = np.nan
    return clean, pd.DataFrame(log)
