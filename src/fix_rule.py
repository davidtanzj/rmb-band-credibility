"""Moving-fix rule for Step 7 (T19): how the fix follows spot over an option's life.

ln X_{t+h} - ln X_t = mu + beta (ln S_{t+h} - ln S_t) + eps,   eps ~ N(0, sig^2),
estimated by OLS on overlapping h-day changes over the trailing 250 trading days, using
only changes that had finished by day t (no look-ahead) and only post-reform data (from
2015-08-11, when the fix began to follow the close). At least 60 changes are needed, so
1M estimates start in November 2015 and 1Y ones in late 2016. beta is clipped to [0, 0.95]
so the barrier stays finite; the clip binds mainly in 2016.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REFORM = "2015-08-11"
H = {"1M": 21, "2M": 42, "3M": 63, "6M": 126, "9M": 189, "1Y": 250}
WIN = 250


def rolling_rule(fix: pd.Series, spot: pd.Series, h: int, win: int = WIN) -> pd.DataFrame:
    x = pd.concat([np.log(fix), np.log(spot)], axis=1, keys=["x", "s"]).dropna()
    x = x[x.index >= REFORM]
    dy, dx = x.x.shift(-h) - x.x, x.s.shift(-h) - x.s
    # the change from s to s+h is known on day s+h: index it there
    dy, dx = dy.shift(h), dx.shift(h)
    r = pd.concat([dy, dx], axis=1, keys=["y", "x"])
    c = r.rolling(win, min_periods=60)
    beta = c.cov().xs("x", level=1)["y"] / c.var()["x"]
    mu = c.mean()["y"] - beta * c.mean()["x"]
    vy, vx = c.var()["y"], c.var()["x"]
    sig = np.sqrt(np.clip(vy - beta ** 2 * vx, 0, None))
    out = pd.DataFrame({"beta_raw": beta, "mu": mu, "sig": sig})
    out["beta"] = out.beta_raw.clip(0, 0.95)
    return out
