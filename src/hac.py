"""OLS with Newey-West (1987) HAC standard errors, in numpy (statsmodels is not installed)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ols_hac(y: pd.Series, X: pd.DataFrame, lags: int) -> pd.DataFrame:
    """y on X (a constant is added). Bartlett kernel with `lags` lags. Rows with NaN dropped."""
    d = pd.concat([y.rename("_y"), X], axis=1).dropna()
    Y = d["_y"].to_numpy()
    Z = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy()])
    n, k = Z.shape
    ZZi = np.linalg.inv(Z.T @ Z)
    b = ZZi @ Z.T @ Y
    u = Y - Z @ b
    g = Z * u[:, None]
    S = g.T @ g
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = g[l:].T @ g[:-l]
        S += w * (G + G.T)
    V = ZZi @ S @ ZZi * n / (n - k)
    se = np.sqrt(np.diag(V))
    out = pd.DataFrame({"coef": b, "se": se, "t": b / se}, index=["const"] + list(X.columns))
    out.attrs.update(n=n, r2=1 - u.var() / Y.var(), lags=lags)
    return out
