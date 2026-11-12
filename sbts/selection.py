"""Choice of the bandwidth h and of the Markov order K on held-out paths.

For a held-out path with true past x_1..x_i, the estimated SBTS predicts
X_{t_{i+1}} with the explicit law (report, Proposition 2)

    sum_m p_m delta_{X^m_{t_{i+1}}},   p_m proportional to prod_j K_h(x_j - X^m_{t_j}),

so the predictive laws can be scored without any simulation:

* ``crps``     : mean CRPS over held-out paths and dates (our criterion; it scores
                 the whole conditional law at every date);
* ``mse_last`` : squared error of the predictive mean of the last value, i.e. the
                 criterion of section 5 of the paper in the limit L -> infinity.

When a path has no neighbour (compact kernel), Algorithm 1 uses a zero drift, so
the predictive law is N(x_i, dt): that law is the one scored.
"""
from __future__ import annotations

import numpy as np

from .core import _pair_logk, effective_sample_size
from .metrics import crps_gaussian, crps_weighted

__all__ = ["score_grid"]


def score_grid(train, valid, hs, windows, dt: float, kernel: str = "quartic", by_date: bool = False):
    """Score every pair (h, K) of the grid on the held-out paths `valid`.

    train, valid : (M, N+1) and (Q, N+1) scalar paths with the same start.
    hs           : iterable of bandwidths.
    windows      : iterable of Markov orders K (int) and/or None (whole past).
    dt           : observation spacing (used only for paths without neighbour).
    Returns a DataFrame with one row per (h, K): crps, mse_last, mse_all, the
    share of empty kernels and the mean effective sample size, for the dates
    i = 1..N-1 (prediction of X_{t_{i+1}} from at least one observed value).
    With by_date=True also returns {(h, K): per-date mean CRPS (N-1,)}.
    """
    import pandas as pd

    X = np.asarray(train, dtype=float)
    Y = np.asarray(valid, dtype=float)
    Q, n_obs = Y.shape
    N = n_obs - 1
    rows, detail = [], {}
    for h in hs:
        # log K_h(y_j - X^m_{t_j}) for every held-out path, training path and date j = 1..N-1
        logk = [_pair_logk(Y[:, j, None], X[:, j, None], h, kernel) for j in range(1, N)]
        for K in windows:
            crps = np.empty((Q, N - 1))
            err2 = np.empty((Q, N - 1))
            empty = np.zeros((Q, N - 1), dtype=bool)
            ess = np.empty((Q, N - 1))
            running = np.zeros((Q, X.shape[0]))
            for i in range(1, N):
                if K is None:
                    running = running + logk[i - 1]
                    logw = running
                else:
                    logw = sum(logk[j - 1] for j in range(max(1, i - K + 1), i + 1))
                ess[:, i - 1] = effective_sample_size(logw)
                mx = logw.max(axis=1, keepdims=True)
                ok = np.isfinite(mx[:, 0])
                target = Y[:, i + 1]
                if ok.any():
                    W = np.exp(logw[ok] - mx[ok])
                    crps[ok, i - 1] = crps_weighted(X[:, i + 1], W, target[ok])
                    mean = (W @ X[:, i + 1]) / W.sum(axis=1)
                    err2[ok, i - 1] = (mean - target[ok]) ** 2
                if (~ok).any():  # no neighbour: Brownian step N(x_i, dt)
                    empty[~ok, i - 1] = True
                    crps[~ok, i - 1] = crps_gaussian(target[~ok], Y[~ok, i], np.sqrt(dt))
                    err2[~ok, i - 1] = (Y[~ok, i] - target[~ok]) ** 2
            rows.append(dict(
                h=h, K=K, crps=crps.mean(), mse_last=err2[:, -1].mean(), mse_all=err2.mean(),
                empty=empty.mean(), ess=ess.mean(),
            ))
            detail[(h, K)] = crps.mean(axis=0)
    df = pd.DataFrame(rows)
    return (df, detail) if by_date else df
