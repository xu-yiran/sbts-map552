"""Evaluation metrics of section 5.1 of the paper, plus the diagnostics added in the report.

Arrays of paths have shape (M, N+1) and column 0 is the common start.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "ks_pvalues", "marginal_table", "corr_diff", "quadratic_variation", "hurst_from_qv",
    "distance_to_closest_record", "switch_rate", "crps_weighted", "crps_gaussian",
]

SQRT_PI = np.sqrt(np.pi)


# ----------------------------------------------------------------------------
# Metrics of the paper
# ----------------------------------------------------------------------------
def ks_pvalues(a, b):
    """Two-sample Kolmogorov-Smirnov p-value at each date t_1..t_N."""
    a, b = np.asarray(a), np.asarray(b)
    return np.array([stats.ks_2samp(a[:, i], b[:, i]).pvalue for i in range(1, a.shape[1])])


def marginal_table(data, gen, q=(0.05, 0.95)):
    """KS p-value and quantiles at each date: the quantities of Table 1 of the paper.

    A high p-value means the test cannot tell the samples apart. It does not prove
    that the generator learned the law: a copy of the training set also passes.
    """
    import pandas as pd

    data, gen = np.asarray(data), np.asarray(gen)
    p = ks_pvalues(data, gen)
    rows = []
    for i in range(1, data.shape[1]):
        rows.append([p[i - 1], *np.quantile(data[:, i], q), *np.quantile(gen[:, i], q)])
    cols = ["KS p-value"] + [f"q{int(100 * a)} data" for a in q] + [f"q{int(100 * a)} SBTS" for a in q]
    return pd.DataFrame(rows, columns=cols, index=[f"X_t{i}" for i in range(1, data.shape[1])])


def corr_diff(data, gen):
    """Correlation matrix of the generated paths minus that of the data (dates t_1..t_N)."""
    return np.corrcoef(np.asarray(gen)[:, 1:].T) - np.corrcoef(np.asarray(data)[:, 1:].T)


def quadratic_variation(paths):
    """sum_{i=0}^{N-1} |X_{t_{i+1}} - X_{t_i}|^2 for each path (includes the step from x_0)."""
    return np.sum(np.diff(np.asarray(paths), axis=1) ** 2, axis=1)


def hurst_from_qv(paths, batch: int = 50):
    """Hurst estimate H = 1/2 - log(mean QV) / (2 log N) on batches of paths.

    Estimator of section 5.5, computed as in the official notebook (batches of
    50 paths); returns (mean, standard deviation) over the batches.
    Valid for paths on the grid t_i = i / N of [0, 1].
    """
    paths = np.asarray(paths)
    N = paths.shape[1] - 1
    qv = quadratic_variation(paths)
    n_batches = len(qv) // batch
    H = [0.5 - np.log(qv[b * batch:(b + 1) * batch].mean()) / (2 * np.log(N)) for b in range(n_batches)]
    return float(np.mean(H)), float(np.std(H))


# ----------------------------------------------------------------------------
# Memorisation diagnostics
# ----------------------------------------------------------------------------
def distance_to_closest_record(train, other, chunk: int = 256):
    """For each path of `other`, Euclidean distance to the nearest path of `train` (DCR).

    Memorisation check: compare DCR(train, generated) with DCR(train, fresh paths
    of the true model that were not used for training). Generated paths much closer
    to the training set than fresh ones means the generator copies. Column 0 is ignored.
    """
    A = np.asarray(train, dtype=float)[:, 1:].reshape(len(train), -1)
    B = np.asarray(other, dtype=float)[:, 1:].reshape(len(other), -1)
    a2 = np.sum(A * A, axis=1)
    out = np.empty(len(B))
    for s in range(0, len(B), chunk):
        b = B[s:s + chunk]
        d2 = np.sum(b * b, axis=1)[:, None] + a2[None, :] - 2.0 * b @ A.T
        out[s:s + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return out


def switch_rate(indices):
    """Fraction of steps at which the exact sampler changes training path.

    indices : (P, N) output of generate_exact (training path copied at each date, -1 if none).
    Returns the average over paths and dates i >= 1 of 1{m_i != m_{i-1}}:
    0 = each generated path is one training path, 1 = a new path at every date.
    """
    idx = np.asarray(indices)
    valid = (idx[:, 1:] >= 0) & (idx[:, :-1] >= 0)
    return float((idx[:, 1:] != idx[:, :-1])[valid].mean()) if valid.any() else float("nan")


# ----------------------------------------------------------------------------
# Proper scoring rule for the one-step predictive laws
# ----------------------------------------------------------------------------
def crps_weighted(values, weights, y):
    """CRPS of the weighted empirical laws sum_m w_qm delta_{values_m} against y_q.

        CRPS(F, y) = E|V - y| - E|V - V'| / 2,   V, V' ~ F independent.

    values : (M,) common support;  weights : (Q, M) non-negative, one row per
    forecast (rows are normalised here);  y : (Q,) observations.  Returns (Q,).
    The CRPS is a strictly proper score: on average it is minimised by the true law.
    """
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    v = values[order]
    W = np.asarray(weights, dtype=float)[:, order]
    W = W / W.sum(axis=1, keepdims=True)
    C = np.cumsum(W, axis=1)
    term1 = np.sum(W * np.abs(v[None, :] - np.asarray(y)[:, None]), axis=1)
    term2 = np.sum(W * v[None, :] * (2.0 * C - W - 1.0), axis=1)  # = E|V - V'| / 2
    return term1 - term2


def crps_gaussian(y, mean, std):
    """CRPS of N(mean, std^2) against y (closed form, Gneiting and Raftery 2007)."""
    z = (np.asarray(y) - mean) / std
    return std * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / SQRT_PI)
