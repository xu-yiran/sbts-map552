"""Kernel-based Schrödinger-bridge time-series generator (SBTS).

Vectorised NumPy implementation of the method of

    M. Hamdouche, P. Henry-Labordère, H. Pham,
    "Nonparametric generative modeling for time series via Schrödinger bridge",
    Journal of Machine Learning Research 27(58):1-23, 2026.

Equation numbers refer to that JMLR version. Two samplers are provided:

* :func:`generate`        Algorithm 1 of the paper: Nadaraya-Watson drift (4.1)
                          plugged into an Euler scheme with N^pi steps per interval.
* :func:`generate_exact`  our discretisation-free sampler. On [t_i, t_{i+1}] the
                          estimated SBTS is a mixture of Brownian bridges ending at
                          the training values X^m_{t_{i+1}}, so the value at t_{i+1}
                          can be drawn directly (report, Proposition 2).

Conventions (same as the official code, github.com/hamdouchm/SBTimeSeries)
-------------------------------------------------------------------------
data : array of shape (M, N+1) or (M, N+1, d).
       Column 0 is the common starting value x_0 (0 in the paper);
       columns 1..N are the observations X_{t_1}, ..., X_{t_N}.
dt   : spacing Delta t = t_{i+1} - t_i of the (uniform) observation grid.
       While the past has a neighbour, the exact law at the observation dates does not
       depend on it: it only enters through the Euler step dt / n_euler (report, sec. 5).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "log_kernel", "effective_sample_size", "history_logweights",
    "generate", "generate_exact", "SBTSResult",
]


# ----------------------------------------------------------------------------
# Kernels and weights
# ----------------------------------------------------------------------------
def _sqdist(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between the rows of a (P, d) and of B (M, d): (P, M)."""
    if a.shape[1] == 1:
        diff = a[:, 0][:, None] - B[:, 0][None, :]
        return diff * diff
    sq = np.sum(a * a, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :] - 2.0 * (a @ B.T)
    return np.maximum(sq, 0.0)


def _log_kernel_sq(sq: np.ndarray, h: float, kind: str) -> np.ndarray:
    """log K(u / h) for a scalar u, as a function of sq = u^2 (constants dropped)."""
    r2 = sq / (h * h)
    if kind == "gaussian":
        return -0.5 * r2
    if kind == "quartic":
        out = np.full(r2.shape, -np.inf)
        inside = r2 < 1.0
        out[inside] = 2.0 * np.log1p(-r2[inside])
        return out
    raise ValueError(f"unknown kernel {kind!r} (use 'quartic' or 'gaussian')")


def log_kernel(u: np.ndarray, h: float, kind: str = "quartic") -> np.ndarray:
    """Logarithm of the (unnormalised) kernel K(u / h); u has shape (..., d).

    kind = "quartic" (the JMLR paper and the official code):
        K(v) = (1 - v^2)^2 if |v| < 1, else 0        -> compact support
    kind = "gaussian":
        K(v) = exp(-v^2 / 2)
    For d > 1 the kernel is the product of the one-dimensional kernels over the
    coordinates, as in the official code. Constants are dropped: they cancel in
    the Nadaraya-Watson ratio (4.1).
    """
    return _log_kernel_sq(np.square(u), h, kind).sum(axis=-1)


def _pair_logk(a: np.ndarray, B: np.ndarray, h: float, kind: str) -> np.ndarray:
    """log K_h(a_p - B_m) for all pairs of rows of a (P, d) and B (M, d): (P, M)."""
    out = np.zeros((a.shape[0], B.shape[0]))
    for c in range(a.shape[1]):
        diff = a[:, c][:, None] - B[:, c][None, :]
        out += _log_kernel_sq(diff * diff, h, kind)
    return out


def effective_sample_size(logw: np.ndarray) -> np.ndarray:
    """ESS = (sum w)^2 / sum w^2 for each row of log-weights (0 if all weights vanish).

    ESS ~ M: the weights are spread over many training paths;
    ESS ~ 1: the generator follows a single training path.
    """
    mx = np.max(logw, axis=-1, keepdims=True)
    finite = np.isfinite(mx[..., 0])
    ess = np.zeros(logw.shape[:-1])
    w = np.exp(logw[finite] - mx[finite])
    ess[finite] = w.sum(axis=-1) ** 2 / np.sum(w * w, axis=-1)
    return ess


def history_logweights(past, X, i: int, h: float, kernel: str = "quartic", window=None):
    """log prod_j K_h(x_j - X^m_{t_j}) over the conditioning dates ending at t_i.

    past   : (P, >= i+1, d) values x_0..x_i of the paths being generated (or scored)
    X      : (M, N+1, d) training paths
    window : None -> j = 1..i (whole past, the product kernel of (4.1));
             K    -> j = max(1, i-K+1)..i (Markov approximation of order K, Remark 3.4).
    Returns an array (P, M). For i = 0 all weights are equal.
    """
    logw = np.zeros((past.shape[0], X.shape[0]))
    j0 = 1 if window is None else max(1, i - window + 1)
    for j in range(j0, i + 1):
        logw += _pair_logk(past[:, j], X[:, j], h, kernel)
    return logw


# ----------------------------------------------------------------------------
# Common plumbing
# ----------------------------------------------------------------------------
@dataclass
class SBTSResult:
    """Output of :func:`generate` and :func:`generate_exact`."""

    paths: np.ndarray  # (P, N+1) or (P, N+1, d); column 0 is x_0
    ess: np.ndarray  # (P, N): effective number of training paths used on [t_i, t_{i+1})
    empty: np.ndarray  # (P, N): True where every kernel weight was 0 on [t_i, t_{i+1})
    indices: np.ndarray | None = None  # exact sampler: training path copied at t_{i+1} (-1 if none)
    fine: np.ndarray | None = None  # Euler grid (P, N*n_euler+1[, d]) if keep_fine=True
    params: dict = field(default_factory=dict)


def _as_3d(data) -> np.ndarray:
    X = np.asarray(data, dtype=float)
    if X.ndim == 2:
        X = X[:, :, None]
    if X.ndim != 3:
        raise ValueError("data must have shape (M, N+1) or (M, N+1, d)")
    if not np.allclose(X[:, 0], X[0, 0]):
        raise ValueError("all training paths must start from the same value (column 0)")
    return X


def _check(window, empty):
    if window is not None and window < 1:
        raise ValueError("window must be None or a positive integer")
    if empty not in ("zero_drift", "gaussian"):
        raise ValueError("empty must be 'zero_drift' or 'gaussian'")


def _weights_at(paths, X, i, h, kernel, window, empty, log_hist):
    """History log-weights at date t_i, with the optional fallback for empty kernels.

    Returns (log-weights (P, M), mask of paths without neighbour, running product).
    """
    if i >= 1:
        if window is None:  # whole past: update the running product, O(P M) per interval
            log_hist = log_hist + _pair_logk(paths[:, i], X[:, i], h, kernel)
        else:
            log_hist = history_logweights(paths, X, i, h, kernel, window)
    lh = log_hist
    none = ~np.isfinite(lh).any(axis=1)  # possible with the compact quartic kernel
    if none.any() and empty == "gaussian":
        lh = lh.copy()
        lh[none] = history_logweights(paths[none], X, i, h, "gaussian", window)
    return lh, none, log_hist


# ----------------------------------------------------------------------------
# Algorithm 1: kernel drift + Euler scheme
# ----------------------------------------------------------------------------
def _euler_batch(X, P, dt, h, n_euler, kernel, window, anchor, empty, rng, keep_fine):
    M, n_obs, d = X.shape
    N = n_obs - 1
    ds = dt / n_euler  # Euler step inside [t_i, t_{i+1})
    paths = np.empty((P, N + 1, d))
    paths[:, 0] = X[0, 0]
    ess = np.zeros((P, N))
    emp = np.zeros((P, N), dtype=bool)
    fine = None
    if keep_fine:
        fine = np.empty((P, N * n_euler + 1, d))
        fine[:, 0] = X[0, 0]

    log_hist = np.zeros((P, M))  # i = 0: equal weights (constants cancel)
    for i in range(N):
        x_i = paths[:, i]  # (P, d) generated value at t_i

        # (a) history weights prod_j K_h(x_j - X^m_{t_j}), computed once per interval
        lh, none, log_hist = _weights_at(paths, X, i, h, kernel, window, empty, log_hist)
        emp[:, i] = none
        ess[:, i] = effective_sample_size(lh)

        # (b) constant part of log F_i: + |X^m_{t_{i+1}} - anchor|^2 / (2 dt)
        Xn = X[:, i + 1, :]  # (M, d) next values of the training paths
        if anchor == "generated":  # (3.6) and the official code: anchor = generated x_i
            base = lh + _sqdist(x_i, Xn) / (2.0 * dt)
        elif anchor == "data":  # (4.1) as printed: anchor = X^m_{t_i}
            base = lh + (np.sum((Xn - X[:, i, :]) ** 2, axis=-1) / (2.0 * dt))[None, :]
        else:
            raise ValueError("anchor must be 'generated' or 'data'")

        # (c) Euler scheme on [t_i, t_{i+1}) with the Nadaraya-Watson drift (4.1)
        y = x_i.copy()
        with np.errstate(invalid="ignore", divide="ignore"):
            for k in range(n_euler):
                tau = dt - k * ds  # t_{i+1} - t > 0
                w = _sqdist(y, Xn)
                w *= -0.5 / tau
                w += base  # log-weights log(K-product * F_i)
                mx = w.max(axis=1, keepdims=True)
                mx[~np.isfinite(mx)] = 0.0  # rows without neighbour: keep -inf everywhere
                w -= mx  # log-sum-exp trick: no 0/0 when tau -> 0
                np.exp(w, out=w)
                sw = w.sum(axis=1, keepdims=True)
                ok = sw[:, 0] > 0.0
                mean_next = np.where(ok[:, None], (w @ Xn) / np.where(ok[:, None], sw, 1.0), y)
                drift = (mean_next - y) / tau  # 0 for rows without neighbour (= official code)
                y = y + drift * ds + np.sqrt(ds) * rng.standard_normal(y.shape)
                if keep_fine:
                    fine[:, i * n_euler + k + 1] = y
        paths[:, i + 1] = y
    return paths, ess, emp, fine


def generate(
    data,
    n_paths: int,
    dt: float,
    h: float,
    n_euler: int = 100,
    kernel: str = "quartic",
    window: int | None = None,
    anchor: str = "generated",
    empty: str = "zero_drift",
    batch_size: int = 500,
    seed: int | None = None,
    keep_fine: bool = False,
) -> SBTSResult:
    """Simulate SBTS paths with Algorithm 1: kernel drift (4.1) + Euler scheme.

    Parameters
    ----------
    data : (M, N+1) or (M, N+1, d) training paths, column 0 = common start x_0.
    n_paths : number of paths to generate (P).
    dt : observation spacing Delta t.
    h : kernel bandwidth.
    n_euler : Euler steps per interval (N^pi in the paper, 100 there).
    kernel : "quartic" (paper) or "gaussian".
    window : None = condition on the whole past (paper); K = only the last K values.
    anchor : "generated" ((3.6) and the official code) or "data" ((4.1) as printed).
    empty : what to do when all kernel weights of a path vanish:
            "zero_drift" (official code: the path then moves like a Brownian motion)
            or "gaussian" (recompute that path's weights with a Gaussian kernel).
    batch_size : number of paths simulated together (memory ~ batch_size * M floats).
    seed : random seed (int) for reproducibility.
    keep_fine : also return the whole Euler grid (use only for a few paths).
    """
    X = _as_3d(data)
    _check(window, empty)
    M, n_obs, d = X.shape
    N = n_obs - 1
    rng = np.random.default_rng(seed)
    paths = np.empty((n_paths, N + 1, d))
    ess = np.empty((n_paths, N))
    emp = np.empty((n_paths, N), dtype=bool)
    fine = np.empty((n_paths, N * n_euler + 1, d)) if keep_fine else None
    for start in range(0, n_paths, batch_size):
        stop = min(start + batch_size, n_paths)
        p, e, m, f = _euler_batch(
            X, stop - start, dt, h, n_euler, kernel, window, anchor, empty, rng, keep_fine
        )
        paths[start:stop], ess[start:stop], emp[start:stop] = p, e, m
        if keep_fine:
            fine[start:stop] = f
    if np.asarray(data).ndim == 2:  # give back the shape we were given
        paths = paths[..., 0]
        fine = None if fine is None else fine[..., 0]
    params = dict(
        sampler="euler", n_paths=n_paths, dt=dt, h=h, n_euler=n_euler, kernel=kernel,
        window=window, anchor=anchor, empty=empty, seed=seed, M=M, N=N, d=d,
    )
    return SBTSResult(paths=paths, ess=ess, empty=emp, fine=fine, params=params)


# ----------------------------------------------------------------------------
# Exact sampler at the observation dates (Brownian-bridge mixture)
# ----------------------------------------------------------------------------
def generate_exact(
    data,
    n_paths: int,
    h: float,
    dt: float | None = None,
    kernel: str = "quartic",
    window: int | None = None,
    empty: str = "zero_drift",
    noise_std: float = 0.0,
    batch_size: int = 1000,
    seed: int | None = None,
) -> SBTSResult:
    """Sample the estimated SBTS at t_1..t_N without time discretisation.

    With the drift (4.1) anchored at the generated value (as in (3.6) and in the
    official code), the diffusion on [t_i, t_{i+1}] is a mixture of Brownian
    bridges from x_i to the training values X^m_{t_{i+1}}, with mixing weights

        p_m = prod_j K_h(x_j - X^m_{t_j}) / sum_m' prod_j K_h(x_j - X^m'_{t_j}).

    Hence x_{i+1} = X^m_{t_{i+1}} with probability p_m: a kernel-weighted
    conditional resampling of the training set. Cost O(P M N) instead of
    O(P M N N^pi), and no Euler error.

    dt        : only needed when empty == "zero_drift": a path without neighbour
                then makes a Brownian step of variance dt, as Algorithm 1 does.
    noise_std : optional Gaussian jitter added to every generated value (0 = none).
    The result's `indices` (P, N) give the training path copied at each date.
    """
    X = _as_3d(data)
    _check(window, empty)
    M, n_obs, d = X.shape
    N = n_obs - 1
    rng = np.random.default_rng(seed)
    paths = np.empty((n_paths, N + 1, d))
    ess = np.empty((n_paths, N))
    emp = np.empty((n_paths, N), dtype=bool)
    idx = np.empty((n_paths, N), dtype=np.int64)
    for start in range(0, n_paths, batch_size):
        P = min(start + batch_size, n_paths) - start
        sl = slice(start, start + P)
        pb = np.empty((P, N + 1, d))
        pb[:, 0] = X[0, 0]
        log_hist = np.zeros((P, M))
        for i in range(N):
            lh, none, log_hist = _weights_at(pb, X, i, h, kernel, window, empty, log_hist)
            emp[sl, i] = none
            ess[sl, i] = effective_sample_size(lh)
            mx = lh.max(axis=1, keepdims=True)
            ok = np.isfinite(mx[:, 0])
            k = np.full(P, -1, dtype=np.int64)
            if ok.any():
                cdf = np.cumsum(np.exp(lh[ok] - mx[ok]), axis=1)
                u = rng.random(int(ok.sum())) * cdf[:, -1]
                k[ok] = np.minimum((cdf < u[:, None]).sum(axis=1), M - 1)
                pb[ok, i + 1] = X[k[ok], i + 1]
            if (~ok).any():  # no neighbour: Brownian step, as Algorithm 1 with zero drift
                if dt is None:
                    raise ValueError("dt is required when a path has no neighbour (empty='zero_drift')")
                n_bad = int((~ok).sum())
                pb[~ok, i + 1] = pb[~ok, i] + np.sqrt(dt) * rng.standard_normal((n_bad, d))
            if noise_std > 0.0:
                pb[:, i + 1] += noise_std * rng.standard_normal((P, d))
            idx[sl, i] = k
        paths[sl] = pb
    if np.asarray(data).ndim == 2:
        paths = paths[..., 0]
    params = dict(
        sampler="exact", n_paths=n_paths, dt=dt, h=h, kernel=kernel, window=window,
        empty=empty, noise_std=noise_std, seed=seed, M=M, N=N, d=d,
    )
    return SBTSResult(paths=paths, ess=ess, empty=emp, indices=idx, params=params)
