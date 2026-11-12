"""Synthetic data used in the project (every data set of the report is generated here).

Every simulator returns paths of shape (M, N+1) whose column 0 is the common
starting value, the convention of :mod:`sbts.core` and of the official code.
All randomness goes through an explicit ``rng`` (seed or numpy Generator).

* ar_toy, garch_paper, fbm : the toy models of sections 5.2, 5.4 and 5.5 of the
  paper, with the settings of the official notebook
  (github.com/hamdouchm/SBTimeSeries, notebook/SBTSNumericalExperiments.ipynb).
* brownian, gbm, heston_paths : models with a known answer, used for validation
  and as synthetic "markets" for the hedging experiment (replacing AAPL).
* windows_from_prices : sliding windows, as in section 5.6.
* load_close_csv, load_yahoo_close : optional real prices (not used in the report).
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "ar_toy", "garch_paper", "garch_cond_std", "fbm", "fbm_covariance", "fbm_conditionals",
    "brownian", "gbm", "heston_paths", "windows_from_prices",
    "load_close_csv", "load_yahoo_close",
]


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


# ----------------------------------------------------------------------------
# Toy models of the paper
# ----------------------------------------------------------------------------
def ar_toy(M: int, b=0.7, beta1=-1.0, beta2=-1.0, s1=0.1, s2=0.05, s3=0.05, rng=None):
    """Toy autoregressive model of section 5.2 (N = 3).

    X1 = b + e1,  X2 = beta1 X1 + e2,  X3 = beta2 X2 + sqrt(|X1|) + e3,  e_i ~ N(0, s_i^2).
    X3 depends on X1 directly: the series is not Markov.
    """
    g = _rng(rng)
    X = np.zeros((M, 4))
    X[:, 1] = b + s1 * g.standard_normal(M)
    X[:, 2] = beta1 * X[:, 1] + s2 * g.standard_normal(M)
    X[:, 3] = beta2 * X[:, 2] + np.sqrt(np.abs(X[:, 1])) + s3 * g.standard_normal(M)
    return X


def garch_paper(M: int, N: int = 60, a0=5.0, a1=0.4, a2=0.1, eps_std=0.1, burn_in=50, rng=None):
    """'GARCH' model of section 5.4 (strictly speaking an ARCH(2)).

    X_{i+1} = sigma_{i+1} eps_{i+1},  sigma^2_{i+1} = a0 + a1 X_i^2 + a2 X_{i-1}^2.
    The paper writes eps ~ N(0, 0.1); the official code uses standard deviation 0.1
    and a burn-in of 50 steps before recording, which is what we do.
    """
    g = _rng(rng)
    x_next = np.zeros(M)
    x_prev = np.zeros(M)
    out = np.zeros((M, N + 1))
    for t in range(N + burn_in):
        if t >= burn_in:
            out[:, t - burn_in + 1] = x_next
        sigma = np.sqrt(a0 + a1 * x_next**2 + a2 * x_prev**2)
        x_prev = x_next
        x_next = sigma * eps_std * g.standard_normal(M)
    return out


def garch_cond_std(x_i, x_im1, a0=5.0, a1=0.4, a2=0.1, eps_std=0.1):
    """True conditional standard deviation of X_{i+1} given (X_i, X_{i-1}); the mean is 0."""
    return eps_std * np.sqrt(a0 + a1 * np.square(x_i) + a2 * np.square(x_im1))


def fbm_covariance(N: int = 60, hurst: float = 0.1, T: float = 1.0):
    """Covariance of fractional Brownian motion at t_i = i T / N, i = 1..N."""
    t = np.arange(1, N + 1) * T / N
    tt, ss = np.meshgrid(t, t, indexing="ij")
    H2 = 2.0 * hurst
    return 0.5 * (tt**H2 + ss**H2 - np.abs(tt - ss) ** H2)


def fbm(M: int, N: int = 60, hurst: float = 0.1, T: float = 1.0, rng=None):
    """Fractional Brownian motion on the grid t_i = i T / N (exact, by Cholesky).

    Section 5.5 uses H = 0.1. (The official notebook uses the `fbm` package,
    method 'daviesharte'; both are exact samplers of the same Gaussian vector.)
    """
    g = _rng(rng)
    L = np.linalg.cholesky(fbm_covariance(N, hurst, T) + 1e-12 * np.eye(N))
    out = np.zeros((M, N + 1))
    out[:, 1:] = g.standard_normal((M, N)) @ L.T
    return out


def fbm_conditionals(N: int = 60, hurst: float = 0.1, T: float = 1.0):
    """True one-step conditional laws of fBM: B_{t_{i+1}} | B_{t_1..t_i} ~ N(a_i . x, s_i^2).

    Returns (coefs, stds): coefs[i] is the vector a_i (length i) and stds[i] = s_i,
    for i = 1..N-1 (index 0 is unused). Gaussian conditioning on the covariance.
    """
    C = fbm_covariance(N, hurst, T)
    coefs, stds = [None], [np.nan]
    for i in range(1, N):
        a = np.linalg.solve(C[:i, :i], C[:i, i])
        coefs.append(a)
        stds.append(float(np.sqrt(max(C[i, i] - C[:i, i] @ a, 0.0))))
    return coefs, np.array(stds)


# ----------------------------------------------------------------------------
# Models with a known answer
# ----------------------------------------------------------------------------
def brownian(M: int, N: int, dt: float, rng=None):
    """Brownian motion sampled every dt: then rho = 1 and the true SBTS drift is 0."""
    g = _rng(rng)
    out = np.zeros((M, N + 1))
    out[:, 1:] = np.cumsum(np.sqrt(dt) * g.standard_normal((M, N)), axis=1)
    return out


def gbm(M: int, N: int, T: float, sigma: float, mu: float = 0.0, s0: float = 1.0, rng=None):
    """Geometric Brownian motion prices (M, N+1), exact on a uniform grid of [0, T]."""
    g = _rng(rng)
    dt = T / N
    incr = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * g.standard_normal((M, N))
    out = np.zeros((M, N + 1))
    out[:, 1:] = np.cumsum(incr, axis=1)
    return s0 * np.exp(out)


def heston_paths(
    M: int, N: int, dt: float = 1.0 / 252.0, kappa: float = 4.0, theta: float = 0.04,
    xi: float = 0.5, rho: float = -0.7, mu: float = 0.0, v0=None, substeps: int = 8, rng=None,
):
    """Heston prices S (M, N+1) with S_0 = 1, observed every dt (one trading day).

        dS / S = mu dt + sqrt(v) dW1,   dv = kappa (theta - v) dt + xi sqrt(v) dW2,
        d<W1, W2> = rho dt.

    Scheme: full-truncation Euler with `substeps` sub-steps per observation.
    v0 : scalar or array (M,); None draws it from the stationary Gamma law of the
         variance (shape 2 kappa theta / xi^2, scale xi^2 / (2 kappa)).
    """
    g = _rng(rng)
    if v0 is None:
        v = g.gamma(2.0 * kappa * theta / xi**2, xi**2 / (2.0 * kappa), size=M)
    else:
        v = np.broadcast_to(np.asarray(v0, dtype=float), (M,)).copy()
    h = dt / substeps
    logS = np.zeros((M, N + 1))
    x = np.zeros(M)
    for i in range(N):
        for _ in range(substeps):
            z1 = g.standard_normal(M)
            z2 = rho * z1 + np.sqrt(1.0 - rho**2) * g.standard_normal(M)
            vp = np.maximum(v, 0.0)
            x += (mu - 0.5 * vp) * h + np.sqrt(vp * h) * z1
            v += kappa * (theta - vp) * h + xi * np.sqrt(vp * h) * z2
        logS[:, i + 1] = x
    return np.exp(logS)


# ----------------------------------------------------------------------------
# Windows and optional real data
# ----------------------------------------------------------------------------
def windows_from_prices(prices, N: int = 60):
    """Sliding windows of N+1 prices, as in section 5.6 and the official notebook.

    Returns
    -------
    S : (n, N+1) normalised price windows S_{t_i} / S_{t_0} (start at 1)
    R : (n, N+1) daily log-returns with R[:, 0] = 0: the series SBTS is trained on;
        prices are recovered by S = exp(cumsum(R)).
    Consecutive windows overlap: this relies on (local) stationarity (Remark 5.1).
    """
    p = np.asarray(prices, dtype=float).ravel()
    if len(p) <= N:
        raise ValueError("need more than N prices")
    S = np.lib.stride_tricks.sliding_window_view(p, N + 1)
    S = S / S[:, :1]
    R = np.zeros_like(S)
    R[:, 1:] = np.diff(np.log(S), axis=1)
    return S, R


def load_close_csv(path: str, column: str = "Close", date_column: str = "Date"):
    """Read a CSV with a date column and a price column (e.g. exported from Yahoo Finance)."""
    import pandas as pd

    df = pd.read_csv(path, parse_dates=[date_column]).set_index(date_column).sort_index()
    return df[column].dropna()


def load_yahoo_close(ticker: str = "AAPL", start: str = "2010-01-01", end: str = "2020-01-31"):
    """Adjusted daily close from Yahoo Finance (needs `pip install yfinance` and internet).

    Recent yfinance versions return MultiIndex columns and adjust prices by default
    (auto_adjust=True), so 'Close' is the adjusted close.
    """
    import pandas as pd
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or len(df) == 0:
        raise RuntimeError("empty download: check the ticker and the connection, or use load_close_csv()")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna()
