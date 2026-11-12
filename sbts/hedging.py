"""Deep hedging in plain NumPy (section 5.6 of the paper) and Black-Scholes benchmarks.

Quadratic hedging of a call g(S_T) = (S_T - K)^+ on prices normalised so that
S_{t_0} = 1, with daily rebalancing and zero interest rate:

    min_{p, theta}  E[ PnL^2 ],
    PnL = p + sum_i Delta_theta(t_i, S_{t_i}) (S_{t_{i+1}} - S_{t_i}) - g(S_T).

Delta_theta is a small fully connected network (3 hidden layers of 8 units, SiLU
activation, as in the official TensorFlow code deepHedging/DeepHedging.py) and
the premium p is trained with it. The network is tiny, so the forward pass, the
back-propagation and Adam are written by hand: no deep-learning library is
needed and every line can be checked (tests/test_sbts.py compares the gradient
with finite differences).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

__all__ = ["bs_call_price", "bs_call_delta", "bs_hedge_pnl", "DeepHedger"]


# ----------------------------------------------------------------------------
# Black-Scholes benchmarks
# ----------------------------------------------------------------------------
def bs_call_price(S, K, tau, sigma):
    """Black-Scholes call price with zero rate (tau = time to maturity in years)."""
    S, tau = np.asarray(S, float), np.asarray(tau, float)
    st = sigma * np.sqrt(np.maximum(tau, 1e-16))
    d1 = np.log(S / K) / st + 0.5 * st
    return S * norm.cdf(d1) - K * norm.cdf(d1 - st)


def bs_call_delta(S, K, tau, sigma):
    """Black-Scholes call delta N(d1) with zero rate."""
    S, tau = np.asarray(S, float), np.asarray(tau, float)
    st = sigma * np.sqrt(np.maximum(tau, 1e-16))
    return norm.cdf(np.log(S / K) / st + 0.5 * st)


def bs_hedge_pnl(S, sigma, T, K: float = 1.0):
    """PnL of the Black-Scholes delta hedge rebalanced at the dates of S (n, N+1).

    The premium is the Black-Scholes price with volatility sigma; T is the maturity.
    """
    S = np.asarray(S, float)
    N = S.shape[1] - 1
    tau = T - np.arange(N) * T / N
    delta = bs_call_delta(S[:, :-1], K, tau[None, :], sigma)
    premium = float(bs_call_price(1.0, K, T, sigma))
    return premium + np.sum(delta * np.diff(S, axis=1), axis=1) - np.maximum(S[:, -1] - K, 0.0)


# ----------------------------------------------------------------------------
# Deep hedging
# ----------------------------------------------------------------------------
class DeepHedger:
    """Hedge ratio Delta_theta(t_i, S_{t_i}) given by a small MLP, plus a trainable premium.

    Inputs of the network: (2 t_i / T - 1, (S_{t_i} / K - 1) / scale).
    """

    def __init__(self, hidden=(8, 8, 8), strike: float = 1.0, scale: float = 0.1, seed: int = 0):
        rng = np.random.default_rng(seed)
        sizes = [2, *hidden, 1]
        self.W = [rng.normal(0.0, np.sqrt(2.0 / (a + b)), size=(a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.b[-1][:] = 0.5  # start from Delta = 1/2, the at-the-money delta
        self.premium = 0.0
        self.strike, self.scale = strike, scale

    # -- network -------------------------------------------------------------
    def _features(self, S):
        n, N = S.shape[0], S.shape[1] - 1
        F = np.empty((n, N, 2))
        F[..., 0] = 2.0 * np.arange(N) / N - 1.0
        F[..., 1] = (S[:, :-1] / self.strike - 1.0) / self.scale
        return F.reshape(n * N, 2)

    def _forward(self, F):
        """Returns the output (rows,) and what back-propagation needs."""
        a, cache = F, []
        for W, b in zip(self.W[:-1], self.b[:-1]):
            z = a @ W + b
            s = 1.0 / (1.0 + np.exp(-z))
            cache.append((a, z, s))
            a = z * s  # SiLU (swish) activation
        return (a @ self.W[-1] + self.b[-1])[:, 0], cache, a

    def deltas(self, S):
        """Positions Delta(t_i, S_{t_i}), shape (n, N)."""
        S = np.asarray(S, float)
        return self._forward(self._features(S))[0].reshape(S.shape[0], S.shape[1] - 1)

    def pnl(self, S):
        """Terminal PnL of the hedged short call for each path of S (n, N+1)."""
        S = np.asarray(S, float)
        gains = np.sum(self.deltas(S) * np.diff(S, axis=1), axis=1)
        return self.premium + gains - np.maximum(S[:, -1] - self.strike, 0.0)

    # -- training ------------------------------------------------------------
    def loss_and_grad(self, S):
        """Mean squared PnL on the batch S and its gradient w.r.t. (W, b, premium)."""
        n = S.shape[0]
        dS = np.diff(S, axis=1)
        out, cache, a_last = self._forward(self._features(S))
        pnl = self.premium + np.sum(out.reshape(n, -1) * dS, axis=1) - np.maximum(S[:, -1] - self.strike, 0.0)
        g_pnl = 2.0 * pnl / n
        g = (g_pnl[:, None] * dS).reshape(-1, 1)  # d loss / d network output
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        gW[-1], gb[-1] = a_last.T @ g, g.sum(axis=0)
        g = g @ self.W[-1].T
        for l in range(len(cache) - 1, -1, -1):
            a_prev, z, s = cache[l]
            g = g * (s * (1.0 + z * (1.0 - s)))  # derivative of SiLU
            gW[l], gb[l] = a_prev.T @ g, g.sum(axis=0)
            g = g @ self.W[l].T
        return float(np.mean(pnl**2)), gW, gb, float(g_pnl.sum())

    def _get(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b], self.premium

    def _set(self, state):
        self.W, self.b, self.premium = [w.copy() for w in state[0]], [b.copy() for b in state[1]], state[2]

    def fit(self, S_train, S_val=None, epochs: int = 40, batch: int = 256,
            lr: float = 1e-2, lr_final: float = 1e-3, seed: int = 0):
        """Adam on mini-batches; keeps the weights with the smallest validation loss.

        S_val defaults to S_train. The learning rate decays geometrically from lr
        to lr_final. Returns the list of (epoch, validation loss).
        """
        S_train = np.asarray(S_train, float)
        S_val = S_train if S_val is None else np.asarray(S_val, float)
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params] + [0.0]
        v = [np.zeros_like(p) for p in params] + [0.0]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        best_loss, best_state, history = np.inf, self._get(), []
        for epoch in range(epochs):
            rate = lr * (lr_final / lr) ** (epoch / max(epochs - 1, 1))
            perm = rng.permutation(len(S_train))
            for s in range(0, len(perm), batch):
                _, gW, gb, gp = self.loss_and_grad(S_train[perm[s:s + batch]])
                grads = gW + gb + [gp]
                step += 1
                for j, gj in enumerate(grads):
                    m[j] = b1 * m[j] + (1 - b1) * gj
                    v[j] = b2 * v[j] + (1 - b2) * gj * gj
                    upd = rate * (m[j] / (1 - b1**step)) / (np.sqrt(v[j] / (1 - b2**step)) + eps)
                    if j < len(params):
                        params[j] -= upd  # in place: params[j] is self.W[l] or self.b[l]
                    else:
                        self.premium -= float(upd)
            val = float(np.mean(self.pnl(S_val) ** 2))
            history.append((epoch, val))
            if val < best_loss:
                best_loss, best_state = val, self._get()
        self._set(best_state)
        return history
