"""Sanity tests (about 20 s). Run with:  python tests/test_sbts.py   (or pytest -q)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.special import polygamma  # noqa: E402

from sbts import generate, generate_exact  # noqa: E402
from sbts.core import effective_sample_size, log_kernel  # noqa: E402
from sbts.data import ar_toy, brownian, fbm, fbm_conditionals, garch_paper, gbm, heston_paths  # noqa: E402
from sbts.hedging import DeepHedger, bs_call_price, bs_hedge_pnl  # noqa: E402
from sbts.metrics import crps_gaussian, crps_weighted, ks_pvalues, switch_rate  # noqa: E402
from sbts.selection import score_grid  # noqa: E402

DT = 7 / 252


def test_kernels():
    u = np.array([[0.0], [0.03], [0.05], [0.2]])
    assert np.allclose(np.exp(log_kernel(u, 0.05, "quartic")), [1.0, (1 - 0.36) ** 2, 0.0, 0.0])
    assert np.allclose(log_kernel(u, 0.05, "gaussian"), -0.5 * (u[:, 0] / 0.05) ** 2)
    assert np.allclose(effective_sample_size(np.log(np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1e-300, 1e-300, 1e-300]]))), [4.0, 1.0])


def test_shapes_and_seed():
    X = ar_toy(200, rng=0)
    a = generate(X, 50, dt=DT, h=0.05, n_euler=20, seed=1)
    b = generate(X, 50, dt=DT, h=0.05, n_euler=20, seed=1)
    assert a.paths.shape == (50, 4) and a.ess.shape == (50, 3)
    assert np.array_equal(a.paths, b.paths)  # same seed, same paths
    X3 = np.repeat(X[:, :, None], 2, axis=2)
    assert generate(X3, 10, dt=DT, h=0.05, n_euler=10, seed=1).paths.shape == (10, 4, 2)
    e = generate_exact(X, 50, h=0.05, seed=1)
    assert e.paths.shape == (50, 4) and e.indices.shape == (50, 3)


def test_exact_sampler_copies_training_values():
    X = ar_toy(300, rng=0)
    e = generate_exact(X, 200, h=0.05, dt=DT, seed=2)
    rows = np.arange(200)
    for i in range(3):
        assert np.array_equal(e.paths[:, i + 1], X[e.indices[:, i], i + 1])
    assert 0.0 <= switch_rate(e.indices) <= 1.0 and rows.size == 200


def test_bridge_mixture():
    """Proposition 2: on one interval, Algorithm 1 ends on a training value chosen uniformly."""
    X = np.zeros((5, 2))
    X[:, 1] = [-0.4, -0.2, 0.0, 0.2, 0.4]
    G = generate(X, 4000, dt=DT, h=0.05, n_euler=100, seed=3).paths[:, 1]
    nearest = np.abs(G[:, None] - X[None, :, 1]).argmin(axis=1)
    freq = np.bincount(nearest, minlength=5) / len(G)
    assert np.all(np.abs(freq - 0.2) < 0.03)
    resid = G - X[nearest, 1]
    assert abs(resid.std() / np.sqrt(DT / 100) - 1.0) < 0.05  # Euler noise sqrt(dt / n_euler)


def test_euler_matches_exact_in_law():
    X = ar_toy(1000, rng=1)
    a = generate(X, 1000, dt=DT, h=0.05, seed=2).paths
    b = generate_exact(X, 1000, h=0.05, dt=DT, seed=3).paths
    assert ks_pvalues(a, b).min() > 0.01


def test_brownian_data_gives_brownian_variance():
    B = brownian(2000, 6, DT, rng=5)
    G = generate(B, 2000, dt=DT, h=0.05, kernel="gaussian", n_euler=50, seed=6).paths
    t = DT * np.arange(1, 7)
    assert np.all(np.abs(G[:, 1:].var(axis=0) / t - 1.0) < 0.15)


def test_euler_variance_formula():
    """Proposition 3: Euler variance for a Gaussian target, delta c^2 (psi1(c) - psi1(c + n))."""
    g = np.random.default_rng(0)
    s, dt, n = 0.2 / np.sqrt(252), 2 / 252, 50
    X = np.zeros((500, 2))
    X[:, 1] = s * g.standard_normal(500)
    X[:, 1] -= X[:, 1].mean()
    s2 = X[:, 1].var()
    G = generate(X, 6000, dt=dt, h=0.05, n_euler=n, seed=1, batch_size=2000).paths[:, 1]
    delta, v = dt / n, 1.0 / (1.0 / s2 - 1.0 / dt)
    c = v / delta
    theory = delta * c * c * (polygamma(1, c) - polygamma(1, c + n))
    assert abs(G.var() / theory - 1.0) < 0.08
    assert theory / s2 > 1.4  # here delta = s^2: the inflation is large


def test_crps():
    g = np.random.default_rng(0)
    v = g.standard_normal(20000)
    y = np.array([-1.0, 0.0, 0.7])
    assert np.allclose(crps_weighted(v, np.ones((3, v.size)), y), crps_gaussian(y, 0.0, 1.0), atol=0.01)
    assert np.allclose(crps_weighted(np.array([0.0, 2.0]), np.array([[1.0, 1.0]]), np.array([1.0])), 0.5)


def test_score_grid_and_models():
    X, V = garch_paper(300, N=12, rng=1), garch_paper(60, N=12, rng=2)
    df = score_grid(X, V, hs=[0.2, 0.8], windows=[1, None], dt=DT)
    assert len(df) == 4 and df["crps"].between(0.05, 0.5).all()
    coefs, stds = fbm_conditionals(10, 0.1)
    F = fbm(20000, 10, 0.1, rng=3)
    resid = F[:, 6] - F[:, 1:6] @ coefs[5]  # B_{t_6} given B_{t_1..t_5}
    assert abs(resid.std() / stds[5] - 1.0) < 0.03
    S = heston_paths(20000, 20, rng=4)
    assert abs(S[:, -1].mean() - 1.0) < 0.01  # martingale (mu = 0)
    r = np.diff(np.log(S), axis=1)
    assert abs(r.var() * 252 / 0.04 - 1.0) < 0.1  # stationary variance theta


def test_deep_hedger_gradient_and_fit():
    S = gbm(64, 10, 10 / 252, 0.2, rng=0)
    dh = DeepHedger(seed=1)
    dh.premium = 0.01
    loss, gW, gb, gp = dh.loss_and_grad(S)
    eps = 1e-6
    for arr, grad in [(dh.W[0], gW[0]), (dh.W[2], gW[2]), (dh.b[1], gb[1])]:  # finite differences
        idx = (0,) * arr.ndim
        arr[idx] += eps
        up = dh.loss_and_grad(S)[0]
        arr[idx] -= 2 * eps
        down = dh.loss_and_grad(S)[0]
        arr[idx] += eps
        assert abs((up - down) / (2 * eps) - grad[idx]) < 1e-6 * max(1.0, abs(grad[idx]) * 1e3)
    dh.premium += eps
    up = dh.loss_and_grad(S)[0]
    dh.premium -= 2 * eps
    down = dh.loss_and_grad(S)[0]
    assert abs((up - down) / (2 * eps) - gp) < 1e-6
    T, sig = 30 / 252, 0.2
    tr, te = gbm(6000, 30, T, sig, rng=1), gbm(6000, 30, T, sig, rng=2)
    dh = DeepHedger(seed=0)
    dh.fit(tr, epochs=12, seed=0)
    assert abs(dh.premium / float(bs_call_price(1.0, 1.0, T, sig)) - 1.0) < 0.05
    assert dh.pnl(te).std() < 1.5 * bs_hedge_pnl(te, sig, T).std()


if __name__ == "__main__":
    import time

    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t0:.1f} s)")
    print("all tests passed")
