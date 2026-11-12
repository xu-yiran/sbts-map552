"""Validation checks of the implementation and of Propositions 2 and 3 of the report.

(a) Brownian data: the generated variance must be t_i (the true SBTS drift is 0).
(b) Proposition 2: on one interval Algorithm 1 is a mixture of Brownian bridges; the
    end point is a training value chosen with the kernel weights, up to the Euler noise.
(c) The Euler sampler and the exact sampler agree in law (toy AR model).
(d) Proposition 3: Euler variance for a Gaussian target, delta c^2 (psi1(c) - psi1(c + N^pi)).

Outputs: tab_validation, tab_euler_bias, fig_validation, numbers/exp04_validation.tex
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import polygamma  # noqa: E402

from sbts import generate, generate_exact  # noqa: E402
from sbts.core import log_kernel  # noqa: E402
from sbts.data import ar_toy, brownian  # noqa: E402
from sbts.metrics import ks_pvalues  # noqa: E402
from sbts.utils import C_DATA, C_REF, C_SBTS, Numbers, fr, save_fig, save_table, setup  # noqa: E402

args = setup(__doc__)
nums = Numbers("exp04_validation")
DT = 7 / 252
rows = []

# ---- (a) Brownian data ---------------------------------------------------------------
B = brownian(2000, 6, DT, rng=5)
GB = generate(B, 2000, dt=DT, h=0.02, kernel="gaussian", n_euler=50, seed=6).paths
ratio = GB[:, 1:].var(axis=0) / (DT * np.arange(1, 7))
rows.append(["données browniennes : $\\mathrm{Var}(X_{t_i})/t_i$", "1", f"{fr(ratio.min(), 2)} à {fr(ratio.max(), 2)}"])
nums.add("VALbmMin", ratio.min(), 2)
nums.add("VALbmMax", ratio.max(), 2)

# ---- (b) Proposition 2: selection probabilities and Euler noise -------------------------
X4 = np.zeros((4, 3))
X4[:, 1] = [-0.03, -0.01, 0.01, 0.03]
X4[:, 2] = [-0.6, -0.2, 0.2, 0.6]
P4, NPI4 = (4000 if args.quick else 20000), 100
G4 = generate(X4, P4, dt=DT, h=0.05, n_euler=NPI4, seed=7, batch_size=5000).paths
w = np.exp(log_kernel(G4[:, 1, None, None] - X4[None, :, 1, None], 0.05))  # (P, 4) kernel weights at t_1
ok = w.sum(axis=1) > 0  # a few paths have no neighbour at t_1 (compact kernel): left out
predicted = (w[ok] / w[ok].sum(axis=1, keepdims=True)).mean(axis=0)
nearest = np.abs(G4[ok, 2, None] - X4[None, :, 2]).argmin(axis=1)
observed = np.bincount(nearest, minlength=4) / ok.sum()
resid = (G4[ok, 2] - X4[nearest, 2]).std() / np.sqrt(DT / NPI4)
rows.append(["prop.~2 : fréquences de sélection, écart max.", "0", fr(np.abs(predicted - observed).max(), 3)])
rows.append(["prop.~2 : écart-type du résidu d'Euler $/\\sqrt{\\delta}$", "1", fr(resid, 3)])
nums.add("VALselErr", np.abs(predicted - observed).max(), 3)
nums.add("VALresid", resid, 3)

# ---- (c) Euler sampler against exact sampler ---------------------------------------------
X = ar_toy(1000, rng=1)
pe = ks_pvalues(generate(X, 1000, dt=DT, h=0.05, seed=2).paths, generate_exact(X, 1000, h=0.05, dt=DT, seed=3).paths)
rows.append(["Euler contre exact (AR) : plus petite $p$-valeur KS", "$>0{,}05$", fr(pe.min(), 2)])
nums.add("VALksMin", pe.min(), 2)

# ---- (d) Proposition 3: Euler variance for a Gaussian target ------------------------------
g = np.random.default_rng(0)
s, dt = 0.2 / np.sqrt(252), 2 / 252  # daily log-returns with 20 % volatility, dt of the AAPL notebook
XG = np.zeros((500, 2))
XG[:, 1] = s * g.standard_normal(500)
XG[:, 1] -= XG[:, 1].mean()
s2 = XG[:, 1].var()
PG = 2000 if args.quick else 10000
grid = [25, 100, 400] if args.quick else [12, 25, 50, 100, 200, 400, 800]


def euler_variance(s2, dt, n):
    """Variance of the Euler scheme at t_{i+1} for a N(0, s2) target (Proposition 3)."""
    delta = dt / n
    c = (1.0 / (1.0 / s2 - 1.0 / dt)) / delta
    return delta * c * c * (polygamma(1, c) - polygamma(1, c + n))


sim, bias_rows = [], []
for n in grid:
    v = generate(XG, PG, dt=dt, h=0.05, n_euler=n, seed=10 + n, batch_size=2500).paths[:, 1].var()
    sim.append(v / s2)
    bias_rows.append([str(n), fr(dt / n / s2, 3), fr(euler_variance(s2, dt, n) / s2, 3), fr(v / s2, 3)])
    if n == 100:
        nums.add("VALbiasTheory", euler_variance(s2, dt, n) / s2, 3)
        nums.add("VALbiasSim", v / s2, 3)
        rows.append(["prop.~3 : variance d'Euler $/s^2$ ($N^\\pi=100$)", fr(euler_variance(s2, dt, n) / s2, 3), fr(v / s2, 3)])
save_table("tab_euler_bias", ["$N^\\pi$", "$\\delta/s^2$", "théorie", "simulation"], bias_rows, "rrrr")
save_table("tab_validation", ["contrôle", "attendu", "obtenu"], rows, "lrr")
nums.add("VALbiasPaths", PG)

# ---- figure: bridge mixture (left), Euler variance (right) --------------------------------
X5 = np.zeros((5, 2))
X5[:, 1] = [-0.4, -0.2, 0.0, 0.2, 0.4]
fine = generate(X5, 12, dt=DT, h=0.05, n_euler=200, seed=8, keep_fine=True).fine
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax = axes[0]
for y in X5[:, 1]:
    ax.axhline(y, color=C_REF, lw=0.7, ls=":")
ax.plot(np.linspace(0, 1, 201), fine.T, lw=0.8)
ax.set_xlabel("$(t-t_i)/\\Delta t$")
ax.set_ylabel("$Y_t$")
ax.set_title("un intervalle : mélange de ponts browniens")
ax = axes[1]
r = np.logspace(-2.3, 0.4, 60)
ax.plot(r, [euler_variance(s2, dt, dt / (x * s2)) / s2 for x in r], color=C_DATA, label="proposition 3")
ax.plot(r, 1 + r / 2, color=C_REF, ls="--", lw=1, label="$1+\\delta/(2s^2)$")
ax.scatter([dt / n / s2 for n in grid], sim, color=C_SBTS, zorder=3, s=18, label="algorithme 1 (simulation)")
ax.set_xscale("log")
ax.set_xlabel("$\\delta/s^2$, avec $\\delta=\\Delta t/N^\\pi$")
ax.set_ylabel("variance simulée $/\\ s^2$")
ax.set_title("biais du schéma d'Euler (cible gaussienne)")
ax.legend()
fig.tight_layout()
save_fig(fig, "fig_validation")
nums.save()
