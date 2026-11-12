"""Replication of section 5.2 of the paper: toy autoregressive model (Tables 1-2, Figure 2).

Outputs: tab_ar_marginals, tab_ar_corr, fig_ar_pairs, numbers/exp01_ar_toy.tex
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sbts import generate, generate_exact  # noqa: E402
from sbts.data import ar_toy  # noqa: E402
from sbts.metrics import ks_pvalues, marginal_table  # noqa: E402
from sbts.utils import C_DATA, C_SBTS, Numbers, fr, save_fig, save_table, setup  # noqa: E402

args = setup(__doc__)
nums = Numbers("exp01_ar_toy")
DT, H, NPI, M, P = 7 / 252, 0.05, 100, 1000, 1000  # settings of the official notebook
R = 5 if args.quick else 20  # independent repetitions

# values printed in the paper (Table 1: p-value, q5 data, q5 SBTS, q95 data, q95 SBTS; Table 2)
PAPER_T1 = [[0.98, 0.535, 0.528, 0.855, 0.861], [0.74, -0.873, -0.861, -0.516, -0.514], [0.90, 1.243, 1.251, 1.808, 1.793]]
PAPER_T2 = {(1, 2): 0.014, (1, 3): -0.010, (2, 3): 0.013}

# ---- one run with the official settings -------------------------------------------------
X = ar_toy(M, rng=1)
t0 = time.time()
G = generate(X, P, dt=DT, h=H, n_euler=NPI, seed=2).paths
nums.add("ARtime", time.time() - t0, 1)
tab = marginal_table(X, G).to_numpy()
rows = []
for i in range(3):
    rows.append([f"$X_{{t_{i + 1}}}$, article", fr(PAPER_T1[i][0], 2)] + [fr(v, 3) for v in PAPER_T1[i][1:]])
    rows.append([f"$X_{{t_{i + 1}}}$, nous", fr(tab[i, 0], 2), fr(tab[i, 1]), fr(tab[i, 3]), fr(tab[i, 2]), fr(tab[i, 4])])
    if i < 2:
        rows.append("---")
save_table(
    "tab_ar_marginals",
    ["", "$p$-valeur KS", "$q_{5\\,\\%}$ données", "$q_{5\\,\\%}$ SBTS", "$q_{95\\,\\%}$ données", "$q_{95\\,\\%}$ SBTS"],
    rows,
)
D = np.corrcoef(X[:, 1:].T) - np.corrcoef(G[:, 1:].T)  # data - SBTS, as in the official notebook
pairs = [(1, 2), (1, 3), (2, 3)]
save_table(
    "tab_ar_corr",
    ["", "$(t_1,t_2)$", "$(t_1,t_3)$", "$(t_2,t_3)$"],
    [["article"] + [fr(PAPER_T2[p], 3) for p in pairs], ["nous"] + [fr(D[i - 1, j - 1], 3) for i, j in pairs]],
)
for name, p in zip(["ARpOne", "ARpTwo", "ARpThree"], tab[:, 0]):
    nums.add(name, p, 2)
nums.add("ARcorrMax", np.abs(D).max(), 3)

# ---- (4.1) as printed: F_i anchored at the training value X^m_{t_i} -------------------------
p_data_anchor = ks_pvalues(X, generate(X, P, dt=DT, h=H, n_euler=NPI, anchor="data", seed=2).paths)
for name, p in zip(["ARpAnchorOne", "ARpAnchorTwo", "ARpAnchorThree"], p_data_anchor):
    nums.add(name, fr(p, 3) if p >= 0.001 else "<0{,}001")

# ---- repetitions: KS against the training set and against fresh data ---------------------
p_train, p_fresh, p_exact_fresh, cmax = [], [], [], []
for r in range(R):
    Xr, Fr = ar_toy(M, rng=100 + r), ar_toy(M, rng=300 + r)
    Gr = generate(Xr, P, dt=DT, h=H, n_euler=NPI, seed=200 + r).paths
    Er = generate_exact(Xr, P, h=H, dt=DT, seed=400 + r).paths
    p_train.append(ks_pvalues(Xr, Gr))
    p_fresh.append(ks_pvalues(Fr, Gr))
    p_exact_fresh.append(ks_pvalues(Fr, Er))
    cmax.append(np.abs(np.corrcoef(Xr[:, 1:].T) - np.corrcoef(Gr[:, 1:].T)).max())
p_train, p_fresh, p_exact_fresh = map(np.array, (p_train, p_fresh, p_exact_fresh))
nums.add("ARreps", R)
nums.add("ARpTrainMean", p_train.mean(), 2)
nums.add("ARpFreshMean", p_fresh.mean(), 2)
nums.add("ARpExactFreshMean", p_exact_fresh.mean(), 2)
nums.add("ARrejTrain", 100 * (p_train < 0.05).mean(), 1)
nums.add("ARrejFresh", 100 * (p_fresh < 0.05).mean(), 1)
nums.add("ARcorrMaxMean", float(np.mean(cmax)), 3)

# ---- reference: a "generator" that draws whole training paths at random (pure copy) --------
# Its values are training values, like those of SBTS (report, Proposition 2); against fresh
# data the KS test rejects more often than 5 % because the training sample is finite.
g = np.random.default_rng(999)
RB = 60 if args.quick else 300
rej_copy = []
for r in range(RB):
    Xb, Fb = ar_toy(M, rng=5000 + r), ar_toy(M, rng=7000 + r)
    rej_copy.append(ks_pvalues(Fb, Xb[g.integers(0, M, size=P)]) < 0.05)
nums.add("ARrejCopy", 100 * float(np.mean(rej_copy)), 1)

# ---- Figure 2 of the paper: pairs (X_{t_i}, X_{t_j}) -------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
for ax, (i, j) in zip(axes, pairs):
    ax.scatter(X[:500, i], X[:500, j], s=5, alpha=0.55, color=C_DATA, label="données", rasterized=True, linewidths=0)
    ax.scatter(G[:500, i], G[:500, j], s=5, alpha=0.55, color=C_SBTS, label="SBTS", rasterized=True, linewidths=0)
    ax.set_xlabel(f"$X_{{t_{i}}}$")
    ax.set_ylabel(f"$X_{{t_{j}}}$")
axes[0].legend(markerscale=2.5, handletextpad=0.1)
fig.tight_layout()
save_fig(fig, "fig_ar_pairs")
nums.save()
