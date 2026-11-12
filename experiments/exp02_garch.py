"""Replication of section 5.4 of the paper: 'GARCH' model (Figures 3-5), with memorisation diagnostics.

Outputs: fig_garch, numbers/exp02_garch.tex
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sbts import generate  # noqa: E402
from sbts.data import garch_paper  # noqa: E402
from sbts.metrics import distance_to_closest_record, ks_pvalues, quadratic_variation  # noqa: E402
from sbts.utils import C_DATA, C_REF, C_SBTS, Numbers, save_fig, setup  # noqa: E402

args = setup(__doc__)
nums = Numbers("exp02_garch")
DT, H, NPI, M, N = 7 / 252, 0.2, 100, 1000, 60  # settings of the official notebook
P = 200 if args.quick else 1000

X = garch_paper(M, N, rng=11)  # training set
F = garch_paper(M, N, rng=12)  # fresh paths of the same model, never seen by the generator
t0 = time.time()
res = generate(X, P, dt=DT, h=H, n_euler=NPI, seed=3)
G = res.paths
nums.add("GARCHtime", time.time() - t0, 0)
nums.add("GARCHpaths", P)

p_train, p_fresh = ks_pvalues(X, G), ks_pvalues(F, G)
cd = np.corrcoef(X[:, 1:].T) - np.corrcoef(G[:, 1:].T)
cd_mean, cd_std = cd.mean(axis=0), cd.std(axis=0)
qv_x, qv_g = quadratic_variation(X), quadratic_variation(G)
ess = res.ess.mean(axis=0)
dcr_gen, dcr_fresh = distance_to_closest_record(X, G), distance_to_closest_record(X, F)
sq = X[:, 1:] ** 2

nums.add("GARCHpMin", p_train.min(), 2)
nums.add("GARCHnRej", int((p_train < 0.05).sum()))
nums.add("GARCHnRejFresh", int((p_fresh < 0.05).sum()))
nums.add("GARCHcorrMax", np.abs(cd_mean).max(), 3)
nums.add("GARCHessOne", ess[1], 0)
nums.add("GARCHessFive", ess[5], 1)
nums.add("GARCHessTen", ess[10], 1)
nums.add("GARCHessLast", ess[-1], 1)
nums.add("GARCHdcrGen", np.median(dcr_gen), 2)
nums.add("GARCHdcrFresh", np.median(dcr_fresh), 2)
nums.add("GARCHempty", 100 * res.empty.any(axis=1).mean(), 1)
nums.add("GARCHacfSq", np.corrcoef(sq[:, 1:].ravel(), sq[:, :-1].ravel())[0, 1], 3)
nums.add("GARCHarchCoef", 0.4 * 0.1**2, 3)  # alpha_1 * Var(eps): effective ARCH coefficient

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1))
t = np.arange(N + 1)
for k in range(4):
    axes[0, 0].plot(t, X[k], lw=0.9)
    axes[0, 1].plot(t, G[k], lw=0.9)
for ax, title in zip(axes[0, :2], ["données (GARCH)", "SBTS"]):
    ax.set_title(title)
    ax.set_xlabel("indice $i$")
    ax.set_ylim(-0.9, 0.9)
ax = axes[0, 2]
ax.scatter(X[:, 1], X[:, N], s=5, alpha=0.5, color=C_DATA, label="données", rasterized=True, linewidths=0)
ax.scatter(G[:, 1], G[:, N], s=5, alpha=0.5, color=C_SBTS, label="SBTS", rasterized=True, linewidths=0)
ax.set_xlabel("$X_{t_1}$")
ax.set_ylabel("$X_{t_N}$")
ax.set_title("loi jointe $(X_{t_1}, X_{t_N})$")
ax.legend(markerscale=2.5, handletextpad=0.1, loc="upper right", fontsize=6.5)
ax = axes[1, 0]
ax.scatter(t[1:], p_train, s=9, color=C_SBTS, label="entraînement")
ax.scatter(t[1:], p_fresh, s=9, color=C_REF, marker="x", label="frais")
ax.axhline(0.05, color="k", lw=0.8, ls="--")
ax.set_xlabel("indice $i$")
ax.set_title("$p$-valeurs KS (SBTS contre ...)")
ax.set_ylim(0, 1.3)
ax.legend(loc="upper center", ncol=2, columnspacing=0.8, handletextpad=0.1)
ax = axes[1, 1]
ax.plot(t[1:], cd_mean, color=C_DATA, label="moyenne")
ax.fill_between(t[1:], cd_mean - cd_std, cd_mean + cd_std, color=C_SBTS, alpha=0.35, label="$\\pm$ écart-type")
ax.set_ylim(-0.11, 0.11)
ax.set_xlabel("indice $i$")
ax.set_title("écart de corrélation")
ax.legend()
ax = axes[1, 2]
bins = np.linspace(min(qv_x.min(), qv_g.min()), max(qv_x.max(), qv_g.max()), 40)
ax.hist(qv_x, bins=bins, density=True, alpha=0.55, color=C_DATA, label="données")
ax.hist(qv_g, bins=bins, density=True, alpha=0.55, color=C_SBTS, label="SBTS")
ax.set_xlabel("$\\sum_i |X_{t_{i+1}}-X_{t_i}|^2$")
ax.set_title("variation quadratique")
ax.legend()
fig.tight_layout()
save_fig(fig, "fig_garch")
nums.save()
