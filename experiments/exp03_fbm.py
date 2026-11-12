"""Replication of section 5.5 of the paper: fractional Brownian motion, H = 0.1 (Figures 6-8).

The text of the paper uses h = 0.05, the official notebook h = 0.1: both are run.
Outputs: tab_fbm, fig_fbm, numbers/exp03_fbm.tex
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sbts import generate  # noqa: E402
from sbts.data import fbm, fbm_covariance  # noqa: E402
from sbts.metrics import distance_to_closest_record, hurst_from_qv, quadratic_variation  # noqa: E402
from sbts.utils import C_ALT, C_DATA, C_SBTS, Numbers, fr, save_fig, save_table, setup  # noqa: E402

args = setup(__doc__)
nums = Numbers("exp03_fbm")
DT, NPI, M, N, HURST = 7 / 252, 100, 1000, 60, 0.1
P = 200 if args.quick else 1000

X = fbm(M, N, HURST, rng=21)
F = fbm(M, N, HURST, rng=22)  # fresh paths
C = fbm_covariance(N, HURST)
cov_err = lambda Z: np.linalg.norm(np.cov(Z[:, 1:].T) - C) / np.linalg.norm(C)  # noqa: E731
dcr_fresh = np.median(distance_to_closest_record(X, F))

runs = {}
t0 = time.time()
for h, seed in [(0.05, 4), (0.1, 5)]:
    runs[h] = generate(X, P, dt=DT, h=h, n_euler=NPI, seed=seed)
nums.add("FBMtime", (time.time() - t0) / 2, 0)

rows = [["article ($h=0{,}05$)", fr(0.102, 3), fr(0.003, 3), "--", "--", "--"]]
hx = hurst_from_qv(X)
rows.append(["données fBM", fr(hx[0], 3), fr(hx[1], 3), fr(cov_err(X), 3), "--", "--"])
for h, tag in [(0.05, "Small"), (0.1, "Large")]:
    r = runs[h]
    hg = hurst_from_qv(r.paths)
    dcr = np.median(distance_to_closest_record(X, r.paths))
    empty = 100 * r.empty.any(axis=1).mean()
    rows.append([f"SBTS, $h={fr(h, 2)}$", fr(hg[0], 3), fr(hg[1], 3), fr(cov_err(r.paths), 3),
                 fr(empty, 1), f"{fr(dcr, 2)} / {fr(dcr_fresh, 2)}"])
    nums.add(f"FBMhurst{tag}", hg[0], 3)
    nums.add(f"FBMhurstStd{tag}", hg[1], 3)
    nums.add(f"FBMempty{tag}", empty, 1)
    nums.add(f"FBMdcr{tag}", dcr, 2)
    nums.add(f"FBMess{tag}", r.ess[:, 10].mean(), 1)
    nums.add(f"FBMcov{tag}", cov_err(r.paths), 3)
nums.add("FBMdcrFresh", dcr_fresh, 2)
nums.add("FBMhurstData", hx[0], 3)
save_table(
    "tab_fbm",
    ["", "$\\widehat H$", "écart-type", "erreur cov.", "noyau vide (\\,\\%)", "DCR gén. / frais"],
    rows,
)

G = runs[0.05].paths
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.05), gridspec_kw={"width_ratios": [1, 1.12, 1.3, 1.3]}, layout="constrained")
for ax, mat, title in [(axes[0], C, "cov. théorique"), (axes[1], np.cov(G[:, 1:].T), "cov. SBTS ($h=0{,}05$)")]:
    im = ax.imshow(mat, vmin=0, vmax=1.05, cmap="viridis")
    ax.set_title(title)
    ax.set_xticks([0, N - 1], [1, N])
    ax.set_yticks([0, N - 1], [1, N])
    ax.grid(False)
fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
ax = axes[2]
qx = quadratic_variation(X)
bins = np.linspace(qx.min() * 0.9, qx.max() * 1.1, 40)
ax.hist(qx, bins=bins, density=True, alpha=0.5, color=C_DATA, label="fBM")
ax.hist(quadratic_variation(G), bins=bins, density=True, alpha=0.5, color=C_SBTS, label="$h=0{,}05$")
ax.hist(quadratic_variation(runs[0.1].paths), bins=bins, density=True, histtype="step", color=C_ALT, label="$h=0{,}1$")
ax.set_xlabel("$\\sum_i |X_{t_{i+1}}-X_{t_i}|^2$")
ax.set_title("variation quadratique")
ax.legend(fontsize=6.5, handlelength=1.2)
ax = axes[3]
t = np.arange(1, N)
ax.plot(t, 100 * runs[0.05].empty[:, 1:].mean(axis=0), color=C_SBTS, label="$h=0{,}05$")
ax.plot(t, 100 * runs[0.1].empty[:, 1:].mean(axis=0), color=C_ALT, label="$h=0{,}1$")
ax.set_xlabel("indice $i$")
ax.set_title("sans voisin (% des traj.)")
ax.legend(fontsize=6.5)
save_fig(fig, "fig_fbm")
nums.save()
