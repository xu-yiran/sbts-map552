"""Curse of dimensionality: weight degeneracy, memorisation, and the choice of (h, K).

Three models (N = 60, M = 1000): the 'GARCH' of the paper, an ARCH(2) with a marked
volatility clustering, and fractional Brownian motion (H = 0.1). For each one:

* held-out CRPS of the one-step predictive laws on a grid of (h, K), divided by the CRPS
  of the true conditional law (known for these synthetic models);
* for EVERY pair of the grid, generation with the exact sampler and diagnostics: effective
  sample size, rate of change of training path, distance to the closest training path
  compared with fresh paths of the true model, and one statistic of the temporal structure;
* three settings are reported: "article" (h of the paper, whole past), "sélection" (smallest
  CRPS) and "compromis" (among the pairs within TOL of the smallest CRPS, the one whose
  structure is closest to that of the training sample).

Outputs: tab_dimension, fig_dimension, numbers/exp05_dimension.tex
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from sbts import generate_exact  # noqa: E402
from sbts.data import fbm, fbm_conditionals, fbm_covariance, garch_cond_std, garch_paper  # noqa: E402
from sbts.metrics import crps_gaussian, distance_to_closest_record, switch_rate  # noqa: E402
from sbts.selection import score_grid  # noqa: E402
from sbts.utils import C_ALT, C_ALT2, C_DATA, C_REF, C_SBTS, Numbers, fr, save_fig, save_table, setup  # noqa: E402

args = setup(__doc__)
nums = Numbers("exp05_dimension")
DT, N, M, HURST = 7 / 252, 60, 1000, 0.1
P = 300 if args.quick else 1000  # generated paths
Q = 100 if args.quick else 300  # held-out paths for the scores
HS = [0.05, 0.2, 0.4, 0.8] if args.quick else [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.6]
KS = [1, 2, 5, None] if args.quick else [1, 2, 3, 5, 10, None]
ARCH = dict(a0=0.05, a1=0.4, a2=0.1, eps_std=1.0)  # sigma^2 = 0.05 + 0.4 X_i^2 + 0.1 X_{i-1}^2, eps ~ N(0, 1)
TOL = 0.05  # "compromis": pairs whose CRPS exceeds the smallest one by at most 5 %


def acf_squares(Z, lag=1):
    """Autocorrelation of the squared values at the given lag, pooled over the dates (ARCH effect)."""
    sq = Z[:, 1:] ** 2
    return np.corrcoef(sq[:, lag:].ravel(), sq[:, :-lag].ravel())[0, 1]


def arch_oracle(V, **kw):
    """CRPS of the true conditional law N(0, sigma^2(X_i, X_{i-1})), dates i = 2..N-1."""
    return crps_gaussian(V[:, 3:], 0.0, garch_cond_std(V[:, 2:-1], V[:, 1:-2], **kw)).mean()


def fbm_oracle(V):
    coefs, stds = fbm_conditionals(N, HURST)
    return np.mean([crps_gaussian(V[:, i + 1], V[:, 1:i + 1] @ coefs[i], stds[i]).mean() for i in range(2, N)])


def acf_gap(Z, X):
    """Distance between the structures of two samples (ARCH effect)."""
    return abs(acf_squares(Z) - acf_squares(X))


def cov_error(Z, C):
    """Relative Frobenius error of the empirical covariance of Z with respect to the matrix C."""
    return np.linalg.norm(np.cov(Z[:, 1:].T) - C) / np.linalg.norm(C)


# struct : statistic of the temporal structure shown in the table
# gap    : distance between the structure of generated paths and that of the TRAINING sample
#          (what the "compromis" rule uses: it never looks at the true model)
C_FBM = fbm_covariance(N, HURST)
MODELS = {
    "Garch": dict(label="GARCH de l'article", h=0.2, sim=lambda m, s: garch_paper(m, N, rng=s),
                  oracle=arch_oracle, struct=acf_squares, gap=acf_gap),
    "Arch": dict(label="ARCH(2) marqué", h=0.2, sim=lambda m, s: garch_paper(m, N, rng=s, **ARCH),
                 oracle=lambda V: arch_oracle(V, **ARCH), struct=acf_squares, gap=acf_gap),
    "Fbm": dict(label="fBM, $H=0{,}1$", h=0.05, sim=lambda m, s: fbm(m, N, HURST, rng=s), oracle=fbm_oracle,
                struct=lambda Z: cov_error(Z, C_FBM), gap=lambda Z, X: cov_error(Z, np.cov(X[:, 1:].T))),
}
kname = lambda K: "tout" if K is None else str(K)  # noqa: E731

PAIRS = [(h, K) for h in HS for K in KS]  # same order as the rows returned by score_grid

rows, results = [], {}
for seed0, (tag, mod) in enumerate(MODELS.items()):
    X, F, V = (mod["sim"](m, 1000 * (seed0 + 1) + j) for j, m in enumerate((M, M, Q)))
    # reference for the structure statistic: its value in the true model (ARCH effect), or for
    # fBM the covariance error of a fresh sample of the same size (sampling-noise floor)
    truth = mod["struct"](F) if tag == "Fbm" else mod["struct"](mod["sim"](20000, 1000 * (seed0 + 1) + 9))
    oracle = mod["oracle"](V)
    dcr_fresh = distance_to_closest_record(X, F)

    # one dictionary of diagnostics per pair (h, K)
    grid, detail = score_grid(X, V, HS, KS, dt=DT, by_date=True)
    diag = {}
    for (h, K), scores in zip(PAIRS, grid.to_dict("records")):
        e = generate_exact(X, P, h=h, dt=DT, window=K, seed=50 + seed0)
        dcr = distance_to_closest_record(X, e.paths)
        diag[(h, K)] = dict(
            crps=detail[(h, K)][1:].mean() / oracle,  # held-out CRPS over the dates i >= 2 / CRPS of the true law
            mse_last=scores["mse_last"], empty=scores["empty"],  # criterion of the paper; held-out pasts without neighbour
            ess=e.ess.mean(axis=0), switch=switch_rate(e.indices), dcr=dcr,
            dcr_ratio=np.median(dcr) / np.median(dcr_fresh),  # ~0: copies of the training set, ~1: new paths
            struct=mod["struct"](e.paths), gap=mod["gap"](e.paths, X),
        )

    # the three settings of the table
    article = (mod["h"], None)
    selection = min(PAIRS, key=lambda p: diag[p]["crps"])

    def compromise(tol):
        near = [p for p in PAIRS if diag[p]["crps"] <= (1 + tol) * diag[selection]["crps"]]
        return min(near, key=lambda p: diag[p]["gap"])

    settings = {"article": article, "sélection": selection, "compromis": compromise(TOL)}
    for name, suffix in [("article", "Paper"), ("sélection", "Star"), ("compromis", "Comp")]:
        (h, K), d = settings[name], diag[settings[name]]
        cells = [("ess", d["ess"][10:].mean(), 1), ("switch", 100 * d["switch"], 0), ("dcr", d["dcr_ratio"], 2),
                 ("crps", d["crps"], 2), ("struct", d["struct"], 3)]
        rows.append([mod["label"] if name == "article" else "", name, fr(h, 2), kname(K)]
                    + [fr(v, nd) for _, v, nd in cells] + [fr(truth, 3)])
        for key, v, nd in cells:
            nums.add(f"DIM{key}{tag}{suffix}", v, nd)
    rows.append("---")

    # numbers quoted in the text
    paper_choice = min(PAIRS, key=lambda p: diag[p]["mse_last"])  # criterion of section 5 of the paper
    for h_macro, k_macro, (h, K) in [("DIMh", "DIMk", selection), ("DIMcompH", "DIMcompK", settings["compromis"]),
                                     ("DIMmseH", "DIMmseK", paper_choice)]:
        nums.add(h_macro + tag, h, 2)
        nums.add(k_macro + tag, kname(K))
    nums.add("DIMtruth" + tag, truth, 3)
    nums.add("DIMemptyHeld" + tag, 100 * diag[article]["empty"], 0)
    results[tag] = dict(diag=diag, settings=settings, truth=truth, dcr_fresh=dcr_fresh)
    # log only: the pair kept by the compromise for other tolerances
    nums.raw["compromis" + tag] = {f"{100 * tol:.0f} %": [h, kname(K), round(diag[(h, K)]["crps"], 3), round(diag[(h, K)]["struct"], 3)]
                                   for tol in (0.02, 0.05, 0.10) for h, K in [compromise(tol)]}

arch, fb = results["Arch"]["diag"], results["Fbm"]["diag"]
nums.add("DIMpairs", len(PAIRS))
nums.add("DIMcrpsIndep", arch[(max(HS), 1)]["crps"], 2)  # largest h, K = 1: marginals resampled almost independently
nums.add("DIMstructIndep", arch[(max(HS), 1)]["struct"], 3)
# fBM: smallest CRPS among the pairs that keep the covariance (relative error below 0.2)
nums.add("DIMcrpsGoodCov", min((d["crps"] for d in fb.values() if d["struct"] < 0.2), default=np.nan), 2)
# ARCH(2): the table shows one training sample; repeat the three settings on independent samples
reps = {"Train": [], "Paper": [], "Star": [], "Comp": []}
for r in range(3 if args.quick else 10):
    Xr = MODELS["Arch"]["sim"](M, 8000 + r)
    reps["Train"].append([acf_squares(Xr, lag) for lag in (1, 2)])
    for name, suffix in [("article", "Paper"), ("sélection", "Star"), ("compromis", "Comp")]:
        h, K = results["Arch"]["settings"][name]
        G = generate_exact(Xr, P, h=h, dt=DT, window=K, seed=9000 + r).paths
        reps[suffix].append([acf_squares(G, lag) for lag in (1, 2)])
nums.add("DIMreps", len(reps["Train"]))
for suffix, values in reps.items():
    (m1, m2), (s1, _) = np.mean(values, axis=0), np.std(values, axis=0, ddof=1)
    nums.add("DIMacfMean" + suffix, m1, 2)
    nums.add("DIMacfStd" + suffix, s1, 2)
    nums.add("DIMacfTwo" + suffix, m2, 2)
save_table(
    "tab_dimension",
    ["modèle", "réglage", "$h$", "$K$", "ESS", "chang. (\\,\\%)", "DCR", "CRPS", "struct.", "réf."],
    rows[:-1], "llrrrrrrrr",
)

# ---- figure: left half = degeneracy and copies (GARCH), right half = the whole grid (ARCH, fBM) -----
garch = results["Garch"]
fig = plt.figure(figsize=(7.2, 2.45), layout="constrained")
left, right = fig.subfigures(1, 2)
ax, ax2 = left.subplots(1, 2)
t = np.arange(1, N)
ax.plot(t, garch["diag"][(0.2, None)]["ess"][1:], color=C_SBTS, label="tout le passé")
for K, c in [(5, C_ALT2), (2, C_ALT), (1, C_DATA)]:
    ax.plot(t, garch["diag"][(0.2, K)]["ess"][1:], color=c, label=f"$K={K}$")
ax.set_yscale("log")
ax.set_xlabel("indice $i$")
ax.set_title("GARCH : taille effective")
ax.legend(fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.55))
fresh = garch["dcr_fresh"]
bins = np.linspace(0, fresh.max() * 1.05, 36)
ax2.hist(fresh, bins=bins, density=True, alpha=0.5, color=C_REF, label="frais")
ax2.hist(garch["diag"][garch["settings"]["article"]]["dcr"], bins=bins, density=True, alpha=0.6, color=C_SBTS, label="article")
ax2.hist(garch["diag"][garch["settings"]["sélection"]]["dcr"], bins=bins, density=True, histtype="step", color=C_DATA, lw=1.2, label="sélection")
ax2.set_xlabel("distance au plus proche")
ax2.set_title("GARCH : DCR")
ax2.legend(fontsize=6.5)
axes = right.subplots(1, 2)
cmap = LinearSegmentedColormap.from_list("copy", [C_SBTS, "#e8dcc8", C_DATA])
for ax, tag, title, ylabel in [(axes[0], "Arch", "ARCH(2)", "autocorr. des carrés"), (axes[1], "Fbm", "fBM", "erreur de covariance")]:
    r = results[tag]
    pts = [r["diag"][p] for p in PAIRS]
    sc = ax.scatter([d["crps"] for d in pts], [d["struct"] for d in pts], c=[d["dcr_ratio"] for d in pts],
                    cmap=cmap, vmin=0, vmax=1, s=11, linewidths=0)
    ax.axhline(r["truth"], color="k", lw=0.8, ls="--")
    for name, marker in [("article", "s"), ("sélection", "^"), ("compromis", "o")]:
        d = r["diag"][r["settings"][name]]
        ax.scatter(d["crps"], d["struct"], s=42, marker=marker, facecolors="none", edgecolors="k", linewidths=0.9, label=name)
    ax.set_xlabel("CRPS / vraie loi")
    ax.set_ylabel(ylabel, labelpad=1)
    ax.set_title(title)
axes[1].legend(fontsize=6.5, handletextpad=0.1, borderaxespad=0.1)
right.colorbar(sc, ax=axes, fraction=0.05, pad=0.02, ticks=[0, 0.5, 1]).ax.set_title("DCR", fontsize=7)
save_fig(fig, "fig_dimension")
nums.save()
