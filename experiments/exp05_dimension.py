"""Curse of dimensionality: weight degeneracy, memorisation, and the choice of (h, K).

Three models (N = 60, M = 1000): the 'GARCH' of the paper, an ARCH(2) with a marked
volatility clustering, and fractional Brownian motion (H = 0.1). For each one:

* generation with the settings of the paper (whole past) and diagnostics: effective
  sample size, rate of change of training path, distance to the closest training path
  compared with fresh paths of the true model;
* held-out CRPS of the one-step predictive laws on a grid of (h, K), compared with the
  CRPS of the true conditional law (known for these synthetic models);
* generation with the selected (h*, K*) and the same diagnostics.

Outputs: tab_dimension, fig_dimension, numbers/exp05_dimension.tex
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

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


def acf_squares(Z):
    """Lag-1 autocorrelation of the squared values, pooled over the dates (ARCH effect)."""
    sq = Z[:, 1:] ** 2
    return np.corrcoef(sq[:, 1:].ravel(), sq[:, :-1].ravel())[0, 1]


def arch_oracle(V, **kw):
    """CRPS of the true conditional law N(0, sigma^2(X_i, X_{i-1})), dates i = 2..N-1."""
    return crps_gaussian(V[:, 3:], 0.0, garch_cond_std(V[:, 2:-1], V[:, 1:-2], **kw)).mean()


def fbm_oracle(V):
    coefs, stds = fbm_conditionals(N, HURST)
    return np.mean([crps_gaussian(V[:, i + 1], V[:, 1:i + 1] @ coefs[i], stds[i]).mean() for i in range(2, N)])


C_FBM = fbm_covariance(N, HURST)
MODELS = {
    "Garch": dict(label="GARCH de l'article", h=0.2, sim=lambda m, s: garch_paper(m, N, rng=s),
                  oracle=arch_oracle, struct=acf_squares),
    "Arch": dict(label="ARCH(2) marqué", h=0.2, sim=lambda m, s: garch_paper(m, N, rng=s, **ARCH),
                 oracle=lambda V: arch_oracle(V, **ARCH), struct=acf_squares),
    "Fbm": dict(label="fBM, $H=0{,}1$", h=0.05, sim=lambda m, s: fbm(m, N, HURST, rng=s),
                oracle=fbm_oracle, struct=lambda Z: np.linalg.norm(np.cov(Z[:, 1:].T) - C_FBM) / np.linalg.norm(C_FBM)),
}
kname = lambda K: "tout" if K is None else str(K)  # noqa: E731

rows, curves, keep = [], {}, {}
for seed0, (tag, mod) in enumerate(MODELS.items()):
    X, F, V = (mod["sim"](m, 1000 * (seed0 + 1) + j) for j, m in enumerate((M, M, Q)))
    # reference for the structure statistic: its value in the true model (ARCH effect), or for
    # fBM the covariance error of a fresh sample of the same size (sampling-noise floor)
    truth = mod["struct"](F) if tag == "Fbm" else mod["struct"](mod["sim"](20000, 1000 * (seed0 + 1) + 9))
    oracle = mod["oracle"](V)
    dcr_fresh = distance_to_closest_record(X, F)
    df, detail = score_grid(X, V, HS, KS, dt=DT, by_date=True)
    # score = held-out CRPS over the dates i >= 2, divided by the CRPS of the true conditional law
    df["score"] = [detail[(h, None if np.isnan(K) else int(K))][1:].mean() / oracle for h, K in zip(df["h"], df["K"].astype(float))]
    best = df.loc[df["score"].idxmin()]
    best_mse = df.loc[df["mse_last"].idxmin()]
    h_star, K_star = float(best["h"]), (None if np.isnan(best["K"]) else int(best["K"]))
    curves[tag] = df
    for setting, h, K in [("article", mod["h"], None), ("sélection", h_star, K_star)]:
        e = generate_exact(X, P, h=h, dt=DT, window=K, seed=50 + seed0)
        dcr = distance_to_closest_record(X, e.paths)
        score = float(df[(df["h"] == h) & (df["K"].isna() if K is None else df["K"] == K)]["score"].iloc[0])
        stat = mod["struct"](e.paths)
        rows.append([mod["label"] if setting == "article" else "", setting, fr(h, 2), kname(K),
                     fr(e.ess[:, 10:].mean(), 1), fr(100 * switch_rate(e.indices), 0),
                     fr(np.median(dcr) / np.median(dcr_fresh), 2), fr(score, 2), fr(stat, 3), fr(truth, 3)])
        keep[(tag, setting)] = dict(ess=e.ess.mean(axis=0), dcr=dcr)
        suffix = tag + ("Paper" if setting == "article" else "Star")
        nums.add("DIMess" + suffix, e.ess[:, 10:].mean(), 1)
        nums.add("DIMswitch" + suffix, 100 * switch_rate(e.indices), 0)
        nums.add("DIMdcr" + suffix, np.median(dcr) / np.median(dcr_fresh), 2)
        nums.add("DIMcrps" + suffix, score, 2)
        nums.add("DIMstruct" + suffix, stat, 3)
    rows.append("---")
    keep[(tag, "fresh")] = dcr_fresh
    nums.add("DIMh" + tag, h_star, 2)
    nums.add("DIMk" + tag, kname(K_star))
    nums.add("DIMtruth" + tag, truth, 3)
    nums.add("DIMmseH" + tag, float(best_mse["h"]), 2)
    nums.add("DIMmseK" + tag, kname(None if np.isnan(best_mse["K"]) else int(best_mse["K"])))
    nums.add("DIMemptyHeld" + tag, 100 * float(df[(df["h"] == mod["h"]) & df["K"].isna()]["empty"].iloc[0]), 0)
    if tag == "Garch":  # effective sample size along the path for several Markov orders
        for K in (5, 2, 1):
            keep[("Garch", K)] = generate_exact(X, P, h=mod["h"], dt=DT, window=K, seed=60 + K).ess.mean(axis=0)
save_table(
    "tab_dimension",
    ["modèle", "réglage", "$h$", "$K$", "ESS", "chang. (\\,\\%)", "DCR", "CRPS", "struct.", "réf."],
    rows[:-1], "llrrrrrrrr",
)

# ---- figure -------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3))
ax = axes[0]
t = np.arange(1, N)
ax.plot(t, keep[("Garch", "article")]["ess"][1:], color=C_SBTS, label="tout le passé")
for K, c in [(5, C_ALT2), (2, C_ALT), (1, C_DATA)]:
    ax.plot(t, keep[("Garch", K)][1:], color=c, label=f"$K={K}$")
ax.set_yscale("log")
ax.set_xlabel("indice $i$")
ax.set_title("GARCH : taille effective")
ax.legend(fontsize=6.5, loc="center right", bbox_to_anchor=(1.0, 0.55))
ax = axes[1]
fresh = keep[("Garch", "fresh")]
bins = np.linspace(0, fresh.max() * 1.05, 36)
ax.hist(fresh, bins=bins, density=True, alpha=0.5, color=C_REF, label="frais")
ax.hist(keep[("Garch", "article")]["dcr"], bins=bins, density=True, alpha=0.6, color=C_SBTS, label="article")
ax.hist(keep[("Garch", "sélection")]["dcr"], bins=bins, density=True, histtype="step", color=C_DATA, lw=1.2, label="sélection")
ax.set_xlabel("distance au plus proche")
ax.set_title("GARCH : DCR")
ax.legend(fontsize=6.5)
for ax, tag, title in [(axes[2], "Arch", "ARCH(2) : CRPS / oracle"), (axes[3], "Fbm", "fBM : CRPS / oracle")]:
    df = curves[tag]
    for K, c in [(None, C_SBTS), (5, C_ALT2), (2, C_ALT), (1, C_DATA)]:
        sub = df[df["K"].isna()] if K is None else df[df["K"] == K]
        ax.plot(sub["h"], sub["score"], marker="o", ms=2.5, color=c, label="tout" if K is None else f"$K={K}$")
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.2, 0.8], ["0,05", "0,2", "0,8"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.95, 2.05)
    ax.set_xlabel("fenêtre $h$")
    ax.set_title(title)
axes[2].legend(fontsize=6.5, loc="upper center", ncol=2, columnspacing=0.8)
fig.tight_layout()
save_fig(fig, "fig_dimension")
nums.save()
