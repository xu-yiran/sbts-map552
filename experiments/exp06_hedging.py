"""Deep hedging on synthetic markets (section 5.6 of the paper, with AAPL replaced by a simulated market).

Part A (known answer): Black-Scholes market. The trained premium must be the
Black-Scholes price and the hedging error must be close to that of the delta hedge.

Part B: Heston market. As in the paper, the training set is made of the sliding
60-day windows of ONE 10-year path. Hedgers are trained on
  * the data windows,
  * SBTS paths from Algorithm 1 with the settings of the official AAPL notebook
    (log-returns, dt = 2/252, h = 0.05, N^pi = 100, whole past),
  * SBTS paths from the exact sampler with the same settings,
  * SBTS paths from the exact sampler with (h, K) selected by held-out CRPS,
  * fresh independent paths of the true model (oracle),
and all are tested on 20 000 independent windows of the true model.

Outputs: tab_hedging, fig_hedging, numbers/exp06_hedging.tex
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import kurtosis  # noqa: E402

from sbts import generate, generate_exact  # noqa: E402
from sbts.data import gbm, heston_paths, windows_from_prices  # noqa: E402
from sbts.hedging import DeepHedger, bs_call_price, bs_hedge_pnl  # noqa: E402
from sbts.metrics import switch_rate  # noqa: E402
from sbts.selection import score_grid  # noqa: E402
from sbts.utils import C_ALT, C_DATA, C_REF, C_SBTS, Numbers, fr, save_fig, save_table, setup  # noqa: E402

args = setup(__doc__)
nums = Numbers("exp06_hedging")
N, T = 60, 60 / 252
DT_SB, H_SB, NPI = 2 / 252, 0.05, 100  # SBTS settings of the official AAPL notebook
P = 300 if args.quick else 2000  # generated paths per generator
SEEDS = [0] if args.quick else [0, 1, 2]  # training seeds of the hedgers
N_BIG = 4000 if args.quick else 20000  # test set and oracle training set


def train_and_test(S_train, S_val, S_test):
    """Train one hedger per seed; returns the mean premium and the mean test statistics."""
    out = []
    epochs = int(np.clip(np.ceil(2400 * 256 / len(S_train)), 30, 400))  # about 2400 Adam steps
    for seed in SEEDS:
        dh = DeepHedger(seed=seed)
        dh.fit(S_train, S_val, epochs=epochs, seed=seed)
        pnl = dh.pnl(S_test)
        out.append([dh.premium, pnl.mean(), pnl.std(), np.sqrt(np.mean(pnl**2))])
    return np.mean(out, axis=0), pnl


# ---- Part A: Black-Scholes market (known answer) ----------------------------------------
SIG = 0.2
bs_price = float(bs_call_price(1.0, 1.0, T, SIG))
(prem, mean, std, rmse), _ = train_and_test(gbm(N_BIG, N, T, SIG, rng=1), gbm(5000, N, T, SIG, rng=2), gbm(N_BIG, N, T, SIG, rng=3))
nums.add("HEDbsPrice", bs_price, 4)
nums.add("HEDbsPremium", prem, 4)
nums.add("HEDbsStd", std, 4)
nums.add("HEDbsDeltaStd", bs_hedge_pnl(gbm(N_BIG, N, T, SIG, rng=3), SIG, T).std(), 4)

# ---- Part B: Heston market -----------------------------------------------------------------
S_tr, R_tr = windows_from_prices(heston_paths(1, 2520 + N, rng=101)[0], N)  # one 10-year path
S_va, R_va = windows_from_prices(heston_paths(1, 1008 + N, rng=102)[0], N)  # one independent 4-year path
S_te = heston_paths(N_BIG, N, rng=103)  # independent test windows
S_or = heston_paths(N_BIG, N, rng=104)  # oracle training set
to_returns = lambda S: np.concatenate([np.zeros((len(S), 1)), np.diff(np.log(S), axis=1)], axis=1)  # noqa: E731
var_data = R_tr[:, 1:].var()
nums.add("HEDwindows", len(S_tr))
nums.add("HEDvolTrain", 100 * np.sqrt(252 * var_data), 1)
nums.add("HEDvolTrue", 100 * np.sqrt(252 * to_returns(S_te)[:, 1:].var()), 1)

# (h, K) selected by held-out CRPS on the validation windows
grid = score_grid(R_tr, R_va[::4], hs=[0.005, 0.01, 0.02, 0.05], windows=[1, 2, 5, 10, None], dt=DT_SB)
best = grid.loc[grid["crps"].idxmin()]
h_star, K_star = float(best["h"]), (None if np.isnan(best["K"]) else int(best["K"]))
crps_paper = float(grid[(grid["h"] == H_SB) & grid["K"].isna()]["crps"].iloc[0])
nums.add("HEDhStar", h_star, 3)
nums.add("HEDkStar", "tout" if K_star is None else str(K_star))
nums.add("HEDcrpsGain", 100 * (1 - float(best["crps"]) / crps_paper), 1)

t0 = time.time()
euler = generate(R_tr, P, dt=DT_SB, h=H_SB, n_euler=NPI, seed=1, batch_size=250)
nums.add("HEDtimeEuler", time.time() - t0, 0)
t0 = time.time()
exact = generate_exact(R_tr, P, h=H_SB, dt=DT_SB, seed=2)
nums.add("HEDtimeExact", time.time() - t0, 1)
tuned = generate_exact(R_tr, P, h=h_star, dt=DT_SB, window=K_star, seed=3)
nums.add("HEDessExact", exact.ess[:, -1].mean(), 0)
nums.add("HEDswitchTuned", 100 * switch_rate(tuned.indices), 0)

sources = [  # label, returns (n, N+1), training prices
    ("oracle (vrai modèle)", to_returns(S_or), S_or),
    ("fenêtres de données", R_tr, S_tr),
    ("SBTS, algorithme 1", euler.paths, None),
    ("SBTS exact, mêmes réglages", exact.paths, None),
    (f"SBTS exact, $h={fr(h_star, 3)}$, " + ("tout le passé" if K_star is None else f"$K={K_star}$"), tuned.paths, None),
]
rows, pnls, stats = [], {}, {}
for tag, (label, R, S) in zip(["Oracle", "Data", "Euler", "Exact", "Tuned"], sources):
    S = np.exp(np.cumsum(R, axis=1)) if S is None else S
    r = R[:, 1:]
    rv = np.sqrt(252 / N * np.sum(r**2, axis=1))  # annualised realised volatility of each window
    (prem, mean, std, rmse), pnls[tag] = train_and_test(S, S_va, S_te)
    stats[tag] = dict(var_by_date=r.var(axis=0) / var_data, rv=rv)
    rows.append([label, fr(r.var() / var_data, 2), fr(kurtosis(r.ravel()), 2), fr(100 * rv.std(), 1),
                 fr(100 * prem, 2), fr(100 * mean, 2), fr(100 * std, 2), fr(100 * rmse, 2)])
    for key, val, nd in [("Var", r.var() / var_data, 2), ("Kurt", kurtosis(r.ravel()), 2), ("RvStd", 100 * rv.std(), 1),
                         ("Prem", 100 * prem, 2), ("Mean", 100 * mean, 2), ("Std", 100 * std, 2), ("Rmse", 100 * rmse, 2)]:
        nums.add(f"HED{key}{tag}", val, nd)
    if tag == "Data":
        rows.append("---")
vol = np.sqrt(252 * var_data)
pb = bs_hedge_pnl(S_te, vol, T)
rows += ["---", ["delta de Black--Scholes (vol. d'entraînement)", "--", "--", "--", fr(100 * float(bs_call_price(1, 1, T, vol)), 2),
                 fr(100 * pb.mean(), 2), fr(100 * pb.std(), 2), fr(100 * np.sqrt(np.mean(pb**2)), 2)]]
save_table(
    "tab_hedging",
    ["données d'entraînement", "variance", "kurtosis", "$\\sigma$(vol.)", "prime", "moyenne", "écart-type", "RMSE"],
    rows, "lrrrrrrr",
)
nums.add("HEDvarFirstExact", stats["Exact"]["var_by_date"][:5].mean(), 2)
nums.add("HEDvarLastExact", stats["Exact"]["var_by_date"][-5:].mean(), 2)
nums.add("HEDeulerExcess", (stats["Euler"]["var_by_date"].mean() - stats["Exact"]["var_by_date"].mean()) * var_data / (DT_SB / NPI), 2)
nums.add("HEDdeltaOverVar", (DT_SB / NPI) / var_data, 2)

# ---- figure ---------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
style = {"Data": (C_DATA, "données", "-"), "Euler": (C_SBTS, "SBTS, algorithme 1", "-"),
         "Exact": (C_REF, "SBTS exact, mêmes réglages", "--"), "Tuned": (C_ALT, "SBTS exact, $(h^*,K^*)$", "-")}
ax = axes[0]
for tag, (c, lab, ls) in style.items():
    ax.plot(np.arange(1, N + 1), stats[tag]["var_by_date"], color=c, ls=ls, label=lab)
ax.set_xlabel("indice $i$ dans la fenêtre")
ax.set_title("variance des rendements (données = 1)")
ax = axes[1]
bins = np.linspace(0.05, 0.45, 41)
for tag, (c, lab, ls) in style.items():
    ax.hist(stats[tag]["rv"], bins=bins, density=True, histtype="step", color=c, ls=ls, lw=1.2)
ax.set_xlabel("volatilité réalisée sur 60 jours")
ax.set_title("dispersion de la volatilité")
ax = axes[2]
bins = np.linspace(-0.06, 0.06, 61)
for tag, c, ls in [("Oracle", "k", ":"), ("Data", C_DATA, "-"), ("Euler", C_SBTS, "-"), ("Tuned", C_ALT, "-")]:
    ax.hist(pnls[tag], bins=bins, density=True, histtype="step", color=c, ls=ls, lw=1.1, label="oracle" if tag == "Oracle" else None)
ax.set_xlabel("PnL sur le jeu de test")
ax.set_title("erreur de couverture")
ax.legend(fontsize=6.5, loc="upper left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
save_fig(fig, "fig_hedging")
nums.save()
