"""Robustness of the hedging comparison: exp06 (part B) repeated on independent simulated markets.

exp06 trains on ONE simulated 10-year path, as the paper does with AAPL, so its conclusion could depend
on that path. Here the comparison is repeated on R independent pairs (10-year training path, 4-year
validation path) of the same Heston model, with the settings of exp06 and one training seed per hedger.
The 20 000 test windows are those of exp06. For each hedger we also measure how far the learned hedge
ratio is from the Black-Scholes delta computed with the volatility of the training path.

The repetitions run in parallel processes. Each one has its own seeds: the results do not depend on the
number of processes.

Outputs: tab_robustness, numbers/exp07_robustness.tex
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "1")  # one thread per process: the repetitions are the parallel part
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.stats import kurtosis  # noqa: E402

from sbts import generate, generate_exact  # noqa: E402
from sbts.data import heston_paths, windows_from_prices  # noqa: E402
from sbts.hedging import DeepHedger, bs_call_delta, bs_hedge_pnl  # noqa: E402
from sbts.selection import score_grid  # noqa: E402
from sbts.utils import Numbers, fr, save_table, setup  # noqa: E402

N, T = 60, 60 / 252
DT_SB, H_SB, NPI = 2 / 252, 0.05, 100  # SBTS settings of the official AAPL notebook, as in exp06
LABELS = {"Data": "fenêtres de données", "Euler": "SBTS, algorithme 1", "Exact": "SBTS exact, mêmes réglages",
          "Tuned": "SBTS exact, $(h^*,K^*)$", "Bs": "delta de Black--Scholes (vol. d'entraînement)"}


def pnl_stats(pnl, inside):
    """Test RMSE, mean and standard deviation of a PnL sample, in % of S_0; rmse_in is the RMSE over the
    test windows whose prices stay inside the range of the training windows (no extrapolation)."""
    return dict(rmse=100 * np.sqrt(np.mean(pnl**2)), mean=100 * pnl.mean(), std=100 * pnl.std(),
                rmse_in=100 * np.sqrt(np.mean(pnl[inside] ** 2)))


def one_market(job):
    """One repetition: statistics of every training set and of the PnL of every hedge."""
    r, n_days, n_paths, n_test = job
    S_tr, R_tr = windows_from_prices(heston_paths(1, n_days + N, rng=1000 + r)[0], N)
    S_va, R_va = windows_from_prices(heston_paths(1, 2 * n_days // 5 + N, rng=2000 + r)[0], N)
    S_te = heston_paths(n_test, N, rng=103)
    vol = np.sqrt(252 * R_tr[:, 1:].var())  # annualised volatility of the training windows
    delta_bs = bs_call_delta(S_te[:, :-1], 1.0, T - np.arange(N)[None, :] * T / N, vol)
    inside = (S_te >= S_tr.min()).all(axis=1) & (S_te <= S_tr.max()).all(axis=1)

    grid = score_grid(R_tr, R_va[::4], hs=[0.005, 0.01, 0.02, 0.05], windows=[1, 2, 5, 10, None], dt=DT_SB)
    best = grid.loc[grid["crps"].idxmin()]
    h_star, K_star = float(best["h"]), (None if np.isnan(best["K"]) else int(best["K"]))
    returns = {
        "Data": R_tr,
        "Euler": generate(R_tr, n_paths, dt=DT_SB, h=H_SB, n_euler=NPI, seed=3000 + r, batch_size=50).paths,
        "Exact": generate_exact(R_tr, n_paths, h=H_SB, dt=DT_SB, seed=4000 + r).paths,
        "Tuned": generate_exact(R_tr, n_paths, h=h_star, dt=DT_SB, window=K_star, seed=5000 + r).paths,
    }
    out = {"Bs": pnl_stats(bs_hedge_pnl(S_te, vol, T), inside)}
    for tag, R in returns.items():
        epochs = int(np.clip(np.ceil(2400 * 256 / len(R)), 30, 400))  # about 2400 Adam steps, as in exp06
        dh = DeepHedger(seed=r)
        dh.fit(np.exp(np.cumsum(R, axis=1)), S_va, epochs=epochs, seed=r)
        x = R[:, 1:]
        out[tag] = pnl_stats(dh.pnl(S_te), inside) | dict(
            premium=100 * dh.premium, dist=np.sqrt(np.mean((dh.deltas(S_te) - delta_bs) ** 2)),
            vol=100 * np.sqrt(252 * x.var()), var=x.var() / R_tr[:, 1:].var(), kurt=kurtosis(x.ravel()),
            rvstd=100 * np.sqrt(252 / N * np.sum(x**2, axis=1)).std(),  # dispersion of the realised volatility
        )
    out["pair"] = [h_star, "tout" if K_star is None else K_star]
    return out


if __name__ == "__main__":  # required by the worker processes on macOS and Windows
    args = setup(__doc__)
    nums = Numbers("exp07_robustness")
    R = 2 if args.quick else 10
    sizes = (500, 200, 2000) if args.quick else (2520, 2000, 20000)  # training days, generated paths, test windows
    out = []
    with ProcessPoolExecutor(max_workers=min(R, os.cpu_count() or 1)) as pool:
        for res in pool.map(one_market, [(r, *sizes) for r in range(R)]):
            out.append(res)
            print(f"market {len(out)} / {R}, RMSE: " + ", ".join(f"{k} {res[k]['rmse']:.2f}" for k in LABELS), flush=True)

    col = lambda tag, key: np.array([o[tag][key] for o in out])  # noqa: E731  one value per market
    data = col("Data", "rmse")
    nums.add("ROBn", R)
    rows = []
    for tag, label in LABELS.items():
        # medians over the markets: on one of them the network trained on the data windows extrapolates
        # badly to prices outside its training range (see rmse_in) and would drive the mean
        rmse, wins = col(tag, "rmse"), int((col(tag, "rmse") < data).sum())
        med = {key: float(np.median(np.abs(col(tag, key)))) for key in ("rmse", "mean", "std")}
        dist = 0.0 if tag == "Bs" else float(np.median(col(tag, "dist")))
        rows.append([label, fr(med["rmse"], 2), f"{fr(rmse.min(), 2)} à {fr(rmse.max(), 2)}", "--" if tag == "Data" else f"{wins} / {R}",
                     fr(med["mean"], 2), fr(med["std"], 2), "0" if tag == "Bs" else fr(dist, 3)])
        for key, v, nd in [("med", med["rmse"], 2), ("min", rmse.min(), 2), ("max", rmse.max(), 2), ("prem", med["mean"], 2),
                           ("pnl", med["std"], 2)]:
            nums.add(f"ROB{key}{tag}", v, nd)
        if tag != "Data":
            nums.add("ROBwins" + tag, wins)
        if tag != "Bs":
            nums.add("ROBdist" + tag, dist, 3)
            for key, nd in [("var", 2), ("kurt", 2), ("rvstd", 1)]:
                nums.add(f"ROB{key}{tag}", float(np.median(col(tag, key))), nd)
            nums.add("ROBvolsd" + tag, col(tag, "vol").std(ddof=1), 1)  # dispersion between markets of the volatility of the paths
    nums.add("ROBworstIn", out[int(np.argmax(data))]["Data"]["rmse_in"], 2)  # largest RMSE of the data, without extrapolation
    nums.raw["markets"] = [{k: ({key: round(float(v), 3) for key, v in o[k].items()} if k != "pair" else o[k]) for k in o} for o in out]
    save_table("tab_robustness", ["données d'entraînement", "RMSE", "min à max", "mieux que les données", "$|$moyenne$|$",
                                  "écart-type", "écart à $\\Delta_{\\mathrm{BS}}$"], rows, "lrrrrrr")
    nums.save()
