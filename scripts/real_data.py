"""Optional: the same pipeline on real prices. NOT used in the report (synthetic data only).

    pip install yfinance
    python scripts/real_data.py --ticker AAPL --start 2010-01-01 --end 2020-01-30
    python scripts/real_data.py --csv prices.csv          # a CSV with columns Date and Close

Free data source: Yahoo Finance (adjusted daily close), through the `yfinance` package.

Chronological split without leakage: the days are cut into train / validation / test
blocks (default 70 % / 15 % / 15 %) and the 60-day windows are built inside each block,
so the generator and the hedgers never see a day of the validation or test periods.

Steps (same functions as experiments/exp06_hedging.py):
  1. SBTS on the training log-return windows: Algorithm 1 with the settings of the official
     AAPL notebook, and the exact sampler with (h, K) selected by CRPS on the validation windows;
  2. diagnostics: variance, kurtosis, dispersion of the realised volatility, effective sample
     size, distance to the closest training window (validation windows play the role of
     "fresh" paths);
  3. deep hedging of an at-the-money call trained on each source, tested on the test windows.

Outputs: results/real/tab_real_<name>.csv and a printed table.
This script could not be run on downloaded data in the environment where the project was
prepared (no access to Yahoo Finance); it was only checked on a simulated price file.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kurtosis  # noqa: E402

from sbts import generate, generate_exact  # noqa: E402
from sbts.data import load_close_csv, load_yahoo_close, windows_from_prices  # noqa: E402
from sbts.hedging import DeepHedger  # noqa: E402
from sbts.metrics import distance_to_closest_record  # noqa: E402
from sbts.selection import score_grid  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ticker", default="AAPL")
parser.add_argument("--start", default="2010-01-01")
parser.add_argument("--end", default="2020-01-30")
parser.add_argument("--csv", default=None, help="read prices from this CSV instead of downloading")
parser.add_argument("--window", type=int, default=60, help="window length N in trading days")
parser.add_argument("--paths", type=int, default=1000, help="number of generated paths per generator")
parser.add_argument("--split", type=float, nargs=2, default=(0.70, 0.85), help="end of train and of validation (fractions)")
args = parser.parse_args()

N, T = args.window, args.window / 252
DT_SB, H_SB, NPI = 2 / 252, 0.05, 100  # SBTS settings of the official AAPL notebook

close = load_close_csv(args.csv) if args.csv else load_yahoo_close(args.ticker, args.start, args.end)
name = pathlib.Path(args.csv).stem if args.csv else args.ticker
p = close.to_numpy(dtype=float)
n1, n2 = int(args.split[0] * len(p)), int(args.split[1] * len(p))
(S_tr, R_tr), (S_va, R_va), (S_te, R_te) = (windows_from_prices(seg, N) for seg in (p[:n1], p[n1:n2], p[n2:]))
print(f"{name}: {len(p)} days from {close.index[0].date()} to {close.index[-1].date()}")
print(f"windows: train {len(S_tr)} (until {close.index[n1 - 1].date()}), validation {len(S_va)}, test {len(S_te)}")

# ---- generators -----------------------------------------------------------------------------
s = R_tr[:, 1:].std()
grid = score_grid(R_tr, R_va[::4], hs=[0.5 * s, s, 2 * s, 4 * s, H_SB], windows=[1, 2, 5, 10, None], dt=DT_SB)
best = grid.loc[grid["crps"].idxmin()]
h_star, K_star = float(best["h"]), (None if np.isnan(best["K"]) else int(best["K"]))
print(f"daily return std {s:.4f}; selected by held-out CRPS: h = {h_star:.4f}, K = {K_star or 'whole past'}")
euler = generate(R_tr, args.paths, dt=DT_SB, h=H_SB, n_euler=NPI, seed=1, batch_size=250)
tuned = generate_exact(R_tr, args.paths, h=h_star, dt=DT_SB, window=K_star, seed=2)
sources = {
    "data windows": (R_tr, S_tr, None),
    "SBTS Algorithm 1 (official settings)": (euler.paths, np.exp(np.cumsum(euler.paths, axis=1)), euler),
    "SBTS exact, selected (h, K)": (tuned.paths, np.exp(np.cumsum(tuned.paths, axis=1)), tuned),
}

# ---- diagnostics and hedging ----------------------------------------------------------------
var_data = R_tr[:, 1:].var()
dcr_ref = np.median(distance_to_closest_record(R_tr, R_va))
epochs_for = lambda n: int(np.clip(np.ceil(2400 * 256 / n), 30, 400))  # noqa: E731  about 2400 Adam steps
rows = []
for label, (R, S, res) in sources.items():
    r = R[:, 1:]
    rv = np.sqrt(252 / N * np.sum(r**2, axis=1))
    dh = DeepHedger(seed=0)
    dh.fit(S, S_va, epochs=epochs_for(len(S)), seed=0)
    pnl = dh.pnl(S_te)
    rows.append({
        "training set": label,
        "variance / data": r.var() / var_data,
        "excess kurtosis": kurtosis(r.ravel()),
        "std of realised vol (%)": 100 * rv.std(),
        "ESS at the last date": np.nan if res is None else res.ess[:, -1].mean(),
        "DCR / DCR of validation windows": np.nan if res is None else np.median(distance_to_closest_record(R_tr, R)) / dcr_ref,
        "premium (%)": 100 * dh.premium,
        "test PnL mean (%)": 100 * pnl.mean(),
        "test PnL std (%)": 100 * pnl.std(),
        "test RMSE (%)": 100 * np.sqrt(np.mean(pnl**2)),
    })
df = pd.DataFrame(rows).set_index("training set")
out = pathlib.Path(__file__).resolve().parents[1] / "results" / "real"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"tab_real_{name}.csv")
print(df.round(3).T.to_string())
print(f"saved {out / f'tab_real_{name}.csv'}")
