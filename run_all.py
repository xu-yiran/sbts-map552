"""Regenerate every figure, table and number of the report and of the slides.

    python run_all.py            full run (about 65 minutes on an Apple M1 Max), outputs in results/
    python run_all.py --quick    smaller samples (a few minutes), outputs in results_quick/:
                                 checks the pipeline without touching the numbers of the report
    python run_all.py --only exp01_ar_toy exp04_validation      run some scripts only

Each script of experiments/ can also be run on its own (same --quick option).
"""
import argparse
import json
import pathlib
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
SCRIPTS = ["exp01_ar_toy", "exp02_garch", "exp03_fbm", "exp04_validation", "exp05_dimension", "exp06_hedging",
           "exp07_robustness"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", nargs="*", help="run only these scripts, e.g. --only exp01_ar_toy")
    args = parser.parse_args()
    timings = {}
    for name in args.only or SCRIPTS:
        cmd = [sys.executable, str(ROOT / "experiments" / f"{name}.py")] + (["--quick"] if args.quick else [])
        print(f"=== {name} ===", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True, cwd=ROOT)
        timings[name] = round(time.time() - t0, 1)
    import numpy
    import pandas
    import scipy
    import matplotlib

    manifest = dict(
        quick=args.quick, timings_seconds=timings, total_seconds=round(sum(timings.values()), 1),
        python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
        pandas=pandas.__version__, matplotlib=matplotlib.__version__, platform=platform.platform(),
    )
    out = ROOT / ("results_quick" if args.quick else "results")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))
