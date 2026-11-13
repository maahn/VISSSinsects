"""
Evaluate the statistic that turns the forewing lengths of the frames into one FWL.

For every insect of every day, the valid FWL values of its frames (`level3.validLengths`)
are reduced with several quantiles (1 = maximum, the original choice), for both
cameras together and for each camera alone. The result is one parquet file per day,
analysed by ``--analyse``.

    python scripts/fwl_quantile.py config/auwald_insects.yaml OUTDIR --jobs 32
    python scripts/fwl_quantile.py config/auwald_insects.yaml OUTDIR --analyse
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from visssinsects import config as cfgModule
from visssinsects import level3

QUANTILES = [0.5, 0.75, 0.9, 1.0]


def qName(q):
    return "max" if q >= 1 else f"q{int(round(100 * q))}"


def evaluateDay(configFile, outdir, day):
    config = cfgModule.readSettings(configFile)
    rows = []
    for group in level3.insectGroups(level3.dayFiles(config, day)):
        dets = group["detections"]
        feat = level3.insectFeatures(dets, group["frames"], config)
        row = {
            "interval_start": group["rows"]["interval"].min(),
            "start_time": feat["start_time"],
            "enough_frames": feat["enough_frames"],
            "sharp": feat["sharp"],
            "Dmax_max": feat["Dmax_max"],
            "blur_median": feat["blur_median"],
        }
        _, fwl = level3.validLengths(dets, config)
        row["n_FWL"] = len(fwl)
        for q in QUANTILES:
            row[f"FWL_{qName(q)}"] = level3.lengthStatistic(fwl, q)
        for role, det in zip(group["roles"], dets):
            _, fwlRole = level3.validLengths([det], config)
            row[f"n_FWL_{role}"] = len(fwlRole)
            for q in QUANTILES:
                row[f"FWL_{role}_{qName(q)}"] = level3.lengthStatistic(fwlRole, q)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_parquet(os.path.join(outdir, f"fwl_{day}.parquet"))
    return day, len(out)


def analyse(configFile, outdir):
    """Print the comparison of the quantiles."""
    from scipy.stats import spearmanr

    config = cfgModule.readSettings(configFile)
    files = sorted(glob.glob(os.path.join(outdir, "fwl_*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    s = df[df["enough_frames"] & df["sharp"]].copy()
    print(f"{len(files)} days, {len(df)} insects, {len(s)} sharp level 3")
    names = [qName(q) for q in QUANTILES]

    print("\n1. distribution of FWL [mm] (sharp level 3)")
    print(s[[f"FWL_{n}" for n in names]].describe(percentiles=[0.1, 0.5, 0.9]).round(2))

    print("\n2. leader vs follower (matched, >= 3 valid frames per camera)")
    both = s[(s.get("n_FWL_leader", 0) >= 3) & (s.get("n_FWL_follower", 0) >= 3)]
    for n in names:
        a, b = both[f"FWL_leader_{n}"], both[f"FWL_follower_{n}"]
        logr = np.abs(np.log(a / b))
        rho = spearmanr(a, b).statistic
        print(
            f"   {n:4s} n={len(both)} median |ln(L/F)|={np.median(logr):.3f} "
            f"share within 20%={np.mean(logr < np.log(1.2)):.2f} rho={rho:.2f}"
        )

    print("\n3. dependence on the number of valid frames (median FWL by n_FWL class)")
    bins = [1, 3, 6, 11, 21, 51, 10000]
    cls = pd.cut(s["n_FWL"], bins, right=False)
    tab = s.groupby(cls, observed=True)[[f"FWL_{n}" for n in names]].median()
    tab["n"] = s.groupby(cls, observed=True).size()
    print(tab.round(2))
    for n in names:
        rho = spearmanr(s["n_FWL"], s[f"FWL_{n}"], nan_policy="omit").statistic
        print(f"   {n:4s} rho(n_FWL, FWL)={rho:.2f}")
    # ratio to the same quantile of a random subsample of 5 frames is not available
    # here; the n_FWL dependence above shows the sampling bias of the maximum.

    print("\n4. FWL relative to Dmax_max (share > 0.8)")
    for n in names:
        r = s[f"FWL_{n}"] / s["Dmax_max"]
        print(f"   {n:4s} median {r.median():.2f}, > 0.8: {np.mean(r > 0.8):.3f}")

    out = os.path.join(outdir, "fwl_all.parquet")
    df.to_parquet(out)
    print(f"\nwrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("outdir")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--analyse", action="store_true")
    args = parser.parse_args()
    if args.analyse:
        analyse(args.config, args.outdir)
        return
    os.makedirs(args.outdir, exist_ok=True)
    config = cfgModule.readSettings(args.config)
    start, end = [pd.Timestamp(str(d)) for d in config.insects.period]
    days = [d.strftime("%Y%m%d") for d in pd.date_range(start, end)]
    days = [d for d in days if level3.dayFiles(config, d)]
    results = Parallel(n_jobs=args.jobs)(
        delayed(evaluateDay)(args.config, args.outdir, d) for d in days
    )
    print(f"{len(results)} days, {sum(n for _, n in results)} insects")


if __name__ == "__main__":
    main()
