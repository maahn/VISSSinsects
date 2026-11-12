"""
Regression check of the new insect detection against the original ``data_level2detect``.

Selects 10-min intervals (spread over the season and the time of day, plus some of the
case studies of the original author), runs `visssinsects.detection.detectInsects` for
leader and follower and compares with the old files: number of particles, 10th/50th/90th
percentile of Dmax, area, FWL and body length, fraction of NaN and zero FWL, and the
fraction of old particles that are found again (same frame, centroid within 20 pixel).

The new files are not written (``writeNc=False``); meta data files go to a scratch
directory. Output: ``comparison.csv`` and ``comparison.md`` in ``--outdir``.

Usage::

    python scripts/compare_legacy_detection.py --n 20 --jobs 16
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import pandas as pd

OLD_DIR = "/projekt1/ag_maahn/data_obs_nobackup/auwald/insects/data_level2detect"
CSV = os.path.join(
    os.path.dirname(__file__),
    "..",
    "legacy",
    "outputs",
    "auwald_level0_insects_datetime.csv",
)
# case studies of the original author (legacy/notebooks_code/detectionlv2Auwald.py)
CASESTUDY_DATES = [
    "20240912",
    "20240918",
    "20240820",
    "20240616",
    "20240706",
    "20240924",
    "20240914",
    "20240612",
]
VARIABLES = ["Dmax", "area", "FWL", "body_length"]
CAMERAS = ["leader", "follower"]


def oldFile(case, camera):
    """File name of the old level2detect file of a case (camera = config.leader/follower)."""
    date = case[:8]
    return (
        f"{OLD_DIR}/{date[:4]}/{date[4:6]}/{date[6:]}/"
        f"level2detect_V1.0.0_auwald_visss01_visss_{camera}_{case}.nc"
    )


def hasLevel0(config, case):
    """True if level 0 video files exist for the case and a camera that has an old file."""
    import VISSSlib

    for camera in (config.leader, config.follower):
        if os.path.isfile(oldFile(case, camera)):
            ff = VISSSlib.files.FindFiles(case, camera, config)
            if len(ff.listFiles("level0")) > 0 and len(ff.listFiles("level0txt")) > 0:
                return True
    return False


def selectCases(config, n, seed):
    """Pick n cases with an old file: all case study dates once, rest stratified."""
    rows = []
    with open(CSV) as f:
        for row in csv.reader(f):
            for t in row[1:]:
                case = row[0].replace("-", "") + "-" + t
                if os.path.isfile(oldFile(case, config.leader)) or os.path.isfile(
                    oldFile(case, config.follower)
                ):
                    rows.append(case)
    df = pd.DataFrame({"case": rows})
    df["date"] = df.case.str[:8]
    df["month"] = df.case.str[4:6].astype(int)
    df["hour"] = df.case.str[9:11].astype(int)
    df["tod"] = pd.cut(
        df.hour,
        [-1, 5, 11, 17, 24],
        labels=["night", "morning", "afternoon", "evening"],
    )
    rng = np.random.default_rng(seed)
    chosen = []
    for date in CASESTUDY_DATES:
        sub = df[df.date == date].sample(
            frac=1, random_state=int(rng.integers(1 << 30))
        )
        for case in sub.case:
            if hasLevel0(config, case):
                chosen.append(case)
                break
    # stratify the rest over month x time of day
    rest = df[~df.case.isin(chosen)]
    groups = [g for _, g in rest.groupby(["month", "tod"], observed=True)]
    rng.shuffle(groups)
    gi = 0
    while len(chosen) < n and groups:
        g = groups[gi % len(groups)]
        c = g.case.iloc[rng.integers(len(g))]
        if c not in chosen and hasLevel0(config, c):
            chosen.append(c)
        gi += 1
        if gi > 50 * n:
            break
    return sorted(chosen)


def quantiles(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [np.nan] * 3
    return list(np.percentile(x, [10, 50, 90]))


def summarize(ds, prefix):
    out = {f"n_{prefix}": 0 if ds is None else int(ds.sizes["pid"])}
    for var in VARIABLES:
        q = quantiles([]) if ds is None else quantiles(ds[var].values)
        for name, val in zip(["p10", "p50", "p90"], q):
            out[f"{var}_{name}_{prefix}"] = val
    if ds is not None and ds.sizes["pid"] > 0:
        fwl = ds["FWL"].values.astype(float)
        out[f"FWLnan_{prefix}"] = float(np.mean(~np.isfinite(fwl)))
        out[f"FWLzero_{prefix}"] = float(np.mean(fwl == 0))
    else:
        out[f"FWLnan_{prefix}"] = np.nan
        out[f"FWLzero_{prefix}"] = np.nan
    return out


def matchFraction(old, new, maxDist=20):
    """Fraction of old particles with a new one in the same frame within maxDist pixel."""
    if old is None or new is None or old.sizes["pid"] == 0:
        return np.nan
    oRec = old["record_id"].values
    nRec = new["record_id"].values
    oPos = old["position_centroid"].values.astype(float)
    nPos = new["position_centroid"].values.astype(float)
    found = 0
    for rec, pos in zip(oRec, oPos):
        sel = nRec == rec
        if sel.any() and np.min(np.hypot(*(nPos[sel] - pos).T)) <= maxDist:
            found += 1
    return found / len(oRec)


def runOne(case, which, scratch, configFile):
    """Run the new detection for one case and camera and compare with the old file."""
    import xarray as xr
    from loguru import logger

    import VISSSlib
    from visssinsects.config import readSettings
    from visssinsects.detection import detectInsects

    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    config = readSettings(configFile)
    # meta data files are written here, never into the real output tree
    config.pathOut = os.path.join(scratch, "{level}")
    config.pathTmp = os.path.join(scratch, "{level}")
    config.pathQuicklooks = os.path.join(scratch, "quicklooks_{level}")
    camera = config[which]
    row = {"case": case, "camera": which}

    ff = VISSSlib.files.FindFiles(case, camera, config)
    if len(ff.listFiles("level0txt")) == 0 or len(ff.listFiles("level0")) == 0:
        row["status"] = "no level0"
        return row
    old = None
    if os.path.isfile(oldFile(case, camera)):
        old = xr.open_dataset(oldFile(case, camera)).load()
    t0 = time.time()
    try:
        new = detectInsects(
            ff.listFiles("level0")[0], config, writeNc=False, skipExisting=False
        )
    except Exception as e:  # report and go on
        row["status"] = f"error {type(e).__name__}: {e}"
        return row
    row["time_s"] = time.time() - t0
    if isinstance(new, tuple):
        new = new[0]
    row["status"] = "ok" if old is not None else "no old file"
    row.update(summarize(old, "old"))
    row.update(summarize(new, "new"))
    row["old_found_again"] = matchFraction(old, new)
    if old is not None and new is not None and old.sizes["pid"] > 0:
        # the old level2detect files were made only for selected frames (those of
        # insects found in the matching), so compare in the frames of the old file
        frames = np.unique(old.record_id.values)
        row["old_n_frames"] = len(frames)
        row["new_n_frames"] = len(np.unique(new.record_id.values))
        newWin = new.isel(pid=np.isin(new.record_id.values, frames))
        row.update(summarize(newWin, "newwin"))
        row["newwin_found_in_old"] = matchFraction(newWin, old)
    return row


def mdTable(df):
    """Markdown table without extra dependencies."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        lines.append(
            "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        )
    return "\n".join(lines)


def writeMarkdown(df, fname):
    ok = df[df.status == "ok"]
    lines = ["# Comparison with the original level2detect", ""]
    lines.append(
        f"{len(ok)} camera intervals compared (of {len(df)} runs). "
        f"Particles old: {int(ok.n_old.sum())}, new: {int(ok.n_new.sum())}, "
        f"new in the frames of the old file: {int(ok.n_newwin.sum())}. "
        f"Mean runtime per interval {df.time_s.mean():.0f} s.\n"
    )
    cols = [
        "case",
        "camera",
        "n_old",
        "n_new",
        "n_newwin",
        "old_found_again",
        "newwin_found_in_old",
        "time_s",
    ]
    for var in VARIABLES:
        cols += [f"{var}_p50_old", f"{var}_p50_newwin", f"{var}_p50_new"]
    cols += ["FWLnan_old", "FWLnan_newwin", "FWLnan_new", "FWLzero_old", "FWLzero_new"]
    lines.append(mdTable(ok.reindex(columns=cols).round(3)))
    lines.append("")
    lines.append("Quantiles (p10/p50/p90) of all variables are in comparison.csv.")
    bad = df[df.status != "ok"]
    if len(bad):
        lines += ["", "Not compared:", ""]
        lines.append(mdTable(bad[["case", "camera", "status"]]))
    with open(fname, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20, help="number of 10-min intervals")
    parser.add_argument(
        "--jobs", type=int, default=16, help="parallel processes (max 16)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--config", default=os.path.join(here, "..", "config", "auwald_insects.yaml")
    )
    parser.add_argument("--outdir", default=os.path.join(here, "output"))
    parser.add_argument(
        "--scratch", default=None, help="meta data dir, default OUTDIR/scratch"
    )
    args = parser.parse_args()
    from joblib import Parallel, delayed

    from visssinsects.config import readSettings

    os.makedirs(args.outdir, exist_ok=True)
    scratch = args.scratch or os.path.join(args.outdir, "scratch")
    config = readSettings(args.config)
    cases = selectCases(config, args.n, args.seed)
    print("cases", cases)
    jobs = [(c, w) for c in cases for w in CAMERAS]
    rows = Parallel(n_jobs=min(args.jobs, 16))(
        delayed(runOne)(c, w, scratch, args.config) for c, w in jobs
    )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.outdir, "comparison.csv"), index=False)
    writeMarkdown(df, os.path.join(args.outdir, "comparison.md"))
    print(
        df[["case", "camera", "status", "n_old", "n_new", "old_found_again", "time_s"]]
    )


if __name__ == "__main__":
    main()
