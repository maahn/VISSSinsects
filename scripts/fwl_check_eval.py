"""
Effect of the geometric FWL line check (bodywing.checkFWLLine) on matched sharp insects.

For every matched sharp level 3 insect of the given days, the FWL of every frame is
recomputed from the stored images with and without the check, and reduced per camera
with the level 3 quantile. Prints the share of insects with an FWL, the agreement of the
two cameras and the FWL distribution.

    python scripts/fwl_check_eval.py config/auwald_insects.yaml OUT.parquet DAY [DAY ...]
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from VISSSlib import tools

from visssinsects import bodywing, config as cfgModule, level3, paths, quicklooks


def trackFrames(config, role, day):
    """pid, Dmax, archive and global track id of all detections of a day and camera."""
    tab = paths.listIntervalFiles(
        config, "level2track", config[role], day, byInterval=True
    )
    rows = []
    for fname in tab["fname"]:
        with xr.open_dataset(fname) as ds:
            names = dict(zip(ds["track"].values.tolist(), ds["track_global"].values))
            rows.append(
                pd.DataFrame(
                    {
                        "track_global": [names[t] for t in ds["track_id"].values],
                        "pid": ds["pid"].values,
                        "Dmax": ds["Dmax"].values,
                        "archive": quicklooks._imageArchive(fname, config),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def evaluateDay(configFile, day):
    config = cfgModule.readSettings(configFile)
    slope = config.calibration.slope
    mmPerPx = 1e-3 / slope
    check = dict(config.insects.detection.fwlLineCheck)
    q = config.insects.level3.lengthQuantile
    with xr.open_dataset(paths.levelFile(config, "level3insects", "both", day)) as ds:
        ins = ds.drop_dims("interval").to_dataframe().reset_index()
    ins = ins[
        ins["enough_frames"].astype(bool)
        & ins["sharp"].astype(bool)
        & (ins["camera"] == "both")
    ]
    frames = {r: trackFrames(config, r, day) for r in ("leader", "follower")}
    archives, rows = {}, []
    for _, insect in ins.iterrows():
        row = {"insect_id": insect["insect_id"], "day": day}
        for role in ("leader", "follower"):
            ids = str(insect[f"{role}_track"]).split(";")
            det = frames[role][frames[role]["track_global"].isin(ids)]
            values = {"legacy": [], "check": []}
            for _, d in det.iterrows():
                if d["archive"] not in archives:
                    archives[d["archive"]] = tools.imageZipFile(d["archive"], mode="r")
                im = archives[d["archive"]].extractnpy("%07i" % d["pid"])
                img, mask = im[..., 0], im[..., 1]
                crop = img.copy()
                crop[mask == 0] = 255
                dmax = d["Dmax"] * mmPerPx
                for name, lc in (("legacy", None), ("check", check)):
                    f = bodywing.bodyWingFeatures(crop, mask, None, slope, lc)["FWL"]
                    if np.isfinite(f) and 0 < f <= dmax and f < 25:
                        values[name].append(f)
            for name in values:
                v = np.array(values[name])
                row[f"{role}_{name}"] = level3.lengthStatistic(v, q)
                row[f"{role}_{name}_n"] = len(v)
            row[f"{role}_frames"] = len(det)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    configFile, out, days = sys.argv[1], sys.argv[2], sys.argv[3:]
    parts = Parallel(n_jobs=len(days))(
        delayed(evaluateDay)(configFile, d) for d in days
    )
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out)
    print(f"{len(df)} matched sharp insects on {len(days)} days")
    for name in ("legacy", "check"):
        L, F = df[f"leader_{name}"], df[f"follower_{name}"]
        has = np.isfinite(L) | np.isfinite(F)
        both = np.isfinite(L) & np.isfinite(F)
        logr = np.abs(np.log(L[both] / F[both]))
        frac = (df[f"leader_{name}_n"] + df[f"follower_{name}_n"]).sum() / (
            df["leader_frames"] + df["follower_frames"]
        ).sum()
        print(
            f"{name:7s} frames with FWL {frac:.2f}; insects with FWL {has.mean():.2f}, "
            f"in both cameras {both.mean():.2f}; median |ln(L/F)| {np.median(logr):.3f}, "
            f"within 20 % {np.mean(logr < np.log(1.2)):.2f}, "
            f"rho {pd.Series(L[both]).corr(F[both], method='spearman'):.2f}; "
            f"median FWL {np.nanmedian(np.r_[L, F]):.2f} mm"
        )


if __name__ == "__main__":
    main()
