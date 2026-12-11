"""
Effect of the opening of the body mask (bodywing ``bodyOpening``) on matched sharp insects.

For every matched sharp level 3 insect of the given days, body length and FWL of every
frame are recomputed from the stored images for several opening sizes (fraction of the
thickness of the dark mask, `bodywing.openBody`) and reduced per camera with the level 3 quantile. The
two cameras see the same insect, so their agreement measures the quality of the split.

    python scripts/body_opening_eval.py config/auwald_insects.yaml OUT.parquet DAY [DAY ...]
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from VISSSlib import tools

from visssinsects import (
    bodywing,
    config as cfgModule,
    detection,
    level3,
    paths,
    quicklooks,
)

# opening sizes (fraction of the thickness of the dark mask); keyword arguments of
# bodywing.bodyWingFeatures per variant
VARIANTS = {v: {"bodyOpening": v or None} for v in (0, 0.4, 0.6, 0.8)}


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


def evaluateDay(configFile, day, variants=VARIANTS):
    config = cfgModule.readSettings(configFile)
    slope = config.calibration.slope
    mmPerPx = 1e-3 / slope
    s3 = config.insects.level3
    q = s3.lengthQuantile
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
            values = {(v, k): [] for v in variants for k in ("FWL", "body_length")}
            for _, d in det.iterrows():
                if d["archive"] not in archives:
                    archives[d["archive"]] = tools.imageZipFile(d["archive"], mode="r")
                im = archives[d["archive"]].extractnpy("%07i" % d["pid"])
                img, mask = im[..., 0], im[..., 1]
                crop = img.copy()
                crop[mask == 0] = 255
                dmax = d["Dmax"] * mmPerPx
                for v, kwargs in variants.items():
                    # variants without bodyOpening use that of the settings
                    kwargs = {"bodyOpening": detection.bodyOpening(config), **kwargs}
                    f = bodywing.bodyWingFeatures(crop, mask, None, slope, **kwargs)
                    fwl, bl = f["FWL"], f["body_length"]
                    if np.isfinite(fwl) and 0 < fwl <= dmax and fwl < s3.maxFWL:
                        values[(v, "FWL")].append(fwl)
                    if np.isfinite(bl) and 0 < bl <= dmax:
                        values[(v, "body_length")].append(bl)
            for (v, k), vals in values.items():
                row[f"{role}_{k}_{v}"] = level3.lengthStatistic(np.array(vals), q)
                row[f"{role}_{k}_{v}_n"] = len(vals)
            row[f"{role}_frames"] = len(det)
        rows.append(row)
    return pd.DataFrame(rows)


def summary(df, variants=VARIANTS):
    out = {}
    for v in variants:
        for k in ("FWL", "body_length"):
            L, F = df[f"leader_{k}_{v}"], df[f"follower_{k}_{v}"]
            both = np.isfinite(L) & np.isfinite(F)
            logr = np.abs(np.log(L[both] / F[both]))
            frac = (df[f"leader_{k}_{v}_n"] + df[f"follower_{k}_{v}_n"]).sum() / (
                df["leader_frames"] + df["follower_frames"]
            ).sum()
            out[(v, k)] = {
                "frames_with_value": frac,
                "insects_both_cameras": both.mean(),
                "median_abs_ln_LF": np.median(logr),
                "within_20pc": np.mean(logr < np.log(1.2)),
                "rho_LF": pd.Series(L[both]).corr(F[both], method="spearman"),
                "median_mm": np.nanmedian(np.r_[L, F]),
            }
    return pd.DataFrame(out).T


def main(variants=VARIANTS):
    configFile, out, days = sys.argv[1], sys.argv[2], sys.argv[3:]
    parts = Parallel(n_jobs=len(days))(
        delayed(evaluateDay)(configFile, d, variants) for d in days
    )
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(out)
    print(f"{len(df)} matched sharp insects on {len(days)} days")
    pd.set_option("display.width", 200)
    print(summary(df, variants).round(3).to_string())


if __name__ == "__main__":
    main()
