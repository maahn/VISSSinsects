"""
Sample of frames for a manual check of the forewing length (FWL).

Draws random frames of sharp level 3 insects in the common observation volume
(``analysis.addSampleFlags``) of the given days, from the camera that level 3 sizes them
with (``size_camera``, the sharper one), and writes, per frame, the image (PNG, no mask, no lines) for the manual measurement and a key with
the automatic FWL and its line for every variant of scripts/wing_opening_eval.py. The
key is kept apart from the images so that the measurement is blind. Only frames for
which at least one variant gives an FWL are drawn.

    python scripts/fwl_manual_sample.py config/auwald_insects.yaml OUTDIR N DAY [DAY ...]

N frames per day; OUTDIR gets ``images/*.png``, ``frames.json`` (what the measuring
page needs: file, size, mm per pixel) and ``key.parquet`` (the automatic results).
"""

import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import xarray as xr
from VISSSlib import tools

from body_opening_eval import trackFrames
from visssinsects import analysis, bodywing, config as cfgModule, detection, paths
from wing_opening_eval import VARIANTS


def automaticFWL(img, mask, config):
    """FWL (mm) and line ((tip, vertex) in pixels) of every variant for one frame."""
    slope = config.calibration.slope
    crop = img.copy()
    crop[mask == 0] = 255
    out = {}
    for v, kwargs in VARIANTS.items():
        kwargs = {"bodyOpening": detection.bodyOpening(config), **kwargs}
        g = bodywing.bodyWingGeometry(crop, mask, slope, **kwargs)
        fwl, line = np.nan, None
        if g is not None:
            fwl = g["features"]["FWL"]
            line = g["fwlLine"]
        out[v] = (fwl, line)
    return out


def main():
    configFile, outDir, nPerDay, days = (
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]),
        sys.argv[4:],
    )
    config = cfgModule.readSettings(configFile)
    s3 = config.insects.level3
    mmPerPx = 1e-3 / config.calibration.slope
    os.makedirs(os.path.join(outDir, "images"), exist_ok=True)
    rng = np.random.default_rng(20241214)
    frames, key = [], []
    for day in days:
        with xr.open_dataset(
            paths.levelFile(config, "level3insects", "both", day)
        ) as ds:
            ins = ds.drop_dims("interval").to_dataframe().reset_index()
        ins = analysis.addSampleFlags(ins, config)
        ins = ins[
            ins["enough_frames"].astype(bool)
            & ins["sharp"].astype(bool)
            & ins["in_volume"].astype(bool)
        ]
        det = {r: trackFrames(config, r, day) for r in ("leader", "follower")}
        archives = {}
        n = 0
        for i in rng.permutation(len(ins)):
            if n >= nPerDay:
                break
            insect = ins.iloc[i]
            # level 3 measures FWL on the sharper camera only
            role = insect["size_camera"]
            ids = str(insect[f"{role}_track"]).split(";")
            cand = det[role][det[role]["track_global"].isin(ids)]
            # one random frame of the insect with an FWL in at least one variant
            for j in rng.permutation(len(cand))[:10]:
                d = cand.iloc[j]
                if d["archive"] not in archives:
                    archives[d["archive"]] = tools.imageZipFile(d["archive"], mode="r")
                im = archives[d["archive"]].extractnpy("%07i" % d["pid"])
                img, mask = im[..., 0], im[..., 1]
                auto = automaticFWL(img, mask, config)
                dmax = d["Dmax"] * mmPerPx
                valid = {
                    v: (
                        f
                        if np.isfinite(f) and 0 < f <= dmax and f < s3.maxFWL
                        else np.nan
                    )
                    for v, (f, _) in auto.items()
                }
                if not np.isfinite(list(valid.values())).any():
                    continue
                fid = f"{day}_{n:03d}"
                cv2.imwrite(os.path.join(outDir, "images", f"{fid}.png"), img)
                frames.append(
                    {
                        "id": fid,
                        "file": f"images/{fid}.png",
                        "width": int(img.shape[1]),
                        "height": int(img.shape[0]),
                        "mmPerPx": mmPerPx,
                    }
                )
                row = {
                    "id": fid,
                    "day": day,
                    "insect_id": insect["insect_id"],
                    "role": role,
                    "archive": d["archive"],
                    "pid": int(d["pid"]),
                    "Dmax_mm": dmax,
                }
                for v, (f, line) in auto.items():
                    row[f"FWL_{v}"] = valid[v]
                    row[f"FWLraw_{v}"] = f
                    row[f"line_{v}"] = (
                        None
                        if line is None
                        else [float(c) for p in line for c in p]  # tx, ty, vx, vy
                    )
                key.append(row)
                n += 1
                break
        print(day, n, flush=True)
    order = rng.permutation(len(frames))
    frames = [frames[k] for k in order]
    with open(os.path.join(outDir, "frames.json"), "w") as f:
        json.dump(frames, f)
    pd.DataFrame(key).to_parquet(os.path.join(outDir, "key.parquet"))
    print(len(frames), "frames")


if __name__ == "__main__":
    main()
