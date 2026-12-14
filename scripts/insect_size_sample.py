"""
Frames for a manual check of insect sizes over a whole track.

Tests whether the shape change over the frames of an insect gives its size: the longest
extent without legs (``legFreeLength``: opening of the mask that removes legs and
antennae) should be about the wing span (2 FWL plus the thorax) when the wings are
spread, the shortest about the body length when they are folded. For insects of the
frame sample of scripts/fwl_manual_sample.py whose forewing was measured, four frames
of the sizing camera are drawn: longest and shortest leg-free extent (fragments below
half the median Dmax of the insect excluded), longest Dmax and one random frame. The
frames of an insect are shuffled, the key with the selection reason and the automatic
lengths is kept apart from the images (blind measurement).

    python scripts/insect_size_sample.py config/auwald_insects.yaml FRAMEDIR MANUALDIR OUTDIR N

FRAMEDIR is the output of scripts/fwl_manual_sample.py, MANUALDIR holds its manual
measurements (one JSON per frame), N insects are drawn.
"""

import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import xarray as xr
from VISSSlib import tools

from body_opening_eval import trackFrames
from visssinsects import config as cfgModule, paths

# diameter [px] of the ellipse that opens legs and antennae (2-3 px wide) away
LEG_OPENING_PX = 5


def feret(mask):
    """Longest and shortest caliper width [px] of the largest component of a mask."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n < 2:
        return np.nan, np.nan
    k = 1 + np.argmax(st[1:, 4])
    pts = np.argwhere(lab == k)[:, ::-1].astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    if len(hull) < 2:
        return 1.0, 1.0
    longest = np.sqrt(((hull[:, None] - hull[None]) ** 2).sum(-1)).max() + 1
    shortest = np.inf
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        if np.hypot(*e) == 0:
            continue
        proj = hull @ (np.array([-e[1], e[0]]) / np.hypot(*e))
        shortest = min(shortest, proj.max() - proj.min() + 1)
    return longest, shortest


def legFreeLength(mask, size=LEG_OPENING_PX):
    """Longest extent [px] of the mask after an opening that removes legs."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return feret(cv2.morphologyEx((mask > 0).astype(np.uint8), cv2.MORPH_OPEN, kernel))[
        0
    ]


def main():
    configFile, frameDir, manualDir, outDir, nInsects = sys.argv[1:6]
    config = cfgModule.readSettings(configFile)
    mmPerPx = 1e-3 / config.calibration.slope
    rng = np.random.default_rng(20241215)
    key = pd.read_parquet(os.path.join(frameDir, "key.parquet"))
    measured = [
        os.path.splitext(os.path.basename(f))[0]
        for f in glob.glob(os.path.join(manualDir, "*.json"))
        if json.load(open(f)).get("status") == "measured"
    ]
    key = key[key["id"].isin(measured)]
    key = key.iloc[rng.permutation(len(key))[: int(nInsects)]]
    os.makedirs(os.path.join(outDir, "images"), exist_ok=True)
    frames, rows = [], []
    for day, g in key.groupby("day"):
        with xr.open_dataset(
            paths.levelFile(config, "level3insects", "both", day)
        ) as ds:
            ins = ds.drop_dims("interval").to_dataframe().reset_index()
        ins = ins.set_index("insect_id")
        det = {r: trackFrames(config, r, day) for r in ("leader", "follower")}
        archives = {}
        for _, k in g.iterrows():
            insect = ins.loc[k["insect_id"]]
            role = k["role"]
            ids = str(insect[f"{role}_track"]).split(";")
            cand = det[role][det[role]["track_global"].isin(ids)].reset_index(drop=True)
            imgs, L0, L5 = [], [], []
            for _, d in cand.iterrows():
                if d["archive"] not in archives:
                    archives[d["archive"]] = tools.imageZipFile(d["archive"], mode="r")
                im = archives[d["archive"]].extractnpy("%07i" % d["pid"])
                imgs.append(im[..., 0])
                L0.append(feret(im[..., 1] > 0)[0])
                L5.append(legFreeLength(im[..., 1]))
            L0, L5 = np.array(L0), np.array(L5)
            whole = L0 >= 0.5 * np.median(L0)  # no fragments
            L5w = np.where(whole & np.isfinite(L5), L5, np.nan)
            pick = {
                "maxLegFree": int(np.nanargmax(L5w)),
                "minLegFree": int(np.nanargmin(L5w)),
                "maxDmax": int(np.nanargmax(L0)),
            }
            rest = [j for j in range(len(cand)) if j not in pick.values() and whole[j]]
            if rest:
                pick["random"] = int(rng.choice(rest))
            # one image per frame; a frame picked for several reasons keeps all of them
            reasons = {}
            for reason, j in pick.items():
                reasons.setdefault(j, []).append(reason)
            insectNo = len({r["insect"] for r in rows})
            order = rng.permutation(len(reasons))
            for slot, (j, why) in zip(order, reasons.items()):
                reason = ";".join(why)
                fid = f"i{insectNo:02d}_{slot}"
                cv2.imwrite(os.path.join(outDir, "images", f"{fid}.png"), imgs[j])
                frames.append(
                    {
                        "id": fid,
                        "insect": insectNo,
                        "slot": int(slot),
                        "file": f"images/{fid}.png",
                        "width": int(imgs[j].shape[1]),
                        "height": int(imgs[j].shape[0]),
                        "mmPerPx": mmPerPx,
                    }
                )
                rows.append(
                    {
                        "id": fid,
                        "insect": insectNo,
                        "frameSampleId": k["id"],
                        "insect_id": k["insect_id"],
                        "day": day,
                        "role": role,
                        "pid": int(cand.loc[j, "pid"]),
                        "reason": reason,
                        "legFree_mm": L5[j] * mmPerPx,
                        "Dmax_mm": L0[j] * mmPerPx,
                        "insect_legFree_max_mm": np.nanmax(L5w) * mmPerPx,
                        "insect_legFree_q90_mm": np.nanquantile(L5w, 0.9) * mmPerPx,
                        "insect_legFree_min_mm": np.nanmin(L5w) * mmPerPx,
                        "insect_legFree_q10_mm": np.nanquantile(L5w, 0.1) * mmPerPx,
                        "insect_Dmax_max_mm": np.nanmax(L0) * mmPerPx,
                        "L3_FWL": insect["FWL"],
                        "L3_body_length": insect["body_length"],
                        "nFrames": len(cand),
                    }
                )
        print(day, len(g), flush=True)
    frames.sort(key=lambda f: (f["insect"], f["slot"]))
    with open(os.path.join(outDir, "frames.json"), "w") as f:
        json.dump(frames, f)
    pd.DataFrame(rows).to_parquet(os.path.join(outDir, "key.parquet"))
    print(len(frames), "frames of", len({f["insect"] for f in frames}), "insects")


if __name__ == "__main__":
    main()
