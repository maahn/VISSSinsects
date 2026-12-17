"""
Insects for a manual measurement of the largest forewing length (FWL) over the track.

The measuring page shows all frames of an insect (the valid frames of Level 3 in the
camera that sizes it, at most ``--max-frames`` spread evenly over the track); the person
picks the frame with the longest forewing and measures only that one. The largest
manual FWL calibrates ``insects.level3.legFree.toFWL`` (figures/calibration.py).

The set holds the insects measured before (``insects.ancillary.fwlManual``, measured
again with this protocol) and N new sharp insects of the analysis sample, drawn evenly
from bins of the logarithm of their FWL so that large insects are represented. The
order is shuffled, and the key (insect ids, automatic lengths) is written apart from
the images (blind measurement).

    python scripts/fwl_largest_sample.py config/auwald_insects.yaml OUTDIR KEYFILE N \\
        --cache SEASON.pkl

OUTDIR gets one PNG sheet per insect (its frames side by side in rows) and
``insects.json`` (what the measuring page needs: sheet, frame positions, mm per pixel).
"""

import argparse
import json
import os
import pickle

import cv2
import numpy as np
import pandas as pd
import xarray as xr
from VISSSlib import tools

from visssinsects import analysis, config as cfgModule, paths
from visssinsects.quicklooks import _imageArchive

N_BINS = 4  # bins of log FWL for the new insects
GAP = 4  # px between the frames of a sheet
PER_ROW = 8  # frames per row of a sheet


def trackFile(config, role, stamp):
    """Level 2 track file of one camera with the given time stamp."""
    import glob

    pattern = os.path.join(
        paths.levelDir(config, "level2track", stamp[:8]),
        f"level2track_*{config[role]}*_{stamp}.nc",
    )
    return glob.glob(pattern)[0]


def oldInsects(config, insects):
    """Season-table index of the insects of the earlier manual measurement."""
    manual = pd.read_csv(config.insects.ancillary.fwlManual)
    found = []
    for _, g in manual.groupby("insect"):
        r = g.iloc[0]
        with xr.open_dataset(trackFile(config, r.camera, r.interval)) as ds:
            tid = int(ds.track_id.values[ds.pid.values == r.pid][0])
        key = f"{r.interval}_{r.camera}_{tid}"
        tracks = insects[f"{r.camera}_track"]
        sub = tracks[tracks.str.contains(key, regex=False, na=False)]
        found.append(sub.index[sub.str.split(";").apply(lambda t: key in t)][0])
    return found


def frames(config, insect, maxFrames):
    """Valid frames (as in `level3.validLegFreeLengths`) of the sizing camera."""
    s = config.insects.level3.legFree
    mmPerPx = 1e-3 / config.calibration.slope
    role = insect["size_camera"]
    rows = []
    for key in str(insect[f"{role}_track"]).split(";"):
        stamp, _, tid = key.rsplit("_", 2)
        fname = trackFile(config, role, stamp)
        with xr.open_dataset(fname) as ds:
            sel = ds.track_id.values == int(tid)
            rows.append(
                pd.DataFrame(
                    {
                        "archive": _imageArchive(fname, config),
                        "pid": ds.pid.values[sel],
                        "time": ds.capture_time.values[sel],
                        "Dmax": ds.Dmax.values[sel].astype(float) * mmPerPx,
                        "legfree": ds.length_legfree.values[sel].astype(float),
                    }
                )
            )
    f = pd.concat(rows).sort_values("time").reset_index(drop=True)
    valid = (
        np.isfinite(f.legfree)
        & (f.Dmax >= s.fragmentFraction * np.nanmedian(f.Dmax))
        & (f.legfree >= s.legPieceFraction * f.Dmax)
    )
    f = f[valid].reset_index(drop=True)
    if len(f) > maxFrames:
        f = f.iloc[np.linspace(0, len(f) - 1, maxFrames).round().astype(int)]
    return f.reset_index(drop=True)


def sheet(f, archives):
    """All frames side by side in rows; returns the image and the frame boxes."""
    crops = []
    for _, r in f.iterrows():
        if r.archive not in archives:
            archives[r.archive] = tools.imageZipFile(r.archive, mode="r")
        crops.append(archives[r.archive].extractnpy("%07i" % r.pid)[..., 0])
    cw = max(c.shape[1] for c in crops)
    ch = max(c.shape[0] for c in crops)
    nRow = int(np.ceil(len(crops) / PER_ROW))
    nCol = min(len(crops), PER_ROW)
    out = np.full(
        (nRow * (ch + GAP) - GAP, nCol * (cw + GAP) - GAP), 128, dtype=np.uint8
    )
    boxes = []
    for k, c in enumerate(crops):
        y = (k // PER_ROW) * (ch + GAP)
        x = (k % PER_ROW) * (cw + GAP)
        out[y : y + c.shape[0], x : x + c.shape[1]] = c
        boxes.append([int(x), int(y), int(c.shape[1]), int(c.shape[0])])
    return out, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("outdir")
    parser.add_argument("keyfile")
    parser.add_argument("n", type=int, help="number of new insects")
    parser.add_argument("--cache", default=None, help="pickle of loadSeason")
    parser.add_argument("--max-frames", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--append-largest",
        type=int,
        default=0,
        help="instead: add N insects drawn from the --top largest FWL of the pool to "
        "an existing set in OUTDIR/KEYFILE (N positional is ignored)",
    )
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    config = cfgModule.readSettings(args.config)
    if args.cache:
        with open(args.cache, "rb") as fh:
            insects, intervals = pickle.load(fh)
    else:
        insects, intervals = analysis.loadSeason(config)
    rng = np.random.default_rng(args.seed)

    old = oldInsects(config, insects)
    usable = analysis.addUsableFlags(intervals, config)
    pool = analysis.analysisSample(insects, usable, config) & insects["sharp"].astype(
        bool
    )
    pool &= (insects["n_legfree"] >= 5).values & np.isfinite(insects["FWL"]).values
    pool[old] = False
    if args.append_largest:
        with open(os.path.join(args.outdir, "insects.json")) as fh:
            pagesOld = json.load(fh)
        keyOld = pd.read_parquet(args.keyfile)
        pool &= ~insects["insect_id"].isin(keyOld["insect_id"]).values
        top = insects[pool]["FWL"].nlargest(args.top).index
        new = list(rng.choice(top, args.append_largest, replace=False))
        write(
            config,
            insects,
            [("large", i) for i in new],
            args,
            len(pagesOld),
            pagesOld,
            keyOld,
        )
        return
    cand = insects[pool]
    logF = np.log(cand["FWL"])
    edges = np.quantile(logF, [0.01, 0.99])
    bins = np.clip(
        ((logF - edges[0]) / (edges[1] - edges[0]) * N_BINS).astype(int), 0, N_BINS - 1
    )
    new = []
    for b in range(N_BINS):
        idx = cand.index[bins.values == b]
        k = args.n // N_BINS + (b < args.n % N_BINS)
        new += list(rng.choice(idx, min(k, len(idx)), replace=False))
    chosen = [("old", i) for i in old] + [("new", i) for i in new]
    order = rng.permutation(len(chosen))
    write(config, insects, [chosen[k] for k in order], args, 0, [], None)


def write(config, insects, chosen, args, start, pages, keyOld):
    """Sheets, insects.json and key of the chosen insects, numbered after ``start``."""
    os.makedirs(args.outdir, exist_ok=True)
    archives, keys = {}, []
    mmPerPx = 1e-3 / config.calibration.slope
    for n, (origin, i) in enumerate(chosen, start=start):
        ins = insects.loc[i]
        f = frames(config, ins, args.max_frames)
        img, boxes = sheet(f, archives)
        sid = f"m{n + 1:03d}"
        cv2.imwrite(os.path.join(args.outdir, f"{sid}.png"), img)
        pages.append(
            {"id": sid, "sheet": f"{sid}.png", "frames": boxes, "mmPerPx": mmPerPx}
        )
        for j, (_, r) in enumerate(f.iterrows()):
            keys.append(
                {
                    "id": sid,
                    "frame": j,
                    "origin": origin,
                    "insect_id": ins["insect_id"],
                    "camera": ins["size_camera"],
                    "archive": os.path.basename(r.archive),
                    "pid": int(r.pid),
                    "legfree": r.legfree,
                    "Dmax": r.Dmax,
                    "FWL_level3": ins["FWL"],
                    "legfree_level3": ins["length_legfree"],
                    "n_legfree_level3": int(ins["n_legfree"]),
                }
            )
        print(sid, origin, ins["insect_id"], len(f), "frames")
    with open(os.path.join(args.outdir, "insects.json"), "w") as fh:
        json.dump(pages, fh)
    keys = pd.DataFrame(keys)
    if keyOld is not None:
        keys = pd.concat([keyOld, keys], ignore_index=True)
    keys.to_parquet(args.keyfile)


if __name__ == "__main__":
    main()
