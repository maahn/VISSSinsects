"""
Can blurry insects be told apart from raindrops?

Compares the leader detections and tracks (tracked without the round filter) of three
rain intervals with dry intervals of 20 Aug 2024, by blur class: shape (aspect ratio,
complexity), track length and vertical motion. Prints tables and writes a figure and
crop mosaics to the output directory.

    python scripts/blur_vs_rain.py OUTDIR
"""

import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from visssinsects import paths, tracking
from visssinsects.config import readSettings

RAIN = ["20240724-155000", "20240615-104000", "20240721-141000"]
DRY = [f"20240820-{h:02d}{m}000" for h in (12, 13, 21, 22) for m in range(6)]
BLUR_BINS = [0, 10, 30, 100, 300, np.inf]


def load(config, stamp):
    day = stamp[:8]
    f = glob.glob(
        os.path.join(
            paths.levelDir(config, "level1detect", day),
            f"level1detect_*{config.leader}_{stamp}.nc",
        )
    )
    if not f:
        return None
    with xr.open_dataset(f[0]) as ds:
        dat = ds.load()
    if dat.sizes["pid"] == 0:
        return None
    # trackDataset does not apply the round filter (only trackFile does)
    dat = tracking.trackDataset(dat, config, "leader", stamp)
    det = pd.DataFrame(
        {
            "pid": dat.pid.values,
            "track": dat.track_id.values,
            "time": dat.capture_time.values,
            "blur": dat.blur.values,
            "Dmax": dat.Dmax.values,
            "aspect": dat.aspectRatio.isel(fitMethod=0).values,
            "complexity": dat.perimeter.values
            / (np.pi * np.sqrt(4 * dat.area.values / np.pi)),
            "x": dat.position_centroid.values[:, 0],
            "y": dat.position_centroid.values[:, 1],
            "round": np.asarray(tracking.isRound(dat, config)),
        }
    )
    det["stamp"] = stamp
    return det


def trackTable(det, fps):
    out = []
    for (stamp, trk), g in det.groupby(["stamp", "track"]):
        g = g.sort_values("time")
        frames = (g.time.values - g.time.values[0]).astype(float) * 1e-9 * fps
        nFrames = int(round(frames[-1])) + 1 if len(g) else 0
        dy = np.diff(g.y.values)
        out.append(
            {
                "stamp": stamp,
                "track": trk,
                "n_det": len(g),
                "n_frames": nFrames,
                "blur": g.blur.median(),
                "aspect": g.aspect.median(),
                "complexity": g.complexity.median(),
                "Dmax": g.Dmax.median(),
                "frac_round": g["round"].mean(),
                # downward = +y; fraction of steps moving down
                "frac_down": (dy > 0).mean() if len(dy) else np.nan,
                "net_dy_per_frame": (g.y.values[-1] - g.y.values[0])
                / max(frames[-1], 1),
            }
        )
    return pd.DataFrame(out)


def main(outdir):
    config = readSettings("config/auwald_insects.yaml")
    os.makedirs(outdir, exist_ok=True)
    groups = {}
    for name, stamps in (("rain", RAIN), ("dry", DRY)):
        dets = [d for d in (load(config, s) for s in stamps) if d is not None]
        groups[name] = pd.concat(dets, ignore_index=True)
    labels = [f"{a:g}-{b:g}" for a, b in zip(BLUR_BINS[:-1], BLUR_BINS[1:])]
    pd.set_option("display.width", 200)
    for name, det in groups.items():
        det["blur_class"] = pd.cut(det.blur, BLUR_BINS, labels=labels, right=False)
        print(f"\n=== {name}: detections ({len(det)})")
        print(
            det.groupby("blur_class", observed=False).agg(
                n=("pid", "size"),
                aspect=("aspect", "median"),
                complexity=("complexity", "median"),
                Dmax=("Dmax", "median"),
                frac_round=("round", "mean"),
            )
        )
        trk = trackTable(det, config.fps)
        trk["blur_class"] = pd.cut(trk.blur, BLUR_BINS, labels=labels, right=False)
        trk["long"] = trk.n_frames >= config.insects.level3.minFramesLevel3
        print(f"--- {name}: tracks ({len(trk)})")
        print(
            trk.groupby("blur_class", observed=False).agg(
                n=("track", "size"),
                n_frames=("n_frames", "median"),
                frac_long=("long", "mean"),
                frac_round=("frac_round", "mean"),
                frac_down=("frac_down", "median"),
                net_dy=("net_dy_per_frame", "median"),
            )
        )
        groups[name] = (det, trk)

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for name, color in (("rain", "tab:blue"), ("dry", "tab:orange")):
        det, trk = groups[name]
        lb = np.log10(det.blur.clip(lower=1))
        kw = dict(histtype="step", density=True, color=color, label=name, lw=1.5)
        axs[0, 0].hist(lb, bins=50, **kw)
        axs[0, 1].scatter(lb, det.aspect, s=1, alpha=0.2, color=color)
        axs[0, 2].scatter(lb, det.complexity, s=1, alpha=0.2, color=color)
        tb = np.log10(trk.blur.clip(lower=1))
        axs[1, 0].scatter(tb, np.log10(trk.n_frames), s=2, alpha=0.3, color=color)
        axs[1, 1].scatter(tb, trk.net_dy_per_frame, s=2, alpha=0.3, color=color)
        blurry = trk[trk.blur < 30]
        axs[1, 2].hist(
            np.log10(blurry.n_frames), bins=30, **{**kw, "label": f"{name}, blur<30"}
        )
    axs[0, 0].set(xlabel="log10 blur", title="detections")
    axs[0, 1].set(xlabel="log10 blur", ylabel="aspect ratio")
    axs[0, 2].set(xlabel="log10 blur", ylabel="complexity", ylim=(1, 2.5))
    axs[1, 0].set(xlabel="log10 track median blur", ylabel="log10 frames")
    axs[1, 1].set(
        xlabel="log10 track median blur", ylabel="net dy / frame [px]", ylim=(-50, 150)
    )
    axs[1, 2].set(xlabel="log10 frames", title="tracks with blur < 30")
    axs[0, 0].legend()
    axs[1, 2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "blur_vs_rain.png"), dpi=100)
    for name in groups:
        groups[name][0].to_csv(
            os.path.join(outdir, f"{name}_detections.csv"), index=False
        )
        groups[name][1].to_csv(os.path.join(outdir, f"{name}_tracks.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
