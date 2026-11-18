"""
What does the frame limit of the detection (``level1detect.maxMovingObjects``) cost?

The detection drops every frame with more than ``maxMovingObjects`` contours. This
script reruns the detection of a few videos without that limit (into
``OUTDIR/{level}``), tracks both versions in memory with the season settings and
compares the single-camera insects (tracks with at least ``minFramesLevel3`` frames and
median blur of at least ``minBlur``). For the frames the season run skipped it reports
how many contours they had, how many of them became accepted detections and how many
tracks these detections belong to: several detections of one track in one frame are a
single insect split into pieces.

    python scripts/frame_limit_test.py detect config/auwald_insects.yaml OUTDIR STAMP...
    python scripts/frame_limit_test.py compare config/auwald_insects.yaml OUTDIR STAMP...

STAMP is the 10-min file stamp YYYYMMDD-HHMMSS of the leader; the follower video of the
same interval is processed as well.
"""

import glob
import multiprocessing
import os
import sys

import numpy as np
import pandas as pd
import VISSSlib.files
import xarray as xr

from visssinsects import paths, tracking
from visssinsects.__main__ import _load
from visssinsects.detection import detectInsects

NOLIMIT = 1_000_000


def _videos(config, stamps):
    """Level 0 videos of both cameras for the intervals of the leader stamps."""
    out = []
    for stamp in stamps:
        interval = paths.intervalOf(pd.to_datetime(stamp, format="%Y%m%d-%H%M%S"))
        for role in ("leader", "follower"):
            camera = config[role]
            for day in {interval.strftime("%Y%m%d"), stamp[:8]}:
                for fname in VISSSlib.files.FindFiles(day, camera, config).listFiles(
                    "level0"
                ):
                    s = os.path.basename(fname).split("_")[-2]
                    t = pd.to_datetime(s, format="%Y%m%d-%H%M%S")
                    if paths.intervalOf(t) == interval:
                        out.append((stamp, role, fname))
    return out


def _config(configFile, outdir):
    config = _load(configFile, outdir)
    config.level1detect.maxMovingObjects = NOLIMIT
    return config


def _detect(configFile, outdir, fname):
    config = _config(configFile, outdir)
    try:
        detectInsects(fname, config, writeNc=True, skipExisting=True)
    except Exception as e:  # keep the other files going
        print("FAILED", fname, repr(e))
    return fname


def _level1(config, fname, level):
    """level1detect or metaDetection file of a video in the output tree of config."""
    fn = VISSSlib.files.Filenames(fname, config)
    return getattr(fn.fname, level)


def _insects(tracks, config):
    """Per track: frames, median blur and whether it is a single-camera insect."""
    s = config.insects.level3
    g = pd.DataFrame(
        {
            "track": tracks["track_id"].values,
            "frame": tracks["capture_id"].values,
            "blur": tracks["blur"].values,
        }
    ).groupby("track")
    out = pd.DataFrame({"n_frames": g["frame"].nunique(), "blur": g["blur"].median()})
    out["insect"] = (out["n_frames"] >= s.minFramesLevel3) & (out["blur"] >= s.minBlur)
    return out


def _track(fname, config, role):
    with xr.open_dataset(fname) as ds:
        dat = ds.load()
    if dat.sizes.get("pid", 0) == 0:
        return None
    dat = dat.isel(pid=~tracking.isRound(dat, config))
    if dat.sizes["pid"] == 0:
        return None
    return tracking.trackDataset(dat, config, role)


def compare(configFile, outdir, stamps):
    season = _load(configFile, None)
    test = _config(configFile, outdir)
    rows, frames = [], []
    for stamp, role, video in _videos(season, stamps):
        old = {k: _level1(season, video, k) for k in ("level1detect", "metaDetection")}
        new = {k: _level1(test, video, k) for k in ("level1detect", "metaDetection")}
        if not all(os.path.isfile(f) for f in list(old.values()) + list(new.values())):
            print("missing files for", video)
            continue
        with xr.open_dataset(old["metaDetection"]) as ds:
            moving = pd.Series(ds["movingObjects"].values, ds["capture_id"].values)
        skippedIds = moving.index[moving > season.level1detect.maxMovingObjects]
        tOld, tNew = _track(old["level1detect"], season, role), _track(
            new["level1detect"], season, role
        )
        iOld, iNew = _insects(tOld, season), _insects(tNew, season)
        # detections of the rerun in the frames the season run skipped
        det = pd.DataFrame(
            {
                "frame": tNew["capture_id"].values,
                "track": tNew["track_id"].values,
                "Dmax": tNew["Dmax"].values,
            }
        )
        det["insect"] = iNew["insect"].reindex(det["track"]).values
        inSkipped = det[det["frame"].isin(skippedIds)]
        perFrame = inSkipped.groupby("frame").agg(
            detections=("track", "size"),
            tracks=("track", "nunique"),
            insect_detections=("insect", "sum"),
            insect_tracks=("track", lambda t: t[det.loc[t.index, "insect"]].nunique()),
        )
        perFrame = perFrame.reindex(skippedIds, fill_value=0)
        perFrame["contours"] = moving[skippedIds].values
        perFrame["stamp"], perFrame["role"] = stamp, role
        frames.append(perFrame)
        # insects of the rerun that have detections in skipped frames
        touched = set(inSkipped["track"]) & set(iNew.index[iNew["insect"]])
        rows.append(
            {
                "stamp": stamp,
                "role": role,
                "frames": len(moving),
                "skipped_percent": 100 * len(skippedIds) / len(moving),
                "contours_median_skipped": moving[skippedIds].median(),
                "detections_old": len(tOld["pid"]),
                "detections_new": len(tNew["pid"]),
                "detections_in_skipped": len(inSkipped),
                "insects_old": int(iOld["insect"].sum()),
                "insects_new": int(iNew["insect"].sum()),
                "insects_new_touching_skipped": len(touched),
                "frames_median_old": iOld.loc[iOld["insect"], "n_frames"].median(),
                "frames_median_new": iNew.loc[iNew["insect"], "n_frames"].median(),
            }
        )
    table = pd.DataFrame(rows)
    perFrame = pd.concat(frames)
    os.makedirs(outdir, exist_ok=True)
    table.to_csv(os.path.join(outdir, "frame_limit_videos.csv"), index=False)
    perFrame.to_csv(os.path.join(outdir, "frame_limit_skipped_frames.csv"))
    pd.set_option("display.width", 250)
    print(table.round(1).to_string())
    print("\nskipped frames (all videos):")
    print(perFrame.drop(columns=["stamp", "role"]).describe().round(2).to_string())
    split = perFrame["insect_detections"] > perFrame["insect_tracks"]
    print(
        "\nskipped frames with an insect:",
        int((perFrame["insect_tracks"] > 0).sum()),
        "of",
        len(perFrame),
        "; with an insect in several pieces:",
        int(split.sum()),
    )


def _frame(config, video, captureId):
    """Grey frame of a video by capture_id (position in the metaFrames file)."""
    import cv2

    with xr.open_dataset(_level1(config, video, "metaFrames")) as ds:
        index = int(np.flatnonzero(ds["capture_id"].values == captureId)[0])
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    # positions refer to the frame without the time stamp bar
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[config.level1detect.height_offset :]


def images(configFile, outdir, stamps, nPerKind=4):
    """
    Skipped frames with the detections of the rerun (boxes coloured by track).

    For every video up to ``nPerKind`` frames of each kind: an insect split into
    several detections, several insects, and many contours without an insect.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    season = _load(configFile, None)
    test = _config(configFile, outdir)
    perFrame = pd.read_csv(os.path.join(outdir, "frame_limit_skipped_frames.csv"))
    rng = np.random.default_rng(0)
    for stamp, role, video in _videos(season, stamps):
        pf = perFrame[(perFrame["stamp"] == stamp) & (perFrame["role"] == role)]
        kinds = {
            "split": pf[pf["insect_detections"] > pf["insect_tracks"]],
            "several": pf[pf["insect_tracks"] > 1],
            "none": pf[pf["insect_tracks"] == 0],
        }
        tNew = _track(_level1(test, video, "level1detect"), season, role)
        ins = _insects(tNew, season)
        for kind, sub in kinds.items():
            if len(sub) == 0:
                continue
            pick = sub.iloc[rng.choice(len(sub), min(nPerKind, len(sub)), False)]
            fig, axes = plt.subplots(1, len(pick), figsize=(5 * len(pick), 4.2))
            for ax, (_, row) in zip(np.atleast_1d(axes), pick.iterrows()):
                cid = int(row.iloc[0])
                img = _frame(season, video, cid)
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                sel = tNew["capture_id"].values == cid
                for ul, roi, tr in zip(
                    tNew["position_upperLeft"].values[sel],
                    tNew["Droi"].values[sel],
                    tNew["track_id"].values[sel],
                ):
                    col = "red" if ins.loc[tr, "insect"] else "yellow"
                    ax.add_patch(
                        patches.Rectangle(ul, *roi, fill=False, ec=col, lw=0.8)
                    )
                    ax.text(ul[0], ul[1] - 4, str(tr), color=col, fontsize=6)
                ax.set_title(
                    f"{cid}: {int(row['contours'])} contours, "
                    f"{int(row['detections'])} detections, "
                    f"{int(row['insect_tracks'])} insects",
                    fontsize=8,
                )
                ax.axis("off")
            fig.suptitle(
                f"{stamp} {role}: {kind} (red: insect track, yellow: other track)"
            )
            fig.tight_layout()
            fig.savefig(
                os.path.join(outdir, f"frame_limit_{stamp}_{role}_{kind}.png"), dpi=150
            )
            plt.close(fig)


def main():
    cmd, configFile, outdir, *stamps = sys.argv[1:]
    if cmd == "detect":
        config = _load(configFile, None)
        jobs = [(configFile, outdir, v) for _, _, v in _videos(config, stamps)]
        print(len(jobs), "videos")
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(len(jobs), maxtasksperchild=1) as pool:
            pool.starmap(_detect, jobs, chunksize=1)
    elif cmd == "compare":
        compare(configFile, outdir, stamps)
    elif cmd == "images":
        images(configFile, outdir, stamps)


if __name__ == "__main__":
    main()
