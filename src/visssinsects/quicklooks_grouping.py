"""
Daily quicklook for checking the grouping of detections into insects.

One row per insect, drawn from the level 3 table of a day (the same number of insects
from each level 3 class, see `quicklooks.insectClass`, then sorted by time). Each row
shows

- the flight path in the leader and the follower image (1280 x 1024 px). The points of
  the insect are coloured by track segment (the per-file track before stitching, see
  `tracking.stitchFiles`); the other detections of the same camera within
  ``contextSeconds`` before and after the insect are grey. A grey path that continues
  where the coloured one ends is an insect split into two, a jump in the coloured path
  two insects joined into one.
- a strip of crops for each camera, spread evenly over the track plus the two frames
  around the largest gap. The number above a crop is its frame relative to the start
  of the insect, the bar below the segment colour. A red line between two crops marks
  a gap of at least ``gapMarkFrames`` frames between consecutive detections.

All crops of one strip have the same scale (shrunk to at most ``cropHeightPx``, the
factor is given in the label).

The parameters are in ``config.insects.quicklooks.grouping``.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from VISSSlib import tools  # noqa: E402

from . import __version__, paths  # noqa: E402
from .quicklooks import classLegend, dayDetections, insectClass  # noqa: E402

LEVEL = "level3insectsGrouping"
ROLES = ("leader", "follower")
SEGMENT_COLORS = plt.get_cmap("tab10").colors
IMAGE_SIZE = (1280, 1024)
_BACKGROUND = 50


# row marker: used in the analyses (green) or not (red)
USED_COLOURS = {True: "#009E73", False: "#D55E00"}


def quicklookFile(config, day):
    """File name of the grouping quicklook of a day."""
    base = config["pathQuicklooks"].format(
        level=LEVEL, version=__version__, site=config["site"]
    )
    name = f"{LEVEL}_V{__version__}_{config['site']}_{day}.png"
    return os.path.join(base, day[:4], day[4:6], name)


def sampleInsects(insects, nInsects, config, seed=0):
    """
    Same number of insects from each level 3 class, sorted by start time.

    Classes with fewer insects give their share to the others.

    Parameters
    ----------
    insects : pandas.DataFrame
        Level 3 table with ``enough_frames``, ``camera``, ``n_matched_pairs`` and
        ``start_time``.
    nInsects : int
        Number of insects.
    config : addict.Dict
        Settings (classes, see `quicklooks.insectClass`).
    seed : int, optional
        Random seed.

    Returns
    -------
    pandas.DataFrame
        Selected rows with an added ``class`` column.
    """
    insects = insects.assign(**{"class": insectClass(insects, config)})
    groups = [g for _, g in insects.groupby("class")]
    groups.sort(key=len)
    chosen, left = [], nInsects
    for k, group in enumerate(groups):
        n = min(len(group), left // (len(groups) - k))
        chosen.append(group.sample(n=n, random_state=seed))
        left -= n
    if len(chosen) == 0:
        return insects.iloc[:0]
    return pd.concat(chosen).sort_values("start_time")


def trackFrames(det, fps):
    """
    One detection per frame (the largest) of an insect in one camera.

    Parameters
    ----------
    det : pandas.DataFrame
        Detections of the insect (`quicklooks.dayDetections` rows).
    fps : float
        Frame rate [Hz].

    Returns
    -------
    pandas.DataFrame
        Sorted by time, with ``frame`` (frames since ``t0`` of the first row) and
        ``gap`` (frames since the previous row, 0 for the first).
    """
    det = det.sort_values(["capture_time", "Dmax"], ascending=[True, False])
    det = det.drop_duplicates("capture_time").copy()
    t = det["capture_time"].values
    frame = np.round((t - t[0]) / np.timedelta64(1, "s") * fps).astype(int)
    det["frame"] = frame
    det["gap"] = np.r_[0, np.diff(frame)]
    return det.reset_index(drop=True)


def cropIndices(gap, nCrops):
    """
    Rows of a track to show: evenly spread plus the two around the largest gap.

    Parameters
    ----------
    gap : array-like of int
        ``gap`` column of `trackFrames`.
    nCrops : int
        Number of evenly spread rows.

    Returns
    -------
    numpy.ndarray
        Sorted unique row indices.
    """
    n = len(gap)
    idx = set(np.linspace(0, n - 1, min(nCrops, n)).round().astype(int).tolist())
    if n > 1:
        k = int(np.argmax(gap))
        if gap[k] > 1:
            idx.update([k - 1, k])
    return np.array(sorted(idx), dtype=int)


def _pad(img, shape):
    """Centre an image on a background of the given shape."""
    out = np.full(shape, _BACKGROUND, dtype=np.uint8)
    y = (shape[0] - img.shape[0]) // 2
    x = (shape[1] - img.shape[1]) // 2
    out[y : y + img.shape[0], x : x + img.shape[1]] = img
    return out


def cropStrip(frames, idx, segments, archives, maxHeight, gapMarkFrames):
    """
    Crops of one track side by side as an RGB image.

    Parameters
    ----------
    frames : pandas.DataFrame
        Output of `trackFrames`.
    idx : numpy.ndarray
        Rows to show (`cropIndices`).
    segments : dict
        segment -> colour index.
    archives : dict
        Cache of open image archives (file name -> archive).
    maxHeight : int
        Largest crop height [px]; larger crops are shrunk, all by the same factor.
    gapMarkFrames : int
        A red separator marks consecutive rows at least this many frames apart.

    Returns
    -------
    image : numpy.ndarray or None
        RGB strip, None if no crop was found.
    centres : list of float
        x centre of every crop in the strip [px].
    labels : list of str
        Frame number of every crop.
    shrink : int
        Shrink factor.
    """
    import cv2

    crops, rows = [], []
    for i in idx:
        d = frames.iloc[i]
        if d["archive"] is None:
            continue
        if d["archive"] not in archives:
            archives[d["archive"]] = tools.imageZipFile(d["archive"], mode="r")
        try:
            crops.append(archives[d["archive"]].extractnpy("%07i" % d["pid"])[..., 0])
        except KeyError:
            continue
        rows.append(i)
    if len(crops) == 0:
        return None, [], [], 1
    height = max(c.shape[0] for c in crops)
    width = max(c.shape[1] for c in crops)
    shrink = max(1, int(np.ceil(height / maxHeight)))
    if shrink > 1:
        crops = [
            cv2.resize(
                c,
                (max(1, c.shape[1] // shrink), max(1, c.shape[0] // shrink)),
                interpolation=cv2.INTER_AREA,
            )
            for c in crops
        ]
        height = max(c.shape[0] for c in crops)
        width = max(c.shape[1] for c in crops)
    width = max(width, 24)  # room for the frame label
    sep, bar = 3, 4
    parts, centres, labels, x = [], [], [], 0
    for k, (crop, i) in enumerate(zip(crops, rows)):
        tile = np.repeat(_pad(crop, (height, width))[..., None], 3, axis=2)
        color = SEGMENT_COLORS[segments[frames["segment"].iloc[i]] % 10]
        strip = np.zeros((bar, width, 3), dtype=np.uint8)
        strip[:] = (np.array(color) * 255).astype(np.uint8)
        tile = np.vstack((tile, strip))
        if k > 0:
            line = np.full((tile.shape[0], sep, 3), 255, dtype=np.uint8)
            consecutive = i == rows[k - 1] + 1
            if consecutive and frames["gap"].values[i] >= gapMarkFrames:
                line[:] = (220, 0, 0)
            parts.append(line)
            x += sep
        parts.append(tile)
        centres.append(x + width / 2)
        labels.append(str(frames["frame"].iloc[i]))
        x += width
    return np.hstack(parts), centres, labels, shrink


def _pathPanel(ax, frames, context, segments, role):
    """Flight path of one camera with the other detections in grey."""
    ax.set_facecolor("0.97")
    if len(context):
        ax.scatter(context["x"], context["y"], s=2, c="0.6", lw=0)
    if frames is not None and len(frames):
        ax.plot(frames["x"], frames["y"], "-", c="0.3", lw=0.5)
        colors = [SEGMENT_COLORS[segments[s] % 10] for s in frames["segment"]]
        ax.scatter(frames["x"], frames["y"], s=5, c=colors, lw=0)
        ax.plot(frames["x"].iloc[0], frames["y"].iloc[0], "k>", ms=4)
        ax.plot(frames["x"].iloc[-1], frames["y"].iloc[-1], "ks", ms=3, mfc="none")
        title = "%s: %i of %i fr, %i seg, max gap %i" % (
            role,
            len(frames),
            frames["frame"].iloc[-1] + 1,
            frames["segment"].nunique(),
            frames["gap"].max(),
        )
    else:
        title = f"{role}: -"
    ax.set_title(title, fontsize=6, pad=2)
    ax.set_xlim(0, IMAGE_SIZE[0])
    ax.set_ylim(IMAGE_SIZE[1], 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _stripPanel(ax, strip, role):
    image, centres, labels, shrink = strip
    ax.axis("off")
    if image is None:
        ax.text(0, 0.5, f"{role}: no track", fontsize=6, transform=ax.transAxes)
        return
    ax.set_anchor("W")
    ax.imshow(image, interpolation="nearest", aspect="equal")
    for x, label in zip(centres, labels):
        ax.text(x, -1, label, fontsize=5, ha="center", va="bottom")
    if shrink > 1:
        ax.text(
            image.shape[1] + 5,
            image.shape[0] / 2,
            f"/{shrink}",
            fontsize=5,
            va="center",
        )
    ax.set_xlim(0, max(image.shape[1], 1))


def createGroupingQuicklook(config, day, skipExisting=True, insectIds=None, fOut=None):
    """
    Grouping quicklook of one day (see module docstring).

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.
    skipExisting : bool, optional
        Do nothing if the quicklook exists.
    insectIds : list of str, optional
        Show these insects (of this day) instead of a random sample.
    fOut : str, optional
        Output file (default: `quicklookFile`).

    Returns
    -------
    str or None
        File name, None if skipped.
    """
    if fOut is None:
        fOut = quicklookFile(config, day)
    if skipExisting and os.path.isfile(fOut):
        return None
    settings = config.insects.quicklooks.grouping
    fps = config["fps"]
    l3 = paths.levelFile(config, "level3insects", "both", day)
    insects = pd.DataFrame()
    if os.path.isfile(l3):
        with xr.open_dataset(l3) as ds:
            ds = ds.load()
        insects = ds.drop_dims("interval").to_dataframe().reset_index()
        if len(insects):
            # insects used in the analyses (sample in the usable intervals)
            from .analysis import addUsableFlags, analysisSample

            intervals = ds[
                [v for v in ds.data_vars if ds[v].dims == ("interval",)]
            ].to_dataframe()
            insects["used"] = analysisSample(
                insects, addUsableFlags(intervals, config), config
            )
    os.makedirs(os.path.dirname(fOut), exist_ok=True)
    if len(insects) == 0:
        fig = plt.figure(figsize=(6, 1))
        fig.text(0.5, 0.5, f"{day}: no data", ha="center")
        fig.savefig(fOut, dpi=100)
        plt.close(fig)
        return fOut

    if insectIds is None:
        sample = sampleInsects(
            insects, settings.nInsects, config, settings.get("seed", 0)
        )
    else:
        sample = insects[insects["insect_id"].isin(insectIds)]
        sample = sample.assign(**{"class": insectClass(sample, config)})
    det = {role: dayDetections(config, day, role) for role in ROLES}
    context = pd.Timedelta(seconds=settings.contextSeconds)

    nRows = len(sample)
    rowHeight = 1.25
    fig = plt.figure(figsize=(17, rowHeight * nRows + 0.6))
    gs = GridSpec(
        nRows,
        4,
        figure=fig,
        width_ratios=[1.0, 1.25, 1.25, 11],
        left=0.005,
        right=0.995,
        top=1 - 0.45 / fig.get_figheight(),
        bottom=0.1 / fig.get_figheight(),
        hspace=0.35,
        wspace=0.04,
    )
    fig.suptitle(
        "%s-%s-%s %s, %i of %i insects: flight path (coloured: track segments, grey: "
        "other detections within %g s) and crops (frame since start, red line: gap "
        ">= %i frames). Left bar: green = used in the analyses (%i insects of the "
        "day), red = not used"
        % (
            day[:4],
            day[4:6],
            day[6:],
            config["name"],
            nRows,
            len(insects),
            settings.contextSeconds,
            settings.gapMarkFrames,
            int(insects["used"].sum()),
        ),
        fontsize=9,
        x=0.005,
        ha="left",
        y=1 - 0.1 / fig.get_figheight(),
    )
    archives = {}
    for r, (_, insect) in enumerate(sample.iterrows()):
        frames, strips, contexts = {}, {}, {}
        segments = {role: {} for role in ROLES}  # colour index per camera
        for role in ROLES:
            ids = str(insect[f"{role}_track"] or "")
            ids = [t for t in ids.split(";") if t not in ("", "nan", "None")]
            d = det[role]
            sel = d["track_global"].isin(ids)
            if sel.sum() == 0:
                frames[role] = None
                strips[role] = (None, [], [], 1)
            else:
                frames[role] = trackFrames(d[sel], fps)
                for s in frames[role]["segment"]:
                    segments[role].setdefault(s, len(segments[role]))
            t0, t1 = insect["start_time"] - context, insect["end_time"] + context
            near = (d["capture_time"] >= t0) & (d["capture_time"] <= t1)
            contexts[role] = d[near & ~sel]
        for role in ROLES:
            if frames[role] is not None:
                idx = cropIndices(frames[role]["gap"].values, settings.nCrops)
                strips[role] = cropStrip(
                    frames[role],
                    idx,
                    segments[role],
                    archives,
                    settings.cropHeightPx,
                    settings.gapMarkFrames,
                )

        ax = fig.add_subplot(gs[r, 0])
        ax.axis("off")
        used = bool(insect["used"])
        colour = USED_COLOURS[used]
        ax.add_patch(
            plt.Rectangle(
                (-0.04, -0.15),
                0.06,
                1.2,
                color=colour,
                transform=ax.transAxes,
                clip_on=False,
            )
        )
        duration = (insect["end_time"] - insect["start_time"]) / pd.Timedelta(seconds=1)
        ax.text(
            0.06,
            1,
            "%s\n%s\n%i frames, %.2f s\n%s\n%s"
            % (
                insect["insect_id"],
                pd.Timestamp(insect["start_time"]).strftime("%H:%M:%S"),
                insect["n_frames"],
                duration,
                classLegend(config, short=True)[insect["class"]],
                (
                    f"both cameras, {insect['n_matched_pairs']} matched"
                    if insect["matched"]
                    else f"{insect['camera']} only"
                ),
            ),
            fontsize=6,
            va="top",
            transform=ax.transAxes,
        )
        ax.text(
            0.06,
            0.05,
            "USED in analyses" if used else "NOT USED",
            fontsize=7,
            fontweight="bold",
            color=colour,
            va="bottom",
            transform=ax.transAxes,
        )
        for c, role in enumerate(ROLES):
            _pathPanel(
                fig.add_subplot(gs[r, 1 + c]),
                frames[role],
                contexts[role],
                segments[role],
                role,
            )
        sub = gs[r, 3].subgridspec(2, 1, hspace=0.25)
        for c, role in enumerate(ROLES):
            _stripPanel(fig.add_subplot(sub[c]), strips[role], role)
    for archive in archives.values():
        archive.close()
    fig.savefig(fOut, dpi=settings.get("dpi", 120))
    plt.close(fig)
    return fOut
