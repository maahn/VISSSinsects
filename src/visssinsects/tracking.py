"""Level 2: tracking of insects in one camera.

Usually only one insect is in the field of view and its flight path is random, so no
motion model (Kalman filter) is used. Detections are processed frame by frame:

1. Detections of one frame whose bounding boxes overlap or are closer than
   ``mergeDistancePx`` are fragments (body, wings, blur halo) of one insect and are
   treated as one object (summed area, area weighted centroid).
2. An object continues an open track if the track was last seen at most
   ``maxFrameGap`` frames earlier (frames are 1/fps apart, the time is taken from
   ``capture_time``) and the two positions are compatible: the centroid distance must
   not exceed ``min(maxJumpPx * gap, maxDriftPx)``.
3. If several objects share a frame or several tracks are open, the objects are assigned
   to the open tracks with the Hungarian algorithm. The cost of a pair is the centroid
   distance relative to the allowed distance, plus the dissimilarity of the sizes
   ``sizeWeight * |log(area1 / area2)|``, plus a penalty ``gapWeight`` that grows
   linearly with the gap. Pairs with a cost above ``maxCost`` cannot be assigned.
4. Objects without an assigned track start a new track.
5. Tracks that run in parallel (see `mergeParallelTracks`) are merged.

Tracks are cut at the end of a 10-min file. `stitchFiles` joins the tracks of
consecutive files of a day with the same cost and gives them a common global id
``YYYYMMDD-HHMMSS_camera_n`` (stamp of the file the track starts in, ``n`` the track
number in that file). Without stitching every track keeps its own file-based id, so
processing single files works as well.

The parameters are in ``config.insects.tracking``.
"""

import os
import re

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import linear_sum_assignment

from . import paths

TRACK_VARIABLES = {
    "track_start_time": "first capture_time of the track",
    "track_end_time": "last capture_time of the track",
    "track_n_detections": "number of detections in the track",
    "track_n_frames": "number of frames with a detection in the track",
}

_reFileStamp = re.compile(r"_(\d{8}-\d{6})\.nc$")


def _frameGroups(times, framePeriod):
    """
    Group sorted times into frames.

    Times closer than half a frame period belong to the same frame.

    Parameters
    ----------
    times : numpy.ndarray of datetime64[ns]
        Sorted capture times.
    framePeriod : float
        Frame period [s].

    Returns
    -------
    numpy.ndarray of int
        Frame number of every time (consecutive, starting at 0).
    """
    if len(times) == 0:
        return np.zeros(0, dtype=int)
    diff = np.diff(times).astype("timedelta64[ns]").astype(float) * 1e-9
    return np.concatenate([[0], np.cumsum(diff > framePeriod / 2)]).astype(int)


def bboxDistance(boxA, boxB):
    """
    Distance between bounding boxes.

    Parameters
    ----------
    boxA, boxB : array-like, shape (..., 4)
        Boxes as (x, y, width, height) [px]; the shapes must broadcast.

    Returns
    -------
    numpy.ndarray
        Euclidean distance between the closest points of the boxes [px], 0 if they
        overlap or touch.
    """
    a = np.asarray(boxA, dtype=float)
    b = np.asarray(boxB, dtype=float)
    dx = np.maximum(
        0.0,
        np.maximum(
            b[..., 0] - (a[..., 0] + a[..., 2]), a[..., 0] - (b[..., 0] + b[..., 2])
        ),
    )
    dy = np.maximum(
        0.0,
        np.maximum(
            b[..., 1] - (a[..., 1] + a[..., 3]), a[..., 1] - (b[..., 1] + b[..., 3])
        ),
    )
    return np.hypot(dx, dy)


def _clusters(box, mergeDistancePx):
    """
    Group the detections of one frame into objects (connected boxes).

    Parameters
    ----------
    box : numpy.ndarray, shape (n, 4)
        Bounding boxes (x, y, width, height).
    mergeDistancePx : float or None
        Boxes closer than this are one object; None or negative: no merging.

    Returns
    -------
    list of numpy.ndarray
        Indices (into ``box``) of every object.
    """
    n = len(box)
    if mergeDistancePx is None or mergeDistancePx < 0 or n == 1:
        return [np.array([i]) for i in range(n)]
    close = bboxDistance(box[:, None, :], box[None, :, :]) <= mergeDistancePx
    label = np.arange(n)
    for i in range(n):  # n is tiny (a handful of detections per frame)
        for j in range(i + 1, n):
            if close[i, j] and label[i] != label[j]:
                label[label == label[j]] = label[i]
    return [np.flatnonzero(label == lab) for lab in np.unique(label)]


def pairCost(
    dist,
    gap,
    areaA,
    areaB,
    maxFrameGap,
    maxJumpPx,
    sizeWeight,
    maxCost,
    maxDriftPx=None,
    gapWeight=0.0,
):
    """
    Cost of continuing a track with a new object.

    Parameters
    ----------
    dist : array-like
        Centroid distance [px].
    gap : array-like
        Time between the two objects [frames].
    areaA, areaB : array-like
        Areas of the two objects (only the ratio is used).
    maxFrameGap, maxJumpPx, sizeWeight, maxCost, maxDriftPx, gapWeight
        See `assignTracks`.

    Returns
    -------
    numpy.ndarray
        ``dist / allowed + sizeWeight * |log(areaA / areaB)| + gapWeight * (gap - 1) /
        maxFrameGap`` where ``allowed = min(maxJumpPx * gap, maxDriftPx)`` (gap at least
        1). Pairs further apart than ``allowed`` get ``maxCost + 1``.
    """
    nGap = np.maximum(np.asarray(gap, dtype=float), 1.0)
    allowed = maxJumpPx * nGap
    if maxDriftPx is not None:
        allowed = np.minimum(allowed, maxDriftPx)
    with np.errstate(divide="ignore", invalid="ignore"):
        sizeDiff = np.abs(np.log(np.asarray(areaA, float) / np.asarray(areaB, float)))
    sizeDiff = np.where(np.isfinite(sizeDiff), sizeDiff, 0.0)
    cost = (
        dist / allowed
        + sizeWeight * sizeDiff
        + gapWeight * (nGap - 1.0) / max(maxFrameGap, 1.0)
    )
    # impossible pairs get a cost above the limit, so they are never kept
    return np.where(dist > allowed, maxCost + 1.0, cost)


def assignTracks(
    captureTime,
    position,
    area,
    fps,
    maxFrameGap,
    maxJumpPx,
    sizeWeight,
    maxCost,
    maxDriftPx=None,
    gapWeight=0.0,
    bbox=None,
    mergeDistancePx=None,
):
    """
    Group detections of one camera into tracks.

    Parameters
    ----------
    captureTime : array-like of datetime64
        Capture time of every detection.
    position : array-like, shape (n, 2)
        Centroid (x, y) [px].
    area : array-like, shape (n,)
        Area of the detection (any unit, only ratios are used).
    fps : float
        Frame rate [Hz].
    maxFrameGap : float
        Maximum number of frames between two detections of a track.
    maxJumpPx : float
        Largest plausible displacement of the centroid per frame [px].
    sizeWeight : float
        Weight of ``|log(area1 / area2)|`` in the cost.
    maxCost : float
        Pairs with a larger cost start a new track.
    maxDriftPx : float, optional
        Upper limit of the allowed displacement whatever the gap [px] (default: only
        ``maxJumpPx * gap``).
    gapWeight : float, optional
        Cost added for a gap of ``maxFrameGap`` frames (grows linearly from 0 at one
        frame), so that a track seen recently is preferred over an old one.
    bbox : array-like, shape (n, 4), optional
        Bounding boxes (x, y, width, height) [px], needed for ``mergeDistancePx``.
    mergeDistancePx : float, optional
        Detections of one frame with boxes closer than this are one object (see
        `_clusters`). Default: no merging.

    Returns
    -------
    numpy.ndarray of int
        Track number (0, 1, ...) of every detection, in the order of the input; the
        numbers increase with the start time of the tracks.
    """
    captureTime = np.asarray(captureTime).astype("datetime64[ns]")
    position = np.asarray(position, dtype=float).reshape(-1, 2)
    area = np.asarray(area, dtype=float)
    n = len(captureTime)
    trackId = np.full(n, -1, dtype=int)
    if n == 0:
        return trackId
    if mergeDistancePx is not None and bbox is None:
        raise ValueError("mergeDistancePx needs bbox")
    if bbox is not None:
        bbox = np.asarray(bbox, dtype=float).reshape(-1, 4)

    framePeriod = 1.0 / fps
    order = np.argsort(captureTime, kind="stable")
    frame = _frameGroups(captureTime[order], framePeriod)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(frame)) + 1, [n]])
    # per track: last time [s], last position, last area
    lastTime = []
    lastPos = []
    lastArea = []
    t0 = captureTime[order[0]]
    seconds = (captureTime - t0).astype("timedelta64[ns]").astype(float) * 1e-9
    nTracks = 0

    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = order[lo:hi]
        tNow = seconds[idx].mean()
        if mergeDistancePx is None:
            groups = [idx[i : i + 1] for i in range(len(idx))]
        else:
            groups = [idx[c] for c in _clusters(bbox[idx], mergeDistancePx)]
        gArea = np.array([area[g].sum() for g in groups])
        gPos = np.array(
            [np.average(position[g], axis=0, weights=area[g] + 1e-9) for g in groups]
        )
        gaps = (tNow - np.array(lastTime)) / framePeriod
        # tolerance of half a frame for jitter of the capture time
        openTracks = np.flatnonzero(gaps <= maxFrameGap + 0.5) if nTracks else []
        assigned = {}
        if len(openTracks) > 0:
            dist = np.linalg.norm(
                gPos[:, None, :] - np.array(lastPos)[openTracks], axis=-1
            )
            cost = pairCost(
                dist,
                gaps[openTracks][None, :],
                gArea[:, None],
                np.array(lastArea)[openTracks][None, :],
                maxFrameGap,
                maxJumpPx,
                sizeWeight,
                maxCost,
                maxDriftPx,
                gapWeight,
            )
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if cost[row, col] <= maxCost:
                    assigned[row] = int(openTracks[col])
        for k, group in enumerate(groups):
            if k in assigned:
                trk = assigned[k]
            else:
                trk = nTracks
                nTracks += 1
                lastTime.append(0.0)
                lastPos.append(gPos[k])
                lastArea.append(gArea[k])
            trackId[group] = trk
            lastTime[trk] = tNow
            lastPos[trk] = gPos[k]
            lastArea[trk] = gArea[k]
    return trackId


def _relabelByStart(trackId, captureTime):
    """Consecutive track numbers ordered by the start time of the tracks."""
    start = pd.Series(np.asarray(captureTime).astype("datetime64[ns]")).groupby(
        np.asarray(trackId)
    )
    start = start.min().sort_values(kind="stable")
    rank = pd.Series(np.arange(len(start)), index=start.index)
    return rank.loc[np.asarray(trackId)].values.astype(int)


def mergeParallelTracks(
    trackId,
    captureTime,
    position,
    fps,
    minSharedFrames,
    minSharedFraction,
    maxSeparationPx,
):
    """
    Merge tracks that run in parallel: pieces of one insect seen in the same frames.

    Two tracks are merged if they have a detection in at least ``minSharedFrames`` common
    frames, these are at least ``minSharedFraction`` of the frames of the shorter track
    and the median centroid distance in the common frames is at most
    ``maxSeparationPx``. Merging is transitive.

    Parameters
    ----------
    trackId : array-like of int
        Track number of every detection.
    captureTime : array-like of datetime64
        Capture time of every detection.
    position : array-like, shape (n, 2)
        Centroid (x, y) [px].
    fps : float
        Frame rate [Hz].
    minSharedFrames : int
    minSharedFraction : float
    maxSeparationPx : float

    Returns
    -------
    numpy.ndarray of int
        New track numbers (consecutive, increasing with the start time).
    """
    trackId = np.asarray(trackId)
    captureTime = np.asarray(captureTime).astype("datetime64[ns]")
    position = np.asarray(position, dtype=float).reshape(-1, 2)
    if len(trackId) == 0:
        return trackId.astype(int)
    order = np.argsort(captureTime, kind="stable")
    frame = np.empty(len(trackId), dtype=int)
    frame[order] = _frameGroups(captureTime[order], 1.0 / fps)
    df = pd.DataFrame(
        {"trk": trackId, "fr": frame, "x": position[:, 0], "y": position[:, 1]}
    )
    perFrame = df.groupby(["trk", "fr"]).mean().reset_index()
    nFrames = perFrame.groupby("trk").size()
    multi = perFrame[perFrame.duplicated("fr", keep=False)]
    shared = {}
    for _, g in multi.groupby("fr"):
        v = g[["trk", "x", "y"]].values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                key = (min(v[i, 0], v[j, 0]), max(v[i, 0], v[j, 0]))
                shared.setdefault(key, []).append(
                    np.hypot(v[i, 1] - v[j, 1], v[i, 2] - v[j, 2])
                )
    parent = {t: t for t in nFrames.index}

    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for (a, b), seps in shared.items():
        if (
            len(seps) >= minSharedFrames
            and len(seps) >= minSharedFraction * min(nFrames[a], nFrames[b])
            and np.median(seps) <= maxSeparationPx
        ):
            parent[find(b)] = find(a)
    merged = np.array([find(t) for t in trackId])
    return _relabelByStart(merged, captureTime)


def trackSummary(captureTime, trackId):
    """
    Per-track summary.

    Parameters
    ----------
    captureTime : array-like of datetime64
        Capture time of every detection.
    trackId : array-like of int
        Track number of every detection.

    Returns
    -------
    pandas.DataFrame
        Index ``track_id``; columns ``track_start_time``, ``track_end_time``,
        ``track_n_detections`` and ``track_n_frames`` (distinct capture times).
    """
    df = pd.DataFrame({"track_id": trackId, "t": np.asarray(captureTime)})
    grouped = df.groupby("track_id")["t"]
    return pd.DataFrame(
        {
            "track_start_time": grouped.min(),
            "track_end_time": grouped.max(),
            "track_n_detections": grouped.size(),
            "track_n_frames": grouped.nunique(),
        }
    )


def fileStamp(fname):
    """Start stamp (YYYYMMDD-HHMMSS) of a product file from its name."""
    match = _reFileStamp.search(os.path.basename(fname))
    if match is None:
        raise ValueError(f"no time stamp in {fname}")
    return match.group(1)


def globalIds(stamp, role, tracks):
    """
    File based global track ids ``YYYYMMDD-HHMMSS_role_n``.

    Parameters
    ----------
    stamp : str
        Stamp of the file the tracks start in.
    role : str
        "leader" or "follower".
    tracks : array-like of int
        Track numbers within the file.

    Returns
    -------
    numpy.ndarray of str
    """
    return np.array([f"{stamp}_{role}_{int(t)}" for t in tracks], dtype=object)


def trackDataset(dat, config, role="camera", stamp="00000000-000000"):
    """
    Add tracks to a level1detect dataset.

    Parameters
    ----------
    dat : xarray.Dataset
        level1detect data of one camera and 10-min file (dimension ``pid``), with
        ``capture_time``, ``position_centroid``, ``position_upperLeft``, ``Droi`` and
        ``area``.
    config : addict.Dict
        Settings; uses ``config.fps`` and ``config.insects.tracking``.
    role, stamp : str, optional
        Camera role and file stamp for the global track id.

    Returns
    -------
    xarray.Dataset
        The input with ``track_id`` (``pid``) and the summary variables
        ``track_start_time``, ``track_end_time``, ``track_n_detections`` and
        ``track_n_frames`` and the global id ``track_global`` (dimension ``track``).
    """
    settings = config.insects.tracking
    position = dat["position_centroid"].values
    bbox = np.concatenate(
        [dat["position_upperLeft"].values, dat["Droi"].values], axis=1
    )
    merge = settings.get("mergeDistancePx")
    trackId = assignTracks(
        dat["capture_time"].values,
        position,
        dat["area"].values,
        config.fps,
        settings.maxFrameGap,
        settings.maxJumpPx,
        settings.sizeWeight,
        settings.maxCost,
        maxDriftPx=settings.get("maxDriftPx"),
        gapWeight=settings.get("gapWeight", 0.0),
        bbox=bbox,
        mergeDistancePx=merge,
    )
    parallel = settings.get("parallel") or {}
    if parallel.get("enabled", False):
        trackId = mergeParallelTracks(
            trackId,
            dat["capture_time"].values,
            position,
            config.fps,
            parallel.minSharedFrames,
            parallel.minSharedFraction,
            parallel.maxSeparationPx,
        )
    out = dat.copy()
    out["track_id"] = (("pid",), trackId.astype(np.int32))
    out["track_id"].attrs["long_name"] = "track number within this file and camera"
    summary = trackSummary(dat["capture_time"].values, trackId)
    for name, text in TRACK_VARIABLES.items():
        out[name] = (("track",), summary[name].values)
        out[name].attrs["long_name"] = text
    out = out.assign_coords(track=summary.index.values.astype(np.int32))
    out["track_global"] = (("track",), globalIds(stamp, role, summary.index.values))
    out["track_global"].attrs["long_name"] = (
        "global track id YYYYMMDD-HHMMSS_camera_n, shared by the parts of a track "
        "that continues over files"
    )
    return out


def isRound(dat, config):
    """
    Flag round detections, which are raindrops and are removed before tracking.

    A detection is round if its aspect ratio (``cv2.fitEllipseDirect``) is above
    ``config.insects.roundFilter.minAspectRatio`` and its complexity (perimeter
    relative to the perimeter of the area-equivalent circle) is below
    ``config.insects.roundFilter.maxComplexity``. Insects are rarely round, so only
    the occasional round-looking frame of an insect is lost, not the insect.

    Parameters
    ----------
    dat : xarray.Dataset
        level1detect data with ``aspectRatio``, ``perimeter`` and ``area``.
    config : addict.Dict
        Settings.

    Returns
    -------
    numpy.ndarray of bool
        True for round detections (dimension ``pid``).
    """
    settings = config.insects.get("roundFilter") or {}
    if not settings.get("enabled", True):
        return np.zeros(dat.sizes["pid"], dtype=bool)
    aspectRatio = dat["aspectRatio"].isel(fitMethod=0).values
    with np.errstate(divide="ignore", invalid="ignore"):
        complexity = dat["perimeter"].values / (
            np.pi * np.sqrt(4 * dat["area"].values / np.pi)
        )
    return (aspectRatio > settings.minAspectRatio) & (
        complexity < settings.maxComplexity
    )


def _write(ds, fname):
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    ds.to_netcdf(fname + ".tmp")
    os.replace(fname + ".tmp", fname)


def trackFile(fname, config, role, skipExisting=True):
    """
    Track the detections of one level1detect file and write the level 2 file.

    Parameters
    ----------
    fname : str
        level1detect file (new insect detection) of one camera.
    config : addict.Dict
        Settings, see `visssinsects.config.readSettings`.
    role : str
        "leader" or "follower".
    skipExisting : bool, optional
        Do nothing if the output exists.

    Returns
    -------
    str or None
        Name of the level2track file, None if there were no detections (an existing
        file of an earlier run is then deleted).
    """
    stamp = os.path.basename(fname).split("_")[-1][: -len(".nc")]
    outName = paths.levelFile(config, "level2track", config[role], stamp)
    if skipExisting and os.path.isfile(outName):
        return outName
    with xr.open_dataset(fname) as ds:
        dat = ds.load()
    if dat.sizes.get("pid", 0) == 0:
        paths.removeStale([outName])
        return None
    round_ = isRound(dat, config)
    dat = dat.isel(pid=~round_)
    if dat.sizes["pid"] == 0:
        paths.removeStale([outName])
        return None
    out = trackDataset(dat, config, role, stamp)
    out.attrs["n_round_removed"] = int(round_.sum())
    out.attrs["source_level1detect"] = os.path.basename(fname)
    out.attrs["camera_role"] = role
    _write(out, outName)
    return outName


def _trackEnds(ds):
    """
    First and last object of every track of a level2track dataset.

    Returns
    -------
    pandas.DataFrame
        Index ``track``; ``start``, ``end`` (datetime64), ``x0``, ``y0``, ``area0`` (first
        frame) and ``x1``, ``y1``, ``area1`` (last frame); positions are the area
        weighted centroids of the detections in that frame.
    """
    c = ds["position_centroid"].values.astype(float)
    area = ds["area"].values.astype(float)
    df = pd.DataFrame(
        {
            "trk": ds["track_id"].values,
            "t": ds["capture_time"].values,
            "area": area,
            "wx": c[:, 0] * area,
            "wy": c[:, 1] * area,
        }
    )
    cols = {}
    for suffix, fn in (("0", "min"), ("1", "max")):
        ref = df.groupby("trk")["t"].transform(fn)
        sel = df[df["t"] == ref].groupby("trk")[["area", "wx", "wy"]].sum()
        cols[f"x{suffix}"] = sel["wx"] / sel["area"]
        cols[f"y{suffix}"] = sel["wy"] / sel["area"]
        cols[f"area{suffix}"] = sel["area"]
    cols["start"] = df.groupby("trk")["t"].min()
    cols["end"] = df.groupby("trk")["t"].max()
    out = pd.DataFrame(cols)
    out.index.name = "track"
    return out


def stitchPair(endsA, endsB, config):
    """
    Which tracks of a file continue tracks of the previous file.

    A track that starts at most ``maxFrameGap`` frames after the end of a track of the
    previous file is a candidate; the pairs are assigned one to one with the same cost
    as within a file (`pairCost`).

    Parameters
    ----------
    endsA, endsB : pandas.DataFrame
        Output of `_trackEnds` of the earlier and the later file.
    config : addict.Dict
        Settings, uses ``config.fps`` and ``config.insects.tracking``.

    Returns
    -------
    dict
        Track number in the later file -> track number in the earlier file.
    """
    p = config.insects.tracking
    if len(endsA) == 0 or len(endsB) == 0:
        return {}
    gap = (
        (endsB["start"].values[None, :] - endsA["end"].values[:, None])
        .astype("timedelta64[ns]")
        .astype(float)
        * 1e-9
        * config.fps
    )
    dist = np.hypot(
        endsA["x1"].values[:, None] - endsB["x0"].values[None, :],
        endsA["y1"].values[:, None] - endsB["y0"].values[None, :],
    )
    cost = pairCost(
        dist,
        gap,
        endsA["area1"].values[:, None],
        endsB["area0"].values[None, :],
        p.maxFrameGap,
        p.maxJumpPx,
        p.sizeWeight,
        p.maxCost,
        p.get("maxDriftPx"),
        p.get("gapWeight", 0.0),
    )
    # only tracks that continue over the file boundary: later, and within the gap
    cost = np.where((gap > 0) & (gap <= p.maxFrameGap + 0.5), cost, p.maxCost + 1.0)
    rows, cols = linear_sum_assignment(cost)
    return {
        int(endsB.index[col]): int(endsA.index[row])
        for row, col in zip(rows, cols)
        if cost[row, col] <= p.maxCost
    }


def stitchFiles(fnames, config, role):
    """
    Join tracks over the boundaries of consecutive level2track files of one camera.

    The files must be the level2track files of one camera and one day. A track that
    continues a track of the previous file (see `stitchPair`) gets its ``track_global``
    id; chains over several files get the id of the first part. The files are rewritten
    where the ids change. The function can be run repeatedly (the ids are always
    derived from the file names, not from the previous result).

    Parameters
    ----------
    fnames : list of str
        level2track files, any order.
    config : addict.Dict
        Settings; ``config.insects.tracking.stitchFiles`` switches stitching off.
    role : str
        "leader" or "follower".

    Returns
    -------
    int
        Number of tracks that continue a track of the previous file.
    """
    fnames = sorted(fnames, key=fileStamp)
    stitch = config.insects.tracking.get("stitchFiles", True)
    previous, nLinks = None, 0
    for fname in fnames:
        with xr.open_dataset(fname) as ds:
            ds = ds.load()
        tracks = ds["track"].values
        gid = globalIds(fileStamp(fname), role, tracks)
        ends = _trackEnds(ds)
        if stitch and previous is not None:
            links = stitchPair(previous["ends"], ends, config)
            for trk, prevTrk in links.items():
                gid[list(tracks).index(trk)] = previous["gid"][prevTrk]
            nLinks += len(links)
        if "track_global" not in ds or not np.array_equal(
            ds["track_global"].values.astype(str), gid.astype(str)
        ):
            ds["track_global"] = (("track",), gid)
            ds["track_global"].attrs["long_name"] = (
                "global track id YYYYMMDD-HHMMSS_camera_n, shared by the parts of a "
                "track that continues over files"
            )
            _write(ds, fname)
        previous = {"ends": ends, "gid": dict(zip(tracks.tolist(), gid))}
    return nLinks
