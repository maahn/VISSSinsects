"""Level 2: tracking of insects in one camera.

Usually only one insect is in the field of view and its flight path is random, so no
motion model (Kalman filter) is used. Detections are processed frame by frame:

1. A detection continues an open track if the track was last seen at most
   ``maxFrameGap`` frames earlier (frames are 1/fps apart, the time is taken from
   ``capture_time``).
2. If one detection meets one open track, they are joined. If several detections share
   a frame or several tracks are open, the detections are assigned to the open tracks
   with the Hungarian algorithm. The cost of a pair is the centroid distance relative to
   the largest plausible jump (``maxJumpPx`` per frame) plus the dissimilarity of the
   sizes ``sizeWeight * |log(area1 / area2)|``. Pairs with a cost above ``maxCost``
   cannot be assigned.
3. Detections without an assigned track start a new track.

The parameters are in ``config.insects.tracking``.
"""

import os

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


def assignTracks(
    captureTime,
    position,
    area,
    fps,
    maxFrameGap,
    maxJumpPx,
    sizeWeight,
    maxCost,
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

    framePeriod = 1.0 / fps
    order = np.argsort(captureTime, kind="stable")
    frame = _frameGroups(captureTime[order], framePeriod)
    # per track: last time [s], last position, last area
    lastTime = []
    lastPos = []
    lastArea = []
    t0 = captureTime[order[0]]
    seconds = (captureTime - t0).astype("timedelta64[ns]").astype(float) * 1e-9
    nTracks = 0

    for frameNo in range(frame[-1] + 1):
        idx = order[frame == frameNo]
        tNow = seconds[idx].mean()
        gaps = (tNow - np.array(lastTime)) / framePeriod
        # tolerance of half a frame for jitter of the capture time
        openTracks = np.flatnonzero(gaps <= maxFrameGap + 0.5) if nTracks else []
        assigned = {}
        if len(openTracks) == 1 and len(idx) == 1:
            # the usual case: one insect, no ambiguity
            assigned[0] = int(openTracks[0])
        elif len(openTracks) > 0:
            nGap = np.maximum(gaps[openTracks], 1.0)
            dist = np.linalg.norm(
                position[idx][:, None, :] - np.array(lastPos)[openTracks], axis=-1
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                sizeDiff = np.abs(
                    np.log(area[idx][:, None] / np.array(lastArea)[openTracks])
                )
            sizeDiff = np.where(np.isfinite(sizeDiff), sizeDiff, 0.0)
            cost = dist / (maxJumpPx * nGap) + sizeWeight * sizeDiff
            # impossible pairs get a cost above the limit, so they are never kept
            cost = np.where(dist > maxJumpPx * nGap, maxCost + 1.0, cost)
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if cost[row, col] <= maxCost:
                    assigned[row] = int(openTracks[col])
        for k, det in enumerate(idx):
            if k in assigned:
                trk = assigned[k]
            else:
                trk = nTracks
                nTracks += 1
                lastTime.append(0.0)
                lastPos.append(position[det])
                lastArea.append(area[det])
            trackId[det] = trk
            lastTime[trk] = seconds[det]
            lastPos[trk] = position[det]
            lastArea[trk] = area[det]
    return trackId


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


def trackDataset(dat, config):
    """
    Add tracks to a level1detect dataset.

    Parameters
    ----------
    dat : xarray.Dataset
        level1detect data of one camera and 10-min file (dimension ``pid``), with
        ``capture_time``, ``position_centroid`` and ``area``.
    config : addict.Dict
        Settings; uses ``config.fps`` and ``config.insects.tracking``.

    Returns
    -------
    xarray.Dataset
        The input with ``track_id`` (``pid``) and the summary variables
        ``track_start_time``, ``track_end_time``, ``track_n_detections`` and
        ``track_n_frames`` (dimension ``track_id``).
    """
    settings = config.insects.tracking
    trackId = assignTracks(
        dat["capture_time"].values,
        dat["position_centroid"].values,
        dat["area"].values,
        config.fps,
        settings.maxFrameGap,
        settings.maxJumpPx,
        settings.sizeWeight,
        settings.maxCost,
    )
    out = dat.copy()
    out["track_id"] = (("pid",), trackId.astype(np.int32))
    out["track_id"].attrs["long_name"] = "track number within this file and camera"
    summary = trackSummary(dat["capture_time"].values, trackId)
    for name, text in TRACK_VARIABLES.items():
        out[name] = (("track",), summary[name].values)
        out[name].attrs["long_name"] = text
    out = out.assign_coords(track=summary.index.values.astype(np.int32))
    return out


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
        Name of the level2track file, None if there were no detections.
    """
    stamp = os.path.basename(fname).split("_")[-1][: -len(".nc")]
    outName = paths.levelFile(config, "level2track", config[role], stamp)
    if skipExisting and os.path.isfile(outName):
        return outName
    with xr.open_dataset(fname) as ds:
        dat = ds.load()
    if dat.sizes.get("pid", 0) == 0:
        return None
    out = trackDataset(dat, config)
    out.attrs["source_level1detect"] = os.path.basename(fname)
    out.attrs["camera_role"] = role
    os.makedirs(os.path.dirname(outName), exist_ok=True)
    out.to_netcdf(outName + ".tmp")
    os.replace(outName + ".tmp", outName)
    return outName
