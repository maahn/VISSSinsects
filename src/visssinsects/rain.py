"""
Rain and data availability per 10-min interval.

Raindrops are recognised by their shape (`visssinsects.tracking.isRound`) and are removed
before tracking. This module keeps that information as a product: for every interval of
a day and every camera it gives

- ``status``: ``observed`` (insect detection ran), ``no_video`` (frame metadata but no
  video, a data gap), ``failed`` (detection failed) or ``missing`` (no data at all),
- ``n_detections``, ``n_round`` and ``n_drops`` (isolated round detections, see
  `isolatedRound`) of the insect detection (observed intervals),
- ``skipped_frames``: fraction of the frames the detection skipped because they held more
  than ``level1detect.maxMovingObjects`` objects (`skippedFrames`),

and the rain flag of the interval (`rainFlag`).
"""

import glob
import os

import numpy as np
import pandas as pd
import VISSSlib
import xarray as xr

from . import paths
from .tracking import isRound

STATUSES = ["observed", "no_video", "failed", "missing"]
ROLES = ("leader", "follower")


def _dayIntervals(day):
    start = pd.Timestamp(day)
    return pd.date_range(start, start + pd.Timedelta("23h50min"), freq="10min")


def _rawIntervals(config, camera, day, level):
    """Intervals of a day with a level 0 file (``level0`` video or ``level0txt``)."""
    previous = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    stamps = []
    for d in (previous, day):
        for fname in VISSSlib.files.FindFiles(d, camera, config).listFiles(level):
            stamps.append(os.path.basename(fname).split("_")[-2])
    if len(stamps) == 0:
        return set()
    times = pd.to_datetime(pd.Series(stamps), format="%Y%m%d-%H%M%S")
    intervals = paths.intervalOf(times)
    return set(intervals[intervals.strftime("%Y%m%d") == day])


def skippedFrames(fname, config):
    """
    Frames of a video that the detection skipped because of too many objects.

    The detection (VISSSlib ``detection.detectParticles``) drops every frame with more
    than ``config.level1detect.maxMovingObjects`` objects, as the original insect code
    did. Dense rain can exceed this limit, so that the insects of those frames are lost.

    Parameters
    ----------
    fname : str
        metaDetection file of the video.
    config : addict.Dict
        Settings.

    Returns
    -------
    tuple of int
        Number of frames and number of skipped frames.
    """
    with xr.open_dataset(fname) as ds:
        moving = ds["movingObjects"].values
    return moving.size, int((moving > config.level1detect.maxMovingObjects).sum())


def isolatedRound(dat, config):
    """
    Round detections without any other detection nearby in the neighbouring frames.

    A raindrop crosses the image within one frame, a round insect (or a defocused
    insect that looks round) stays for several frames. A round detection is isolated
    if no detection lies within ``config.insects.rain.isolationDistancePx`` of its
    centre in the ``config.insects.rain.isolationFrames`` frames before and after.

    Parameters
    ----------
    dat : xarray.Dataset
        Detections with ``aspectRatio``, ``perimeter``, ``area``, ``capture_id``,
        ``position_upperLeft`` and ``Droi``.
    config : addict.Dict
        Settings.

    Returns
    -------
    numpy.ndarray
        Boolean per detection: round and isolated.
    """
    settings = config.insects.rain
    rnd = np.asarray(isRound(dat, config)).astype(bool)
    frames = dat["capture_id"].values.astype(np.int64)
    centre = dat["position_upperLeft"].values.astype(float) + dat["Droi"].values / 2
    byFrame = pd.Series(np.arange(len(frames))).groupby(frames).apply(np.asarray)
    out = rnd.copy()
    for i in np.flatnonzero(rnd):
        for gap in range(1, settings.isolationFrames + 1):
            others = [
                byFrame[f] for f in (frames[i] - gap, frames[i] + gap) if f in byFrame
            ]
            if len(others) == 0:
                continue
            dist = np.hypot(*(centre[np.concatenate(others)] - centre[i]).T)
            if (dist <= settings.isolationDistancePx).any():
                out[i] = False
                break
    return out


def detectionCounts(fname, config):
    """
    Detections in a level1detect file.

    Returns
    -------
    tuple of int
        Number of detections, of round ones, and of isolated round ones (raindrops,
        see `isolatedRound`).
    """
    with xr.open_dataset(fname) as ds:
        if ds.sizes.get("pid", 0) == 0:
            return 0, 0, 0
        dat = ds[
            [
                "aspectRatio",
                "perimeter",
                "area",
                "capture_id",
                "position_upperLeft",
                "Droi",
            ]
        ].load()
    nRound = int(np.asarray(isRound(dat, config)).sum())
    return dat.sizes["pid"], nRound, int(isolatedRound(dat, config).sum())


def intervalRain(config, day):
    """
    Rain and availability of every 10-min interval of a day.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.

    Returns
    -------
    pandas.DataFrame
        Index ``interval`` (all 144 of the day); per camera role the columns
        ``{role}_status``, ``{role}_n_detections``, ``{role}_n_round``,
        ``{role}_n_drops`` and ``{role}_skipped_frames`` (fraction of the frames
        skipped by the detection, `skippedFrames`), and ``rain`` (`rainFlag`).
    """
    intervals = _dayIntervals(day)
    out = pd.DataFrame(index=pd.Index(intervals, name="interval"))
    for role in ROLES:
        camera = config[role]
        tab = paths.listIntervalFiles(
            config, "level1detect", camera, day, includeStatus=True, byInterval=True
        )
        nDet = pd.Series(0, index=intervals)
        nRound = pd.Series(0, index=intervals)
        nDrops = pd.Series(0, index=intervals)
        nFrames = pd.Series(0, index=intervals)
        nSkipped = pd.Series(0, index=intervals)
        meta = paths.listIntervalFiles(
            config, "metaDetection", camera, day, byInterval=True
        )
        for interval, fname in zip(meta["interval"], meta["fname"]):
            if interval in nFrames.index:
                frames, skipped = skippedFrames(fname, config)
                nFrames[interval] += frames
                nSkipped[interval] += skipped
        status = pd.Series("missing", index=intervals, dtype=object)
        videos = _rawIntervals(config, camera, day, "level0")
        txts = _rawIntervals(config, camera, day, "level0txt")
        status[[i in txts and i not in videos for i in intervals]] = "no_video"
        for interval, group in tab.groupby("interval"):
            if interval not in status.index:
                continue
            if group["status"].isin(["ok", "nodata"]).any():
                status[interval] = "observed"
            elif (group["status"] == "broken").any():
                status[interval] = "failed"
            for fname in group.loc[group["status"] == "ok", "fname"]:
                n, r, drops = detectionCounts(fname, config)
                nDet[interval] += n
                nRound[interval] += r
                nDrops[interval] += drops
        out[f"{role}_status"] = status.values
        out[f"{role}_n_detections"] = nDet.values
        out[f"{role}_n_round"] = nRound.values
        out[f"{role}_n_drops"] = nDrops.values
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"{role}_skipped_frames"] = np.where(
                nFrames.values > 0, nSkipped.values / nFrames.values, np.nan
            )
    out["rain"] = rainFlag(out, config)
    return out


def rainFlag(table, config):
    """
    Rain flag of the intervals.

    An interval is rainy if in a camera that observed it at least
    ``config.insects.rain.minDrops`` isolated round detections (`isolatedRound`) were
    found and these are at least ``config.insects.rain.minDropFraction`` of all its
    detections, or if at least ``config.insects.rain.denseDrops`` drops were found
    whatever their fraction (in dense rain few drops are isolated).

    Parameters
    ----------
    table : pandas.DataFrame
        Interval table of `intervalRain` (``{role}_status``, ``{role}_n_drops``,
        ``{role}_n_detections``).
    config : addict.Dict
        Settings.

    Returns
    -------
    numpy.ndarray of float
        1 (rain), 0 (no rain) or NaN (no camera observed the interval).
    """
    settings = config.insects.rain
    rain = np.zeros(len(table), dtype=bool)
    known = np.zeros(len(table), dtype=bool)
    for role in ROLES:
        status = table[f"{role}_status"].values
        drops = table[f"{role}_n_drops"].values.astype(float)
        nDet = table[f"{role}_n_detections"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = np.where(nDet > 0, drops / nDet, 0.0)
        observed = status == "observed"
        rain |= observed & (
            ((drops >= settings.minDrops) & (fraction >= settings.minDropFraction))
            | (drops >= settings.denseDrops)
        )
        known |= observed
    return np.where(known, rain.astype(float), np.nan)
