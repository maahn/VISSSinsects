"""
Rain and data availability per 10-min interval.

Raindrops are recognised by their shape (`visssinsects.tracking.isRound`) and are removed
before tracking, and heavy rain files are not processed at all (`visssinsects.level0`).
This module keeps that information as a product: for every interval of a day and every
camera it gives

- ``status``: ``observed`` (insect detection ran), ``heavy_rain`` (skipped by the
  level 0 screening), ``no_video`` (frame metadata but no video, a data gap), ``failed``
  (detection failed) or ``missing`` (no data at all),
- ``n_detections`` and ``n_round`` of the insect detection (observed intervals),
- ``l0_n_particles`` and ``l0_fraction_round`` of the standard VISSSlib detection used by
  the level 0 screening (also for heavy-rain intervals).

Heavy-rain intervals are observed rain, not a data gap.
"""

import glob
import os

import numpy as np
import pandas as pd
import VISSSlib
import xarray as xr

from . import level0, paths
from .tracking import isRound

STATUSES = ["observed", "heavy_rain", "no_video", "failed", "missing"]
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


def level0Statistics(config, day):
    """
    Level 0 statistics of the standard detection per interval and camera role.

    Returns
    -------
    pandas.DataFrame
        Index (``interval``, ``role``); columns ``l0_n_particles``,
        ``l0_fraction_round`` and ``heavy_rain`` (bool).
    """
    previous = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    files = level0.listFiles(config, period=(previous, day))
    if len(files) > 0:
        files["interval"] = paths.intervalOf(files["time"])
        files = files[pd.DatetimeIndex(files["interval"]).strftime("%Y%m%d") == day]
    if len(files) == 0:
        return pd.DataFrame(
            columns=["l0_n_particles", "l0_fraction_round", "heavy_rain"],
            index=pd.MultiIndex.from_arrays([[], []], names=["interval", "role"]),
        )
    stats = pd.DataFrame(
        [level0.intervalStatistics(fname) for fname in files["fname"]],
        index=files.index,
    )
    out = pd.DataFrame(
        {
            "interval": files["interval"].values,
            "role": files["camera"].values,
            "l0_n_particles": stats["n_particles"].values,
            "l0_fraction_round": stats["fraction_round"].values,
            "heavy_rain": level0.isHeavyRain(stats, config).values,
        }
    )
    return out.groupby(["interval", "role"]).agg(
        l0_n_particles=("l0_n_particles", "sum"),
        l0_fraction_round=("l0_fraction_round", "mean"),
        heavy_rain=("heavy_rain", "any"),
    )


def detectionCounts(fname, config):
    """Number of insect detections and of round ones (raindrops) in a level1detect file."""
    with xr.open_dataset(fname) as ds:
        if ds.sizes.get("pid", 0) == 0:
            return 0, 0
        dat = ds[["aspectRatio", "perimeter", "area"]].load()
    return dat.sizes["pid"], int(np.asarray(isRound(dat, config)).sum())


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
        ``{role}_l0_n_particles`` and ``{role}_l0_fraction_round``.
    """
    intervals = _dayIntervals(day)
    l0 = level0Statistics(config, day)
    out = pd.DataFrame(index=pd.Index(intervals, name="interval"))
    for role in ROLES:
        camera = config[role]
        tab = paths.listIntervalFiles(
            config, "level1detect", camera, day, includeStatus=True, byInterval=True
        )
        nDet = pd.Series(0, index=intervals)
        nRound = pd.Series(0, index=intervals)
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
                n, r = detectionCounts(fname, config)
                nDet[interval] += n
                nRound[interval] += r
        if len(l0):
            sub = l0.xs(role, level="role").reindex(intervals)
        else:
            sub = pd.DataFrame(
                index=intervals,
                columns=["l0_n_particles", "l0_fraction_round", "heavy_rain"],
            )
        heavy = sub["heavy_rain"].fillna(False).astype(bool).values
        # skipped by level 0: no insect detection file was written
        status[heavy & (status.values != "observed")] = "heavy_rain"
        out[f"{role}_status"] = status.values
        out[f"{role}_n_detections"] = nDet.values
        out[f"{role}_n_round"] = nRound.values
        out[f"{role}_l0_n_particles"] = sub["l0_n_particles"].astype(float).values
        out[f"{role}_l0_fraction_round"] = sub["l0_fraction_round"].astype(float).values
    return out
