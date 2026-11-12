"""Level 0: statistics of the standard VISSSlib level1detect files per 10-min file.

The statistics describe how many particles the standard (snow) detection found in a
file and how round they are. They are the basis for a simple screening of rain versus
insect candidates. No thresholds are applied here.
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

# aspect ratio (cv2.fitEllipseDirect) above which a particle counts as round
ROUND_ASPECT_RATIO = 0.8
# the legacy regression needs more than this number of particles
MIN_PARTICLES_REGRESSION = 10

STATISTICS = [
    "n_particles",
    "Dmax_median",
    "fraction_round",
    "complexity_median",
    "legacy_slope",
    "legacy_intercept",
    "legacy_correlation",
]

_reFile = re.compile(
    r"level1detect_.*_(?P<camera>leader|follower)_[^_]+_"
    r"(?P<time>\d{8}-\d{6})\.nc(?P<suffix>.*)$"
)


def _emptyStatistics(status):
    stats = {key: np.nan for key in STATISTICS}
    stats["n_particles"] = 0
    stats["status"] = status
    return stats


def intervalStatistics(fname):
    """
    Particle statistics of one standard VISSSlib level1detect file (one 10-min file).

    Parameters
    ----------
    fname : str
        level1detect netCDF file. Placeholder files of VISSSlib (``*.nc.nodata``,
        ``*.nc.broken.txt``), unreadable files and files without particles are
        accepted as well.

    Returns
    -------
    dict
        - ``n_particles`` : number of detected particles (0 if there is no data)
        - ``Dmax_median`` : median maximum dimension [px]
        - ``fraction_round`` : fraction of particles with an aspect ratio
          (``fitMethod`` index 0, cv2.fitEllipseDirect) above 0.8, relative to the
          particles with a finite aspect ratio
        - ``complexity_median`` : median of perimeter / (π · sqrt(4 · area / π)),
          i.e. the perimeter relative to the perimeter of the area-equivalent circle
          (close to 1 for a circle; it can be slightly below 1 for small particles
          because of the pixel discretisation)
        - ``legacy_slope``, ``legacy_intercept``, ``legacy_correlation`` : linear
          regression and Pearson correlation of the circle perimeter π · Dmax
          against the perimeter as in the legacy ``MeteorLimits_Auwald.py``
          (``np.polyfit(perimeter, π · Dmax, 1)``); only for more than 10 particles
        - ``status`` : "ok", "nodata" (VISSSlib found no particles), "broken"
          (VISSSlib could not process the video), "empty" (file without particles)
          or "unreadable"

        All statistics except ``n_particles`` are NaN unless ``status`` is "ok".
    """
    if fname.endswith(".nodata"):
        return _emptyStatistics("nodata")
    if fname.endswith(".broken.txt"):
        return _emptyStatistics("broken")

    try:
        with xr.open_dataset(fname) as dat:
            if dat.sizes.get("pid", 0) == 0:
                return _emptyStatistics("empty")
            Dmax = dat["Dmax"].values.astype(float)
            area = dat["area"].values.astype(float)
            perimeter = dat["perimeter"].values.astype(float)
            aspectRatio = dat["aspectRatio"].isel(fitMethod=0).values.astype(float)
    except (OSError, ValueError, KeyError, RuntimeError):
        return _emptyStatistics("unreadable")

    stats = _emptyStatistics("ok")
    stats["n_particles"] = len(Dmax)
    stats["Dmax_median"] = np.nanmedian(Dmax)

    hasAspectRatio = np.isfinite(aspectRatio)
    if hasAspectRatio.any():
        stats["fraction_round"] = np.mean(
            aspectRatio[hasAspectRatio] > ROUND_ASPECT_RATIO
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        complexity = perimeter / (np.pi * np.sqrt(4 * area / np.pi))
    complexity = complexity[np.isfinite(complexity)]
    if len(complexity) > 0:
        stats["complexity_median"] = np.median(complexity)

    circlePerimeter = np.pi * Dmax
    valid = np.isfinite(perimeter) & np.isfinite(circlePerimeter)
    if (valid.sum() > MIN_PARTICLES_REGRESSION) and (np.ptp(perimeter[valid]) > 0):
        slope, intercept = np.polyfit(perimeter[valid], circlePerimeter[valid], 1)
        stats["legacy_slope"] = slope
        stats["legacy_intercept"] = intercept
        if np.ptp(circlePerimeter[valid]) > 0:
            stats["legacy_correlation"] = np.corrcoef(
                perimeter[valid], circlePerimeter[valid]
            )[0, 1]
    return stats


def listFiles(config, period=None):
    """
    List the standard level1detect files of both cameras for the insect period.

    Parameters
    ----------
    config : addict.Dict
        Insect configuration; uses ``config.insects.level0.standardLevel1detect``
        (layout ``YYYY/MM/DD/level1detect_*.nc``), ``config.insects.period`` and the
        camera names ``config.leader`` and ``config.follower``.
    period : tuple of int or str, optional
        First and last day (YYYYMMDD) to list, default ``config.insects.period``.

    Returns
    -------
    pandas.DataFrame
        Columns ``time`` (start time in the file name, UTC, time-zone naive),
        ``camera`` ("leader" or "follower") and ``fname``. VISSSlib placeholder
        files (``.nodata``, ``.broken.txt``) are included; if a netCDF file and a
        placeholder exist for the same time, only the netCDF file is listed.
    """
    path = config.insects.level0.standardLevel1detect
    period = config.insects.period if period is None else period
    start, end = [pd.to_datetime(str(day)) for day in period]
    cameras = {"leader": config.leader, "follower": config.follower}

    rows = []
    for day in pd.date_range(start, end, freq="1D"):
        pattern = os.path.join(path, day.strftime("%Y/%m/%d"), "level1detect_*.nc*")
        for fname in sorted(glob.glob(pattern)):
            match = _reFile.match(os.path.basename(fname))
            if match is None:
                continue
            camera = match.group("camera")
            if cameras[camera] not in os.path.basename(fname):
                continue
            if match.group("suffix") not in ("", ".nodata", ".broken.txt"):
                continue
            rows.append(
                {
                    "time": pd.to_datetime(match.group("time"), format="%Y%m%d-%H%M%S"),
                    "camera": camera,
                    "fname": fname,
                    "isData": match.group("suffix") == "",
                }
            )
    files = pd.DataFrame(rows, columns=["time", "camera", "fname", "isData"])
    files = files.sort_values(["time", "camera", "isData"])
    files = files.drop_duplicates(["time", "camera"], keep="last")
    return files.drop(columns="isData").reset_index(drop=True)


def collectStatistics(config, nJobs=16):
    """
    Collect ``intervalStatistics`` for all files of the insect period.

    Parameters
    ----------
    config : addict.Dict
        Insect configuration, see ``listFiles``.
    nJobs : int, optional
        Number of parallel processes.

    Returns
    -------
    pandas.DataFrame
        One row per file and camera with ``time`` (start time in the file name, UTC),
        ``interval`` (start of the 10-min interval that contains ``time``; a file
        that starts up to 5 s before a 10-min mark belongs to the next interval,
        because videos often start a second early), ``camera``, the statistics of
        ``intervalStatistics``
        and ``fname``. A restart of the data acquisition can give more than one file
        per camera and interval.
    """
    files = listFiles(config)
    stats = Parallel(n_jobs=nJobs)(
        delayed(intervalStatistics)(fname) for fname in files["fname"]
    )
    stats = pd.DataFrame(stats, index=files.index)
    out = pd.concat([files[["time", "camera"]], stats, files[["fname"]]], axis=1)
    interval = (out["time"] + pd.Timedelta(seconds=5)).dt.floor("10min")
    out.insert(1, "interval", interval)
    return out


def isHeavyRain(stats, config):
    """
    Flag files dominated by rain, which are skipped by the insect detection.

    A file is rain if the standard detection found many particles and a large part
    of them is round: ``n_particles > config.insects.level0.rainMinParticles`` and
    ``fraction_round > config.insects.level0.rainMinFractionRound``. The aim is only
    to save processing time: light rain is kept, because insect activity during
    rain is analysed.

    Parameters
    ----------
    stats : pandas.DataFrame
        Output of ``collectStatistics``.
    config : addict.Dict
        Insect configuration.

    Returns
    -------
    pandas.Series of bool
    """
    settings = config.insects.level0
    return (stats["n_particles"] > settings.rainMinParticles) & (
        stats["fraction_round"] > settings.rainMinFractionRound
    )
