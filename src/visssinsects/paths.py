"""File names of the insect products (levels 2, 2.5 and 3) and 10-min interval handling.

The level1detect files are written by VISSSlib (``VISSSlib.detection.detectParticles``)
into ``config.pathOut``. The products of this package use the same directory layout
``{pathOut}/{level}/YYYY/MM/DD`` and a similar file name, so that they sit next to the
level1detect files.
"""

import glob
import os
import re

import pandas as pd

# file names of the products, e.g. level2track_V0.1.0_auwald_leader_20240616-000000.nc
_reStamp = re.compile(r"_(?P<stamp>\d{8}(?:-\d{6})?)\.nc(?P<suffix>.*)$")
_STATUS = {"": "ok", ".nodata": "nodata", ".broken.txt": "broken"}


def stampOf(fname):
    """Time stamp (YYYYMMDD-HHMMSS or YYYYMMDD) in a product file name, None if absent."""
    match = _reStamp.search(os.path.basename(fname))
    return None if match is None else match.group("stamp")


def removeStale(fnames):
    """
    Delete outputs of an earlier run that the current inputs no longer produce.

    A product is only written if there is something to write (e.g. a track file needs
    detections). Without removal, an output of an earlier run with other settings
    would survive and be read by the following levels.

    Parameters
    ----------
    fnames : iterable of str
        Files to delete; missing ones are ignored.

    Returns
    -------
    list of str
        Deleted files.
    """
    removed = []
    for fname in fnames:
        if os.path.isfile(fname):
            os.remove(fname)
            removed.append(fname)
    return removed


def levelDir(config, level, day):
    """
    Directory of a product for one day.

    Parameters
    ----------
    config : addict.Dict
        Settings with ``pathOut`` containing the placeholder ``{level}``.
    level : str
        Product name, e.g. ``level2track``.
    day : str
        Day as YYYYMMDD (longer strings are truncated).

    Returns
    -------
    str
    """
    day = str(day)[:8]
    base = config["pathOut"].format(
        level=level, site=config.site, version=config.get("version", "")
    )
    return os.path.join(base, day[:4], day[4:6], day[6:8])


def levelFile(config, level, camera, stamp):
    """
    File name of a product.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    level : str
        Product name: ``level2track`` (per camera), ``level2match`` (both cameras),
        ``level3insects`` (daily, both cameras).
    camera : str
        Camera name, or "both".
    stamp : str or pandas.Timestamp
        Start of the 10-min interval (YYYYMMDD-HHMMSS) or the day (YYYYMMDD).

    Returns
    -------
    str
        Full path.
    """
    from . import __version__

    if isinstance(stamp, pd.Timestamp):
        stamp = stamp.strftime("%Y%m%d-%H%M%S")
    name = f"{level}_V{__version__}_{config.site}_{camera}_{stamp}.nc"
    return os.path.join(levelDir(config, level, stamp), name)


def intervalOf(time, graceSeconds=5):
    """
    10-min interval a file start time belongs to.

    Videos often start a second before the full 10 min, so times up to
    ``graceSeconds`` before a mark belong to the following interval (as in level 0).

    Parameters
    ----------
    time : pandas.Timestamp or array-like
        File start time(s).
    graceSeconds : int, optional
        Tolerance in seconds.

    Returns
    -------
    pandas.Timestamp or pandas.DatetimeIndex
    """
    if isinstance(time, pd.Timestamp):
        return (time + pd.Timedelta(seconds=graceSeconds)).floor("10min")
    time = pd.DatetimeIndex(pd.to_datetime(time))
    return (time + pd.Timedelta(seconds=graceSeconds)).floor("10min")


def listIntervalFiles(
    config, level, camera, day, includeStatus=False, byInterval=False
):
    """
    List the product files of one camera for one day.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    level : str
        Product name, e.g. ``level1detect`` or ``level2track``.
    camera : str
        Camera name (``config.leader`` or ``config.follower``).
    day : str
        Day as YYYYMMDD.
    includeStatus : bool, optional
        Also list the VISSSlib placeholder files ``*.nc.nodata`` (processed, no
        particles) and ``*.nc.broken.txt`` (processing failed).
    byInterval : bool, optional
        List the files whose 10-min interval (see `intervalOf`) is on ``day`` instead
        of the files in the directory of ``day``. They differ at midnight: a video
        started at 23:59:59 is stored under the previous day but belongs to the 00:00
        interval of ``day``.

    Returns
    -------
    pandas.DataFrame
        Columns ``interval`` (see `intervalOf`), ``fname`` and ``status`` ("ok",
        "nodata" or "broken"), sorted by time. Without ``includeStatus`` only the
        netCDF files are listed.
    """
    days = [day]
    if byInterval:
        previous = pd.Timestamp(day) - pd.Timedelta(days=1)
        days = [previous.strftime("%Y%m%d"), day]
    fnames = []
    for d in days:
        pattern = os.path.join(levelDir(config, level, d), f"{level}_*{camera}*_*.nc*")
        fnames += sorted(glob.glob(pattern))
    rows = []
    for fname in fnames:
        match = _reStamp.search(fname)
        if match is None:
            continue
        status = _STATUS.get(match.group("suffix"))
        if status is None or (status != "ok" and not includeStatus):
            continue
        time = pd.to_datetime(match.group("stamp"), format="%Y%m%d-%H%M%S")
        rows.append({"interval": intervalOf(time), "fname": fname, "status": status})
    out = pd.DataFrame(rows, columns=["interval", "fname", "status"])
    if byInterval:
        onDay = pd.DatetimeIndex(out["interval"]).strftime("%Y%m%d") == day
        out = out[onDay].reset_index(drop=True)
    return out
