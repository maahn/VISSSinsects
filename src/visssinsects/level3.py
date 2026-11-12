"""Level 3: one row per insect.

An insect is a matched pair of leader and follower tracks, or a track seen by one camera
only (level 2.5). Every insect is one row, so insects are counted exactly once. The
daily files hold the insect table and a table of the observed 10-min intervals, so that
counts can be normalised by the time the instrument actually observed.

Parameters are in ``config.insects.level3``.
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

from . import paths


def biomass(FWL, config):
    """
    Dry mass from the forewing length (Mazon et al. 2020).

    ``ln(W) = slope * ln(FWL) + intercept`` with W in mg and FWL in mm.

    Parameters
    ----------
    FWL : float or array-like
        Forewing length [mm].
    config : addict.Dict
        Settings; uses ``config.insects.level3.biomass``.

    Returns
    -------
    float or numpy.ndarray
        Dry mass [mg]; NaN where FWL is not finite or not positive (no default value).
    """
    coeff = config.insects.level3.biomass
    FWL = np.asarray(FWL, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mass = np.exp(coeff.slope * np.log(FWL) + coeff.intercept)
    return np.where(np.isfinite(FWL) & (FWL > 0), mass, np.nan)[()]


def insectFeatures(detections, nFrames, config):
    """
    Features of one insect from its detections in one or both cameras.

    Parameters
    ----------
    detections : list of xarray.Dataset
        Detections (dimension ``pid``) of the insect, one dataset per camera that saw
        it, with ``Dmax`` and ``area`` [px, px²], ``body_length`` and ``FWL`` [mm],
        ``blur`` and ``capture_time``.
    nFrames : list of int
        Number of frames with a detection for each dataset.
    config : addict.Dict
        Settings; the pixel size is ``config.calibration.slope`` [mm/px].

    Returns
    -------
    dict
        ``start_time``, ``end_time``, ``n_frames`` (maximum over the cameras),
        ``Dmax_max``, ``Dmax_median`` [mm], ``area_median`` [mm²], ``body_length``
        (maximum of the finite values over all frames) [mm], ``FWL`` (maximum of the
        finite values below ``maxFWL``) [mm], ``biomass_mg`` (NaN without FWL),
        ``blur_median`` and the quality flags ``enough_frames`` and ``sharp``.
    """
    settings = config.insects.level3
    slope = config.calibration.slope

    def collect(name):
        return np.concatenate([d[name].values.astype(float) for d in detections])

    times = np.concatenate([d["capture_time"].values for d in detections])
    bodyLength = collect("body_length")
    bodyLength = bodyLength[np.isfinite(bodyLength)]
    FWL = collect("FWL")
    FWL = FWL[np.isfinite(FWL) & (FWL > 0) & (FWL < settings.maxFWL)]
    FWLmax = FWL.max() if len(FWL) > 0 else np.nan
    blur = np.nanmedian(collect("blur"))
    nFramesMax = int(max(nFrames))
    return {
        "start_time": times.min(),
        "end_time": times.max(),
        "n_frames": nFramesMax,
        "Dmax_max": np.nanmax(collect("Dmax")) * slope,
        "Dmax_median": np.nanmedian(collect("Dmax")) * slope,
        "area_median": np.nanmedian(collect("area")) * slope**2,
        "body_length": bodyLength.max() if len(bodyLength) > 0 else np.nan,
        "FWL": FWLmax,
        "biomass_mg": biomass(FWLmax, config),
        "blur_median": blur,
        "enough_frames": nFramesMax >= settings.minFramesLevel3,
        "sharp": bool(blur >= settings.minBlur),
    }


def _trackDetections(dat, trackId):
    """Detections of one track."""
    if dat is None or trackId < 0:
        return None, 0
    sub = dat.isel(pid=dat["track_id"].values == trackId)
    nFrames = int(dat["track_n_frames"].sel(track=trackId))
    return sub, nFrames


def processInterval(matchFile, leaderFile, followerFile, interval, config):
    """
    Insect table of one 10-min interval.

    Parameters
    ----------
    matchFile : str
        level2match file.
    leaderFile, followerFile : str or None
        level2track files of the interval.
    interval : pandas.Timestamp
        Start of the interval.
    config : addict.Dict
        Settings.

    Returns
    -------
    pandas.DataFrame
        One row per insect, see `processDay`.
    """
    dats = {}
    for role, fname in (("leader", leaderFile), ("follower", followerFile)):
        dats[role] = None if fname is None else xr.open_dataset(fname).load()
    with xr.open_dataset(matchFile) as ds:
        insects = ds[
            ["insect_leader_track", "insect_follower_track", "insect_n_pairs"]
        ].to_pandas()
    rows = []
    for number, (_, row) in enumerate(insects.iterrows()):
        lTrack, fTrack = int(row.insect_leader_track), int(row.insect_follower_track)
        dets, frames = [], []
        for role, trackId in (("leader", lTrack), ("follower", fTrack)):
            sub, n = _trackDetections(dats[role], trackId)
            if sub is not None:
                dets.append(sub)
                frames.append(n)
        camera = "both" if lTrack >= 0 and fTrack >= 0 else None
        camera = camera or ("leader" if lTrack >= 0 else "follower")
        features = insectFeatures(dets, frames, config)
        features.update(
            {
                "insect_id": f"{interval:%Y%m%d-%H%M%S}-{number:03d}",
                "interval_start": interval,
                "camera": camera,
                "matched": camera == "both",
                "n_matched_pairs": int(row.insect_n_pairs),
                "leader_track": lTrack,
                "follower_track": fTrack,
                "n_frames_leader": frames[0] if lTrack >= 0 else 0,
                "n_frames_follower": frames[-1] if fTrack >= 0 else 0,
            }
        )
        rows.append(features)
    for dat in dats.values():
        if dat is not None:
            dat.close()
    return pd.DataFrame(rows)


def observedIntervals(config, day):
    """
    Which 10-min intervals of a day were processed for which camera.

    An interval is observed by a camera if its level1detect file (or the VISSSlib
    placeholder for "no particles") exists. Intervals skipped because of heavy rain or
    without video are not observed.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.

    Returns
    -------
    pandas.DataFrame
        Index ``interval``; columns ``leader_observed`` and ``follower_observed``.
    """
    tabs = {}
    for role in ("leader", "follower"):
        tab = paths.listIntervalFiles(
            config, "level1detect", config[role], day, includeStatus=True
        )
        tabs[role] = pd.Series(
            tab["status"].isin(["ok", "nodata"]).values, tab.interval
        )
        tabs[role] = tabs[role].groupby(level=0).any()
    out = pd.DataFrame(tabs).fillna(False).astype(bool)
    out.columns = ["leader_observed", "follower_observed"]
    out.index.name = "interval"
    return out


def processDay(config, day, skipExisting=False):
    """
    Level 3 for one day: write ``level3insects`` as netCDF.

    The columns of the insect table are

    ``insect_id``, ``interval_start`` (10-min interval, the observing interval),
    ``camera`` ("both", "leader", "follower"), ``matched``, ``n_matched_pairs``,
    ``leader_track``, ``follower_track``, ``start_time``, ``end_time``,
    ``n_frames`` (maximum over the cameras), ``n_frames_leader``,
    ``n_frames_follower``, ``Dmax_max``, ``Dmax_median`` [mm], ``area_median`` [mm²],
    ``body_length`` [mm], ``FWL`` [mm], ``biomass_mg``, ``blur_median``,
    ``enough_frames``, ``sharp``. See `insectFeatures`.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.
    skipExisting : bool, optional
        Do nothing if the output exists.

    Returns
    -------
    str or None
        Name of the file, None if the day has no processed intervals.
    """
    outName = paths.levelFile(config, "level3insects", "both", day)
    if skipExisting and os.path.isfile(outName):
        return outName
    observed = observedIntervals(config, day)
    if len(observed) == 0:
        return None
    # level2track files of both cameras
    tracks = {
        role: paths.listIntervalFiles(config, "level2track", config[role], day)
        .drop_duplicates("interval", keep="last")
        .set_index("interval")["fname"]
        for role in ("leader", "follower")
    }
    matches = (
        paths.listIntervalFiles(config, "level2match", "both", day)
        .drop_duplicates("interval", keep="last")
        .set_index("interval")["fname"]
    )
    tables = []
    for interval, fname in matches.items():
        tables.append(
            processInterval(
                fname,
                tracks["leader"].get(interval),
                tracks["follower"].get(interval),
                interval,
                config,
            )
        )
    insects = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    observed["n_insects"] = (
        insects.groupby("interval_start").size().reindex(observed.index).fillna(0)
        if len(insects)
        else 0
    ).astype(int)
    ds = _toDataset(insects, observed)
    os.makedirs(os.path.dirname(outName), exist_ok=True)
    ds.to_netcdf(outName + ".tmp")
    os.replace(outName + ".tmp", outName)
    return outName


def _toDataset(insects, observed):
    """Combine the insect table and the observed intervals in one dataset."""
    ds = observed.to_xarray()
    if len(insects) > 0:
        ds = xr.merge([ds, insects.set_index("insect_id").to_xarray()])
    else:
        ds = ds.assign_coords(insect_id=np.array([], dtype=str))
    return ds


def readSeason(config, days=None):
    """
    Concatenate the daily level 3 files into pandas tables.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    days : iterable of str, optional
        Days (YYYYMMDD) to read, default all days of ``config.insects.period``.

    Returns
    -------
    pandas.DataFrame
        One row per insect of all days.
    pandas.DataFrame
        One row per 10-min interval with ``leader_observed``, ``follower_observed``
        and ``n_insects``; use it to normalise counts by the observed time.
    """
    if days is None:
        start, end = [pd.to_datetime(str(d)) for d in config.insects.period]
        days = [d.strftime("%Y%m%d") for d in pd.date_range(start, end, freq="1D")]
    insects, intervals = [], []
    for day in days:
        fname = paths.levelFile(config, "level3insects", "both", day)
        if not os.path.isfile(fname):
            continue
        with xr.open_dataset(fname) as ds:
            ds = ds.load()
        intervals.append(
            ds[["leader_observed", "follower_observed", "n_insects"]].to_dataframe()
        )
        if "insect_id" in ds.dims and ds.sizes["insect_id"] > 0:
            insects.append(ds.drop_dims("interval").to_dataframe().reset_index())
    insectTable = pd.concat(insects, ignore_index=True) if insects else pd.DataFrame()
    intervalTable = pd.concat(intervals) if intervals else pd.DataFrame()
    return insectTable, intervalTable
