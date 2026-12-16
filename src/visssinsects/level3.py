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

from . import paths, rain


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


def lengthStatistic(values, quantile):
    """
    Length of an insect from the values of its frames.

    Parameters
    ----------
    values : numpy.ndarray
        Valid values of the frames.
    quantile : float
        Quantile of the values; 1 is the maximum.

    Returns
    -------
    float
        NaN without values.
    """
    if len(values) == 0:
        return np.nan
    if quantile >= 1:
        return float(np.max(values))
    return float(np.quantile(values, quantile))


def validLengths(detections, config):
    """
    Valid body lengths and forewing lengths of the frames of an insect.

    Body and wing cannot be longer than the whole insect in the same frame; longer
    values are degenerate ellipse fits or body/wing split errors. FWL above
    ``config.insects.level3.maxFWL`` is ignored too.

    Parameters
    ----------
    detections : list of xarray.Dataset
        See `insectFeatures`.
    config : addict.Dict
        Settings.

    Returns
    -------
    bodyLength, FWL : numpy.ndarray
        Valid values [mm].
    """
    mmPerPx = 1e-3 / config.calibration.slope
    Dmax = np.concatenate([d["Dmax"].values.astype(float) for d in detections])
    Dmax = Dmax * mmPerPx
    bodyLength = np.concatenate(
        [d["body_length"].values.astype(float) for d in detections]
    )
    FWL = np.concatenate([d["FWL"].values.astype(float) for d in detections])
    bodyLength = bodyLength[np.isfinite(bodyLength) & (bodyLength <= Dmax)]
    FWL = FWL[
        np.isfinite(FWL)
        & (FWL > 0)
        & (FWL < config.insects.level3.maxFWL)
        & (FWL <= Dmax)
    ]
    return bodyLength, FWL


def validLegFreeLengths(detections, config):
    """
    Valid leg-free lengths of the frames of an insect.

    Excluded are frames without a value (detected before ``length_legfree`` existed or
    nothing left after the opening), fragments (Dmax below
    ``config.insects.level3.legFree.fragmentFraction`` of the median Dmax of the
    insect) and leg pieces that were tracked with the insect (leg-free length below
    ``legPieceFraction`` of Dmax: the opening removed almost everything).

    Parameters
    ----------
    detections : list of xarray.Dataset
        See `insectFeatures`; needs ``length_legfree`` [mm].
    config : addict.Dict
        Settings.

    Returns
    -------
    numpy.ndarray
        Valid values [mm].
    """
    if not all("length_legfree" in d for d in detections):
        return np.array([])
    s = config.insects.level3.legFree
    mmPerPx = 1e-3 / config.calibration.slope
    Dmax = np.concatenate([d["Dmax"].values.astype(float) for d in detections])
    Dmax = Dmax * mmPerPx
    length = np.concatenate(
        [d["length_legfree"].values.astype(float) for d in detections]
    )
    if len(Dmax) == 0:
        return length
    valid = (
        np.isfinite(length)
        & (Dmax >= s.fragmentFraction * np.nanmedian(Dmax))
        & (length >= s.legPieceFraction * Dmax)
    )
    return length[valid]


def trackFill(times, fps):
    """
    Share of the frames spanned by a track in which it has a detection.

    Parameters
    ----------
    times : numpy.ndarray of datetime64
        Capture times of the detections (several detections of one frame count once).
    fps : float
        Frame rate [1/s].

    Returns
    -------
    float
        Frames with a detection / frames from the first to the last detection; NaN
        without detections. An insect is seen in nearly every frame (median 1.0, 10 %
        quantile 0.85 for the analysis sample), a chain of different raindrops linked
        over gaps in a few percent of them.
    """
    if len(times) == 0:
        return np.nan
    frames = _frameNumbers(times, fps)
    return len(frames) / (frames[-1] + 1)


def trackAdjacency(times, fps):
    """
    Share of the frames of a track that have a detection in an adjacent frame.

    A raindrop crosses the image within one frame, so a chain of different drops
    linked over gaps consists of isolated frames, whereas an insect is seen in runs of
    consecutive frames, also when it leaves the image briefly. Unlike `trackFill`, this
    does not depend on the length of the gaps between the runs.

    Parameters
    ----------
    times : numpy.ndarray of datetime64
        Capture times of the detections (several detections of one frame count once).
    fps : float
        Frame rate [1/s].

    Returns
    -------
    float
        Frames with a detection in the previous or next frame / frames with a
        detection; NaN without detections, 0 for a single frame.
    """
    if len(times) == 0:
        return np.nan
    frames = _frameNumbers(times, fps)
    step = np.diff(frames) == 1
    adjacent = np.zeros(len(frames), bool)
    adjacent[1:] |= step
    adjacent[:-1] |= step
    return float(adjacent.mean())


def _frameNumbers(times, fps):
    """Distinct frame numbers (from the first detection) of capture times."""
    seconds = (times - times.min()) / np.timedelta64(1, "ns") * 1e-9
    return np.unique(np.round(seconds * fps))


def _perPart(detections, fps, metric):
    """
    `metric` (`trackFill` or `trackAdjacency`) of every track part (``track_part``:
    one local track of one interval; all detections without it).
    """
    times = detections["capture_time"].values
    if "track_part" not in detections:
        return np.array([metric(times, fps)])
    ids = detections["track_part"].values
    return np.array([metric(times[ids == i], fps) for i in np.unique(ids)])


def insectFeatures(detections, nFrames, config, roles=None):
    """
    Features of one insect from its detections in one or both cameras.

    The size (``Dmax``, area, body length, FWL) of an insect seen by both cameras is
    taken from the sharper camera (larger median blur index). Sizes of the two cameras
    agree about as well when one of them is blurred, but FWL is overestimated on
    strongly blurred images (by about 25 % for a blur index of 40 against 860 in the
    other camera; 2,340 matched insects of 4 days).

    Parameters
    ----------
    detections : list of xarray.Dataset
        Detections (dimension ``pid``) of the insect, one dataset per camera that saw
        it, with ``Dmax`` and ``area`` [px, px²], ``body_length`` and ``FWL`` [mm],
        ``blur`` and ``capture_time``.
    nFrames : list of int
        Number of frames with a detection for each dataset.
    config : addict.Dict
        Settings; ``config.calibration.slope`` is the calibration in pixel per
        micrometre (0.017 px/µm = 58.8 µm/px).
    roles : list of str, optional
        Camera role of each dataset (``leader``, ``follower``); default leader,
        follower in this order.

    Returns
    -------
    dict
        ``start_time``, ``end_time``, ``n_frames`` (maximum over the cameras),
        ``Dmax_max``, ``Dmax_median`` [mm], ``area_median`` [mm²], ``body_length``
        and ``FWL_split`` [mm] (body/wing split: quantile
        ``config.insects.level3.lengthQuantile`` of the valid values of the frames,
        see `validLengths`; 1 = maximum) with ``n_FWL_split`` frames,
        ``length_legfree`` [mm] (median of the valid leg-free lengths, see
        `validLegFreeLengths`) with ``n_legfree`` frames, ``FWL`` [mm] (from
        ``config.insects.level3.fwlSource``: ``legfree`` = ``length_legfree`` /
        ``legFree.toFWL``, ``split`` = ``FWL_split``; default split) with ``n_FWL``
        frames, ``biomass_mg`` (from ``FWL``, NaN without),
        ``blur_median`` (of the sizing camera), ``blur_leader`` and
        ``blur_follower`` (median blur index of each camera, NaN if it did not see
        the insect), ``size_camera`` (role of the sizing camera), ``track_fill`` and
        ``track_adjacency`` (largest `trackFill` and `trackAdjacency` of its tracks
        in both cameras) and the quality flags
        ``enough_frames`` and ``sharp`` (sizing camera).
    """
    settings = config.insects.level3
    # calibration slope in pixel per micrometre (VISSSlib convention)
    mmPerPx = 1e-3 / config.calibration.slope
    if roles is None:
        roles = ["leader", "follower"][: len(detections)]
    blurs = [np.nanmedian(d["blur"].values.astype(float)) for d in detections]
    best = int(np.nanargmax(blurs)) if np.isfinite(blurs).any() else 0
    sizing = detections[best]

    times = np.concatenate([d["capture_time"].values for d in detections])
    Dmax = sizing["Dmax"].values.astype(float) * mmPerPx
    bodyLength, FWLsplit = validLengths([sizing], config)
    quantile = settings.get("lengthQuantile", 1.0)
    FWLsplitInsect = lengthStatistic(FWLsplit, quantile)
    legFree = validLegFreeLengths([sizing], config)
    legFreeInsect = float(np.median(legFree)) if len(legFree) else np.nan
    if settings.get("fwlSource", "split") == "legfree":
        FWLinsect = legFreeInsect / settings.legFree.toFWL
        nFWL = len(legFree)
    else:
        FWLinsect, nFWL = FWLsplitInsect, len(FWLsplit)
    blur = blurs[best]
    nFramesMax = int(max(nFrames))
    perCamera = dict(zip(roles, blurs))
    return {
        "start_time": times.min(),
        "end_time": times.max(),
        "n_frames": nFramesMax,
        "Dmax_max": np.nanmax(Dmax),
        "Dmax_median": np.nanmedian(Dmax),
        "area_median": np.nanmedian(sizing["area"].values.astype(float)) * mmPerPx**2,
        "body_length": lengthStatistic(bodyLength, quantile),
        "FWL": FWLinsect,
        "n_FWL": nFWL,
        "FWL_split": FWLsplitInsect,
        "n_FWL_split": len(FWLsplit),
        "length_legfree": legFreeInsect,
        "n_legfree": len(legFree),
        "biomass_mg": biomass(FWLinsect, config),
        "blur_median": blur,
        "blur_leader": perCamera.get("leader", np.nan),
        "blur_follower": perCamera.get("follower", np.nan),
        "size_camera": roles[best],
        "track_fill": max(_perPart(d, config.fps, trackFill).max() for d in detections),
        "track_adjacency": max(
            _perPart(d, config.fps, trackAdjacency).max() for d in detections
        ),
        "enough_frames": nFramesMax >= settings.minFramesLevel3,
        "sharp": bool(blur >= settings.minBlur),
    }


_DETECTION_VARIABLES = [
    "Dmax",
    "area",
    "blur",
    "FWL",
    "body_length",
    "length_legfree",
    "capture_time",
    "track_id",
]


def _components(keys):
    """
    Connected components of rows that share a key.

    Parameters
    ----------
    keys : list of list of str
        Keys (global track ids) of every row.

    Returns
    -------
    list of list of int
        Row numbers of every component, in the order of their first row.
    """
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for row, rowKeys in enumerate(keys):
        for key in rowKeys:
            if key in owner:
                parent[find(row)] = find(owner[key])
            else:
                owner[key] = row
    groups = {}
    for row in range(len(keys)):
        groups.setdefault(find(row), []).append(row)
    return sorted(groups.values(), key=lambda g: g[0])


def _readInterval(matchFile, leaderFile, followerFile):
    """
    Insects of one interval with the global ids of their tracks, and the detections.

    Returns
    -------
    pandas.DataFrame
        One row per match entry: ``leader_track``, ``follower_track`` (local, -1:
        none), ``n_pairs``, ``leader_global``, ``follower_global`` ("" if none).
    dict
        role -> level2track dataset (or None).
    """
    dats = {}
    for role, fname in (("leader", leaderFile), ("follower", followerFile)):
        dats[role] = None
        if fname is not None:
            with xr.open_dataset(fname) as ds:
                # length_legfree is missing in detections made before it existed
                names = [v for v in _DETECTION_VARIABLES if v in ds]
                dats[role] = ds[names + ["track_n_frames", "track_global"]].load()
    with xr.open_dataset(matchFile) as ds:
        insects = ds[
            ["insect_leader_track", "insect_follower_track", "insect_n_pairs"]
        ].to_pandas()
    insects.columns = ["leader_track", "follower_track", "n_pairs"]
    for role in ("leader", "follower"):
        names = {}
        if dats[role] is not None:
            names = dict(
                zip(
                    dats[role]["track"].values.tolist(),
                    dats[role]["track_global"].values,
                )
            )
        insects[f"{role}_global"] = [
            names[int(t)] if t >= 0 else "" for t in insects[f"{role}_track"]
        ]
    return insects, dats


def _partDetections(parts, dats):
    """
    Detections of the parts (interval, local track) of one track of one camera.

    Returns
    -------
    xarray.Dataset or None
        Concatenated detections, None without parts.
    int
        Number of frames with a detection (sum over the parts).
    """
    if len(parts) == 0:
        return None, 0
    names = [v for v in _DETECTION_VARIABLES if all(v in dats[i] for i, _ in parts)]
    arrays = {name: [] for name in names}
    arrays["track_part"] = []
    nFrames = 0
    for k, (interval, trackId) in enumerate(sorted(parts)):
        dat = dats[interval]
        sel = dat["track_id"].values == trackId
        for name in names:
            arrays[name].append(dat[name].values[sel])
        arrays["track_part"].append(np.full(int(sel.sum()), k))
        nFrames += int(dat["track_n_frames"].sel(track=trackId))
    sub = xr.Dataset(
        {name: (("pid",), np.concatenate(values)) for name, values in arrays.items()}
    )
    return sub, nFrames


def insectTable(intervals, config):
    """
    Insect table from the level 2.5 results of several intervals.

    Matched leader and follower tracks form one insect. Tracks that continue over the
    boundary of two files (same global track id, see `visssinsects.tracking`) belong to
    one insect, so a row of one interval can be joined with rows of the neighbouring
    intervals.

    Parameters
    ----------
    intervals : dict
        ``interval`` -> (matchFile, leaderFile or None, followerFile or None).
    config : addict.Dict
        Settings.

    Returns
    -------
    pandas.DataFrame
        One row per insect, see `processDay`. Chains of raindrops (at least 2 frames,
        ``track_adjacency`` below ``config.insects.level3.minTrackAdjacency``; None
        keeps all) are left out;
        their number per interval is in ``attrs["n_chains"]`` (pandas.Series).
    """
    result = []
    for group in insectGroups(intervals):
        features = insectFeatures(
            group["detections"], group["frames"], config, group["roles"]
        )
        ids, sub, frames = group["ids"], group["rows"], group["frames"]
        camera = "both" if ids["leader"] and ids["follower"] else None
        camera = camera or ("leader" if ids["leader"] else "follower")
        features.update(
            {
                "interval_start": sub["interval"].min(),
                "camera": camera,
                "matched": bool((sub["n_pairs"] > 0).any()),
                "n_matched_pairs": int(sub["n_pairs"].sum()),
                "leader_track": ";".join(ids["leader"]),
                "follower_track": ";".join(ids["follower"]),
                "n_frames_leader": frames[0] if ids["leader"] else 0,
                "n_frames_follower": frames[-1] if ids["follower"] else 0,
            }
        )
        result.append(features)
    if len(result) == 0:
        table = pd.DataFrame()
        table.attrs["n_chains"] = pd.Series(dtype=int)
        return table
    table = pd.DataFrame(result).sort_values(["interval_start", "start_time"])
    # a single detection has no neighbour but is no chain
    minAdjacency = config.insects.level3.get("minTrackAdjacency")
    chain = (
        ((table["track_adjacency"] < minAdjacency) & (table["n_frames"] >= 2)).values
        if minAdjacency
        else np.zeros(len(table), bool)
    )
    nChains = table[chain].groupby("interval_start").size()
    table = table[~chain].copy()
    number = table.groupby("interval_start").cumcount()
    table["insect_id"] = [
        f"{i:%Y%m%d-%H%M%S}-{n:03d}" for i, n in zip(table["interval_start"], number)
    ]
    table = table.reset_index(drop=True)
    table.attrs["n_chains"] = nChains
    return table


def insectGroups(intervals):
    """
    Detections of every insect of several intervals.

    Matched leader and follower tracks, and tracks that continue over a file boundary
    (same global track id), form one insect.

    Parameters
    ----------
    intervals : dict
        ``interval`` -> (matchFile, leaderFile or None, followerFile or None), see
        `dayFiles`.

    Yields
    ------
    dict
        ``rows`` (match entries of the insect), ``detections`` (list of datasets, one
        per camera that saw it, leader first), ``frames`` (number of frames per
        dataset), ``roles`` (camera role per dataset) and ``ids`` (role -> global
        track ids).
    """
    rows, dats = [], {"leader": {}, "follower": {}}
    for interval, (matchFile, leaderFile, followerFile) in sorted(intervals.items()):
        insects, data = _readInterval(matchFile, leaderFile, followerFile)
        insects["interval"] = interval
        rows.append(insects)
        for role in dats:
            dats[role][interval] = data[role]
    if len(rows) == 0:
        return
    rows = pd.concat(rows, ignore_index=True)
    keys = [
        [f"{role}:{g}" for role in ("leader", "follower") if (g := r[f"{role}_global"])]
        for r in rows.to_dict("records")
    ]
    for comp in _components(keys):
        sub = rows.iloc[comp]
        dets, frames, roles, ids = [], [], [], {}
        for role in ("leader", "follower"):
            parts = {
                (r.interval, int(r[f"{role}_track"]))
                for _, r in sub.iterrows()
                if r[f"{role}_track"] >= 0
            }
            det, n = _partDetections(parts, dats[role])
            if det is not None:
                dets.append(det)
                frames.append(n)
                roles.append(role)
            ids[role] = sorted({g for g in sub[f"{role}_global"] if g})
        yield {
            "rows": sub,
            "detections": dets,
            "frames": frames,
            "roles": roles,
            "ids": ids,
        }


def intervalTable(config, day):
    """
    Status, rain and counts of every 10-min interval of a day and camera.

    An interval is observed by a camera if its level1detect file (or the VISSSlib
    placeholder for "no particles") exists. Intervals skipped because of heavy rain
    are observed rain, intervals without video are a data gap. See
    `visssinsects.rain.intervalRain`.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.

    Returns
    -------
    pandas.DataFrame
        Index ``interval`` (all 144 of the day); the columns of
        `visssinsects.rain.intervalRain` plus ``leader_observed`` and
        ``follower_observed``.
    """
    out = rain.intervalRain(config, day)
    for role in rain.ROLES:
        out[f"{role}_observed"] = out[f"{role}_status"] == "observed"
    return out


def processDay(config, day, skipExisting=False):
    """
    Level 3 for one day: write ``level3insects`` as netCDF.

    The columns of the insect table are

    ``insect_id``, ``interval_start`` (10-min interval, the observing interval),
    ``camera`` ("both", "leader", "follower"), ``matched``, ``n_matched_pairs``,
    ``leader_track``, ``follower_track`` (global track ids, several separated by ";"), ``start_time``, ``end_time``,
    ``n_frames`` (maximum over the cameras), ``n_frames_leader``,
    ``n_frames_follower``, ``Dmax_max``, ``Dmax_median`` [mm], ``area_median`` [mm²],
    ``body_length`` [mm], ``FWL`` [mm], ``biomass_mg``, ``blur_median``,
    ``blur_leader``, ``blur_follower``, ``size_camera``, ``track_fill``,
    ``track_adjacency``, ``enough_frames``, ``sharp``. See `insectFeatures`. Chains of raindrops are left
    out (`insectTable`).

    The interval table (dimension ``interval``, all 144 of the day) holds per camera
    role the status (observed, no_video, failed, missing), the number of
    detections, of round ones and of raindrops, the rain flag, the
    ``{role}_observed`` flags, ``n_insects`` and ``n_chains`` (left-out chains of
    raindrops). See `intervalTable`.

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
    observed = intervalTable(config, day)
    statuses = observed[[f"{role}_status" for role in rain.ROLES]]
    if (statuses == "missing").all().all():
        return None
    insects = insectTable(dayFiles(config, day), config)
    observed["n_insects"] = (
        insects.groupby("interval_start").size().reindex(observed.index).fillna(0)
        if len(insects)
        else 0
    ).astype(int)
    observed["n_chains"] = (
        insects.attrs["n_chains"].reindex(observed.index).fillna(0).astype(int)
    )
    ds = _toDataset(insects, observed)
    os.makedirs(os.path.dirname(outName), exist_ok=True)
    ds.to_netcdf(outName + ".tmp")
    os.replace(outName + ".tmp", outName)
    return outName


def dayFiles(config, day):
    """
    Level 2.5 and level 2 files of the intervals of a day.

    Returns
    -------
    dict
        ``interval`` -> (matchFile, leaderFile or None, followerFile or None).
    """
    tracks = {
        role: paths.listIntervalFiles(
            config, "level2track", config[role], day, byInterval=True
        )
        .drop_duplicates("interval", keep="last")
        .set_index("interval")["fname"]
        for role in ("leader", "follower")
    }
    matches = (
        paths.listIntervalFiles(config, "level2match", "both", day, byInterval=True)
        .drop_duplicates("interval", keep="last")
        .set_index("interval")["fname"]
    )
    return {
        interval: (
            fname,
            tracks["leader"].get(interval),
            tracks["follower"].get(interval),
        )
        for interval, fname in matches.items()
    }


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
        One row per 10-min interval with ``leader_observed``, ``follower_observed``,
        ``n_insects`` and the rain and status columns of `intervalTable`; use it to
        normalise counts by the observed time.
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
            ds[[v for v in ds.data_vars if ds[v].dims == ("interval",)]].to_dataframe()
        )
        if "insect_id" in ds.dims and ds.sizes["insect_id"] > 0:
            insects.append(ds.drop_dims("interval").to_dataframe().reset_index())
    insectTable = pd.concat(insects, ignore_index=True) if insects else pd.DataFrame()
    intervalTable = pd.concat(intervals) if intervals else pd.DataFrame()
    return insectTable, intervalTable
