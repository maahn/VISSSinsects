"""Level 2.5: match insect tracks of the leader and the follower camera.

The camera geometry is taken from ``VISSSlib.matching``. Detections of the two cameras
are matched frame by frame with ``VISSSlib.matching.doMatch``: the frame must be the
same (``capture_id`` plus the offset between the cameras, estimated with
``VISSSlib.tools.estimateCaptureIdDiffCore`` from the detections themselves), the
vertical position must agree after the camera rotation (``calc_L_z_withOffsets``,
rotation from ``config.rotate``) and the heights of the bounding boxes must be similar.

A leader and a follower track are then the same insect if they share at least
``minMatchedFrames`` matched detection pairs. Conflicts are resolved one to one, the
pair of tracks with most shared detections first. Every insect is counted once:
a matched pair of tracks is one insect, a leader or follower track without partner is
one insect as well (insects outside the common volume are seen by one camera only).

The parameters are in ``config.insects.matching``.
"""

import contextlib
import io
import os

import numpy as np
import pandas as pd
import xarray as xr
from VISSSlib import matching as vmatching
from VISSSlib import tools

from . import paths

# variables needed for the matching of detections
_MATCH_VARIABLES = [
    "capture_time",
    "capture_id",
    "position_upperLeft",
    "Droi",
    "track_id",
]


def trackSpans(dat):
    """First and last capture time of every track of a level2track dataset."""
    times = pd.Series(dat["capture_time"].values).groupby(dat["track_id"].values)
    return {
        int(t): (s, e) for t, s, e in zip(times.min().index, times.min(), times.max())
    }


def _overlaps(span, tracks, track):
    """True if ``track`` overlaps in time with any of ``tracks`` (spans: start, end)."""
    s, e = span[track]
    return any(span[t][0] <= e and s <= span[t][1] for t in tracks)


def resolveTrackPairs(
    leaderTrack,
    followerTrack,
    score,
    minMatchedFrames,
    spans=None,
    minMatchedFramesJoin=None,
):
    """
    Decide which leader and follower tracks are the same insect.

    First every track gets at most one partner, the pairs of tracks with the most
    shared detection pairs first. Then, if ``spans`` is given, a remaining pair of
    tracks with at least ``minMatchedFramesJoin`` shared pairs whose one track already
    belongs to an insect joins the other track to that insect, if it does not overlap
    in time with the tracks of the insect in its camera: an insect that leaves the
    image of one camera and comes back is one track in the other camera but several
    in this one.

    Parameters
    ----------
    leaderTrack, followerTrack : array-like of int
        Track numbers of the leader and the follower detection of every matched
        detection pair.
    score : array-like of float
        Match score of every detection pair (used to break ties).
    minMatchedFrames : int
        Minimum number of shared detection pairs of two tracks.
    spans : dict, optional
        ``{"leader": {track: (start, end)}, "follower": {...}}``; without it no
        tracks are joined.
    minMatchedFramesJoin : int, optional
        Minimum number of shared pairs to join a track to an insect (default:
        ``minMatchedFrames``).

    Returns
    -------
    pandas.DataFrame
        One row per link of a leader and a follower track, with ``leader_track``,
        ``follower_track`` and ``n_pairs``. Links that share a track are one insect.
    """
    pairs = pd.DataFrame(
        {
            "leader_track": np.asarray(leaderTrack),
            "follower_track": np.asarray(followerTrack),
            "score": np.asarray(score, dtype=float),
        }
    )
    columns = ["leader_track", "follower_track", "n_pairs"]
    if len(pairs) == 0:
        return pd.DataFrame(columns=columns, dtype=int)
    counts = (
        pairs.groupby(["leader_track", "follower_track"])
        .agg(n_pairs=("score", "size"), score=("score", "sum"))
        .reset_index()
    )
    counts = counts[counts["n_pairs"] >= minMatchedFrames]
    counts = counts.sort_values(
        ["n_pairs", "score", "leader_track", "follower_track"],
        ascending=[False, False, True, True],
    )
    usedLeader, usedFollower, keep = set(), set(), []
    for row in counts.itertuples():
        if row.leader_track in usedLeader or row.follower_track in usedFollower:
            continue
        usedLeader.add(row.leader_track)
        usedFollower.add(row.follower_track)
        keep.append(row)
    if spans is not None:
        if minMatchedFramesJoin is None:
            minMatchedFramesJoin = minMatchedFrames
        # insect of every assigned track and the tracks of every insect
        owner = {}
        members = {}
        for k, r in enumerate(keep):
            owner[("leader", r.leader_track)] = k
            owner[("follower", r.follower_track)] = k
            members[k] = {"leader": {r.leader_track}, "follower": {r.follower_track}}
        for row in counts[counts["n_pairs"] >= minMatchedFramesJoin].itertuples():
            l, f = ("leader", row.leader_track), ("follower", row.follower_track)
            if (l in owner) == (f in owner):
                continue  # both new (not linked above) or both taken
            new, old = (l, f) if f in owner else (f, l)
            k = owner[old]
            role, track = new
            if _overlaps(spans[role], members[k][role], track):
                continue
            owner[new] = k
            members[k][role].add(track)
            keep.append(row)
    result = pd.DataFrame(
        [(r.leader_track, r.follower_track, r.n_pairs) for r in keep], columns=columns
    )
    return result.astype(int).sort_values("leader_track").reset_index(drop=True)


def _prepare(dat, fileStart):
    """Slim, time-sorted dataset with the dimension ``fpid`` as used by VISSSlib."""
    dat = dat[_MATCH_VARIABLES].isel(pid=np.argsort(dat["capture_time"].values))
    # pid is a coordinate in VISSSlib's output and identical values are not repeated per
    # camera, so the detection number is carried as a data variable
    dat["det_id"] = (("pid",), dat["pid"].values)
    dat["file_starttime"] = xr.DataArray(
        [np.datetime64(fileStart, "ns")] * dat.sizes["pid"], coords=[dat.pid]
    )
    return dat.swap_dims({"pid": "fpid"})


def estimateCaptureIdOffset(leader, follower, config, rotate):
    """
    Offset of ``capture_id`` between the cameras of one file.

    The capture times of the two cameras agree only to about a frame, so
    ``VISSSlib.tools.estimateCaptureIdDiffCore`` (the most frequent id difference of
    detections that are closer than half a frame) is biased by one or two frames and
    often fails for sparse insect data. Here every pair of detections that is less than
    ``searchSeconds`` apart is a candidate. The id difference of a pair is counted if
    the pair is geometrically consistent: the vertical position after the camera
    rotation (``VISSSlib.matching.calc_L_z_withOffsets``) and the box height agree
    within three standard deviations of ``config.insects.matching.sigma``. The id
    difference with the most consistent pairs is the offset, if it has at least
    ``minSamplesOffset`` pairs and ``minRatioOffset`` times as many as the runner-up.

    Parameters
    ----------
    leader, follower : xarray.Dataset
        Data prepared with dimension ``fpid``, sorted by ``capture_time``.
    config : addict.Dict
        Settings.
    rotate : dict
        Camera rotation for ``calc_L_z_withOffsets``.

    Returns
    -------
    int or None
        follower minus leader capture id, None if there is no clear value (too few
        simultaneous detections).
    """
    settings = config.insects.matching
    lt = leader["capture_time"].values.astype("datetime64[ns]").astype("int64")
    ft = follower["capture_time"].values.astype("datetime64[ns]").astype("int64")
    window = int(settings.searchSeconds * 1e9)
    lo = np.searchsorted(ft, lt - window, side="left")
    hi = np.searchsorted(ft, lt + window, side="right")
    count = hi - lo
    if count.sum() == 0:
        return None
    iLeader = np.repeat(np.arange(len(lt)), count)
    iFollower = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])

    L_x, L_z, F_y, F_z = vmatching.get3DPosition(leader, follower, config)
    L_zEst = vmatching.calc_L_z_withOffsets(
        L_x[iLeader], F_y[iFollower], F_z[iFollower], **rotate
    )
    diffZ = L_z[iLeader] - L_zEst
    height = "y"
    diffH = (
        follower["Droi"].sel(dim2D=height).values[iFollower]
        - leader["Droi"].sel(dim2D=height).values[iLeader]
    )
    consistent = (np.abs(diffZ) < 3 * settings.sigma.Z) & (
        np.abs(diffH) < 3 * settings.sigma.H
    )
    diffI = (
        follower["capture_id"].values[iFollower] - leader["capture_id"].values[iLeader]
    )[consistent]
    if len(diffI) < settings.minSamplesOffset:
        return None
    values, counts = np.unique(diffI, return_counts=True)
    order = np.argsort(counts)[::-1]
    best = counts[order[0]]
    second = counts[order[1]] if len(order) > 1 else 0
    if best < settings.minSamplesOffset or best < settings.minRatioOffset * second:
        return None
    return int(values[order[0]])


def matchDetections(leader, follower, config, interval, fallbackOffset=None):
    """
    Match detections of the leader and the follower camera frame by frame.

    Parameters
    ----------
    leader, follower : xarray.Dataset
        Level 2 track data of both cameras (dimension ``pid``) with ``track_id``.
    config : addict.Dict
        Settings.
    interval : pandas.Timestamp
        Start of the 10-min interval, selects the camera rotation from
        ``config.rotate``.
    fallbackOffset : int, optional
        Capture id offset to use if it cannot be estimated from this file (the offset
        is constant for hours, see `estimateCaptureIdOffset`).

    Returns
    -------
    pandas.DataFrame
        One row per matched detection pair: ``leader_pid``, ``follower_pid``,
        ``score``, ``leader_track``, ``follower_track``. Pairs in which the best
        partners of the two cameras disagree (disputed by ``doMatch``) are dropped.
    int or None
        Capture id offset used (None if it could not be determined).
    bool
        True if the offset was estimated from this file, False if it is the fallback.
    """
    columns = ["leader_pid", "follower_pid", "score", "leader_track", "follower_track"]
    empty = pd.DataFrame(columns=columns)
    fileStart = interval.to_datetime64()
    lDat = _prepare(leader, fileStart)
    fDat = _prepare(follower, fileStart)

    settings = config.insects.matching
    rotate, _, _ = tools.getPrevRotationEstimates(interval.to_datetime64(), config)
    offset = estimateCaptureIdOffset(lDat, fDat, config, rotate)
    estimated = offset is not None
    if offset is None:
        offset = fallbackOffset
    if offset is None:
        return empty, None, False
    sigma = dict(settings.sigma)
    mu = {"Z": 0, "H": 0, "I": offset}
    delta = dict(settings.delta)
    blocks = []
    for lBlock, fBlock in _frameBlocks(lDat, fDat, offset, settings.blockDetections):
        with contextlib.redirect_stdout(io.StringIO()):
            matched, disputed, _, _ = vmatching.doMatch(
                lBlock,
                fBlock,
                sigma,
                mu,
                delta,
                config,
                rotate,
                False,
                minProp=settings.minProbability,
            )
        if matched is None:
            continue
        lPid = matched["det_id"].sel(camera=config.leader).values
        fPid = matched["det_id"].sel(camera=config.follower).values
        block = pd.DataFrame(
            {
                "leader_pid": lPid,
                "follower_pid": fPid,
                "score": matched["matchScore"].values,
                "leader_track": matched["track_id"].sel(camera=config.leader).values,
                "follower_track": matched["track_id"]
                .sel(camera=config.follower)
                .values,
            }
        )
        # doMatch returns positions in the (sorted) input, translate to pids
        disputedPairs = {
            (int(lBlock.pid.values[i]), int(fBlock.pid.values[j])) for i, j in disputed
        }
        isDisputed = [(int(a), int(b)) in disputedPairs for a, b in zip(lPid, fPid)]
        blocks.append(block[~np.array(isDisputed, dtype=bool)])
    if len(blocks) == 0:
        return empty, offset, estimated
    pairs = pd.concat(blocks).reset_index(drop=True)
    return pairs, offset, estimated


def _frameBlocks(leader, follower, offset, maxDetections):
    """
    Split both cameras into blocks of consecutive frames for `doMatch`.

    ``VISSSlib.matching.doMatch`` holds several dense leader x follower matrices, which
    needs hundreds of GB for busy intervals (> 100 000 detections). Detections can only
    match if their capture ids differ by ``offset`` (``sigma.I`` is much smaller than one
    frame), so the leader is cut into blocks of whole frames and every block gets the
    follower frames shifted by ``offset``. No possible pair is split and every detection
    is in exactly one block, so the result is the same as without blocks.

    Parameters
    ----------
    leader, follower : xarray.Dataset
        Data prepared by `_prepare` (dimension ``fpid``).
    offset : int
        Follower minus leader capture id.
    maxDetections : int
        Approximate number of leader detections per block (whole frames are kept).

    Yields
    ------
    tuple of xarray.Dataset
        Leader and follower data of one block; blocks without follower data are
        skipped.
    """
    lId = leader["capture_id"].values.astype(np.int64)
    fId = follower["capture_id"].values.astype(np.int64) - offset
    frames, counts = np.unique(lId, return_counts=True)
    blockOfFrame = np.cumsum(counts) // maxDetections
    starts = frames[np.r_[0, np.flatnonzero(np.diff(blockOfFrame)) + 1]]
    # every capture id belongs to the block of the last start at or before it, ids
    # before the first leader frame to the first block
    lBlock = np.maximum(np.searchsorted(starts, lId, side="right") - 1, 0)
    fBlock = np.maximum(np.searchsorted(starts, fId, side="right") - 1, 0)
    for k in range(len(starts)):
        fSel = np.flatnonzero(fBlock == k)
        if len(fSel) == 0:
            continue
        yield leader.isel(fpid=np.flatnonzero(lBlock == k)), follower.isel(fpid=fSel)


def buildInsects(leaderTracks, followerTracks, matchedTracks):
    """
    One row per insect from the tracks of both cameras and the matched track pairs.

    Parameters
    ----------
    leaderTracks, followerTracks : array-like of int
        All track numbers of the leader and the follower in this interval.
    matchedTracks : pandas.DataFrame
        Output of `resolveTrackPairs`.

    Returns
    -------
    pandas.DataFrame
        Columns ``leader_track``, ``follower_track`` (-1 if the camera did not see
        the insect) and ``n_pairs`` (0 for unmatched insects). Matched insects come
        first, then unmatched leader tracks, then unmatched follower tracks.
    """
    matchedL = set(matchedTracks["leader_track"])
    matchedF = set(matchedTracks["follower_track"])
    rows = [
        tuple(r)
        for r in matchedTracks[
            ["leader_track", "follower_track", "n_pairs"]
        ].itertuples(index=False)
    ]
    rows += [(int(t), -1, 0) for t in sorted(set(leaderTracks) - matchedL)]
    rows += [(-1, int(t), 0) for t in sorted(set(followerTracks) - matchedF)]
    return pd.DataFrame(rows, columns=["leader_track", "follower_track", "n_pairs"])


def matchFile(
    leaderFile, followerFile, interval, config, skipExisting=True, fallbackOffset=None
):
    """
    Level 2.5 for one 10-min interval.

    Parameters
    ----------
    leaderFile, followerFile : str or None
        level2track files of the interval; None (or a missing file) if the camera has
        no tracks. Tracks of one camera only are insects seen by one camera.
    interval : pandas.Timestamp
        Start of the 10-min interval.
    config : addict.Dict
        Settings.
    skipExisting : bool, optional
        Do nothing if the output exists.
    fallbackOffset : int, optional
        Capture id offset if it cannot be estimated for this interval, see
        `fileOffset`.

    Returns
    -------
    str or None
        Name of the level2match file, None if there are no tracks at all (an
        existing file of an earlier run is then deleted).
    """
    outName = paths.levelFile(config, "level2match", "both", interval)
    if skipExisting and os.path.isfile(outName):
        return outName

    data = {}
    for role, fname in (("leader", leaderFile), ("follower", followerFile)):
        if fname is None:
            data[role] = None
            continue
        with xr.open_dataset(fname) as ds:
            data[role] = ds.load()
    tracks = {
        role: (
            np.array([], dtype=int) if dat is None else dat["track"].values.astype(int)
        )
        for role, dat in data.items()
    }
    if len(tracks["leader"]) + len(tracks["follower"]) == 0:
        paths.removeStale([outName])
        return None

    pairs = pd.DataFrame(
        columns=[
            "leader_pid",
            "follower_pid",
            "score",
            "leader_track",
            "follower_track",
        ]
    )
    offset, estimated = None, False
    if len(tracks["leader"]) > 0 and len(tracks["follower"]) > 0:
        pairs, offset, estimated = matchDetections(
            data["leader"], data["follower"], config, interval, fallbackOffset
        )
    settings = config.insects.matching
    spans = None
    if settings.get("joinTrackPieces", False) and len(pairs):
        spans = {role: trackSpans(dat) for role, dat in data.items()}
    matchedTracks = resolveTrackPairs(
        pairs["leader_track"],
        pairs["follower_track"],
        pairs["score"],
        settings.minMatchedFrames,
        spans=spans,
        minMatchedFramesJoin=settings.get("minMatchedFramesJoin"),
    )
    insects = buildInsects(tracks["leader"], tracks["follower"], matchedTracks)

    out = xr.Dataset(
        {
            "pair_leader_pid": (("pair",), pairs["leader_pid"].values.astype(np.int64)),
            "pair_follower_pid": (
                ("pair",),
                pairs["follower_pid"].values.astype(np.int64),
            ),
            "pair_score": (("pair",), pairs["score"].values.astype(np.float32)),
            "pair_leader_track": (
                ("pair",),
                pairs["leader_track"].values.astype(np.int32),
            ),
            "pair_follower_track": (
                ("pair",),
                pairs["follower_track"].values.astype(np.int32),
            ),
            "insect_leader_track": (
                ("insect",),
                insects["leader_track"].values.astype(np.int32),
            ),
            "insect_follower_track": (
                ("insect",),
                insects["follower_track"].values.astype(np.int32),
            ),
            "insect_n_pairs": (("insect",), insects["n_pairs"].values.astype(np.int32)),
        }
    )
    out["insect_leader_track"].attrs["comment"] = "-1: not seen by the leader"
    out["insect_follower_track"].attrs["comment"] = "-1: not seen by the follower"
    out.attrs["interval"] = str(interval)
    out.attrs["capture_id_offset"] = -999 if offset is None else offset
    out.attrs["capture_id_offset_estimated"] = int(estimated)
    out.attrs["leader_file"] = (
        "" if leaderFile is None else os.path.basename(leaderFile)
    )
    out.attrs["follower_file"] = (
        "" if followerFile is None else os.path.basename(followerFile)
    )
    os.makedirs(os.path.dirname(outName), exist_ok=True)
    out.to_netcdf(outName + ".tmp")
    os.replace(outName + ".tmp", outName)
    return outName


def fileOffset(leaderFile, followerFile, interval, config):
    """
    Capture id offset between the cameras estimated from one interval.

    Parameters
    ----------
    leaderFile, followerFile : str
        level2track files of the interval.
    interval : pandas.Timestamp
        Start of the interval.
    config : addict.Dict
        Settings.

    Returns
    -------
    int or None
        See `estimateCaptureIdOffset`.
    """
    with xr.open_dataset(leaderFile) as ds:
        leader = ds.load()
    with xr.open_dataset(followerFile) as ds:
        follower = ds.load()
    rotate, _, _ = tools.getPrevRotationEstimates(interval.to_datetime64(), config)
    fileStart = interval.to_datetime64()
    return estimateCaptureIdOffset(
        _prepare(leader, fileStart), _prepare(follower, fileStart), config, rotate
    )


def fallbackOffsets(offsets, config):
    """
    Offset for intervals without own estimate: the closest estimate in time.

    Parameters
    ----------
    offsets : pandas.Series
        Estimated offsets (NaN or None where it failed), indexed by interval start.
    config : addict.Dict
        Settings; ``insects.matching.maxOffsetGapHours`` limits the distance.

    Returns
    -------
    pandas.Series
        Offset of the closest interval with an estimate within the limit, NaN if
        there is none.
    """
    known = offsets.dropna()
    limit = pd.Timedelta(hours=config.insects.matching.maxOffsetGapHours)
    out = {}
    for interval in offsets.index:
        if len(known) == 0:
            out[interval] = np.nan
            continue
        distance = np.abs(known.index - interval)
        nearest = np.argmin(distance)
        out[interval] = known.iloc[nearest] if distance[nearest] <= limit else np.nan
    return pd.Series(out, dtype=float)
