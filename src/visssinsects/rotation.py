"""
Camera alignment estimated from the insects themselves, one estimate per day.

The matching compares the vertical position of a leader detection with the one
predicted from the follower detection (``VISSSlib.matching.calc_L_z_withOffsets``),
which needs the relative alignment of the two cameras (``config.rotate``: angles
``camera_phi``, ``camera_theta`` and vertical offset ``camera_Ofz``). The VISSS site
file holds two estimates from June 2024 only; the cameras were moved during the
data gap of 7-9 July and drift slowly afterwards, so with the matching width of a
few pixels most insects seen by both cameras were not matched.

For every day the alignment is fitted with ``VISSSlib.matching.retrieveRotation``
(optimal estimation) to detection pairs matched with the current estimate. The fit
starts with a wide matching width and narrows it (``sigmaZSchedule``) so that the
estimate can move far from the prior. In every step pairs further than three robust
standard deviations from the fit are dropped and the fit is repeated once.

The estimates are written to ``{pathOut}/rotation/rotation_<site>_<day>.yaml`` in the
format of ``config.rotate`` and added to ``config.rotate`` by
`visssinsects.config.readSettings` (``insects.rotation.use``). A day without an
estimate (too few pairs) uses the previous one (``VISSSlib.tools.getPrevRotationEstimates``).

The parameters are in ``config.insects.rotation``.
"""

import copy
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from VISSSlib import matching as vmatching
from VISSSlib import tools

from . import matching, paths

STATE = ["camera_phi", "camera_theta", "camera_Ofz"]
_GEOMETRY = ["position_upperLeft", "Droi"]


def rotationDir(config):
    """Directory of the daily rotation estimates."""
    return config["pathOut"].format(
        level="rotation", site=config.site, version=config.get("version", "")
    )


def rotationFile(config, day):
    """File of the rotation estimate of a day."""
    return os.path.join(rotationDir(config), f"rotation_{config.site}_{day}.yaml")


def readEstimates(config):
    """
    All daily estimates in the format of ``config.rotate``.

    Returns
    -------
    dict
        ``YYYYMMDD-000000`` -> {"transformation": ..., "transformation_err": ...}
    """
    out = {}
    for fname in sorted(
        glob.glob(os.path.join(rotationDir(config), "rotation_*.yaml"))
    ):
        with open(fname) as f:
            est = yaml.safe_load(f)
        if est and est.get("accepted"):
            out[est["time"]] = {
                "transformation": est["transformation"],
                "transformation_err": est["transformation_err"],
            }
    return out


def _withRotation(config, rotate, rotateErr, sigmaZ):
    """Copy of the settings with one rotation and another matching width in Z."""
    cfg = copy.deepcopy(config)
    cfg["rotate"] = type(config)(
        {
            "19700101-000000": {
                "transformation": dict(rotate),
                "transformation_err": dict(rotateErr),
            }
        }
    )
    cfg.insects.matching.sigma.Z = float(sigmaZ)
    return cfg


def intervalPairs(leader, follower, interval, config):
    """
    Matched detection pairs of one interval with their image geometry.

    Parameters
    ----------
    leader, follower : xarray.Dataset
        level2track data of the interval.
    interval : pandas.Timestamp
        Start of the interval.
    config : addict.Dict
        Settings (rotation and matching width already set).

    Returns
    -------
    pandas.DataFrame
        One row per pair: ``score``, the tracks, and for both cameras (prefix ``L_``
        and ``F_``) the upper left corner ``x0``, ``y0`` and the box size ``w``,
        ``h`` [px]. Empty if the capture id offset could not be estimated for this
        interval (no fallback).
    """
    pairs, offset, estimated = matching.matchDetections(
        leader, follower, config, interval
    )
    if len(pairs) == 0 or not estimated:
        return pd.DataFrame()
    out = pairs[["score", "leader_track", "follower_track"]].copy()
    for prefix, dat, pid in (
        ("L_", leader, pairs["leader_pid"]),
        ("F_", follower, pairs["follower_pid"]),
    ):
        sel = dat[_GEOMETRY].sel(pid=pid.values.astype(int))
        out[prefix + "x0"] = sel["position_upperLeft"].sel(dim2D="x").values
        out[prefix + "y0"] = sel["position_upperLeft"].sel(dim2D="y").values
        out[prefix + "w"] = sel["Droi"].sel(dim2D="x").values
        out[prefix + "h"] = sel["Droi"].sel(dim2D="y").values
    out["interval"] = interval
    return out


def pairDataset(pairs, config):
    """Pairs as the leader/follower dataset expected by ``retrieveRotation``."""
    cams = []
    for prefix in ("L_", "F_"):
        upper = np.stack([pairs[prefix + "x0"], pairs[prefix + "y0"]], axis=1)
        droi = np.stack([pairs[prefix + "w"], pairs[prefix + "h"]], axis=1)
        cams.append(
            xr.Dataset(
                {
                    "position_upperLeft": (("pair_id", "dim2D"), upper),
                    "Droi": (("pair_id", "dim2D"), droi),
                },
                coords={"pair_id": np.arange(len(pairs)), "dim2D": ["x", "y"]},
            )
        )
    return xr.concat(cams, dim="camera").assign_coords(
        camera=[config.leader, config.follower]
    )


def zResidual(pairs, rotate, config):
    """Leader z minus the one predicted from the follower [px]."""
    dat3 = pairDataset(pairs, config)
    L_x, L_z, F_y, F_z = vmatching.get3DPosition(
        dat3.sel(camera=config.leader), dat3.sel(camera=config.follower), config
    )
    return L_z - vmatching.calc_L_z_withOffsets(L_x, F_y, F_z, **dict(rotate))


def selectPairs(pairs, settings, seed=0):
    """At most ``maxPairsPerTrack`` per track pair, at most ``nSamples`` in total."""
    key = ["interval", "leader_track", "follower_track"]
    pairs = pairs.sample(frac=1, random_state=seed)
    pairs = pairs.groupby(key, sort=False).head(settings.maxPairsPerTrack)
    return pairs.head(settings.nSamples).reset_index(drop=True)


def fitRotation(pairs, prior, config):
    """
    Optimal estimation of the alignment from matched pairs, with one outlier pass.

    Parameters
    ----------
    pairs : pandas.DataFrame
        Output of `intervalPairs` (concatenated).
    prior : dict
        A priori values of `STATE`.
    config : addict.Dict
        Settings.

    Returns
    -------
    rotate, rotateErr : pandas.Series
        Estimate and its uncertainty.
    used : pandas.DataFrame
        Pairs used in the final fit.
    """
    settings = config.insects.rotation
    priorErr = np.array([settings.priorErr[k] for k in STATE], dtype=float)
    x_ap = pd.Series({k: float(prior[k]) for k in STATE})
    used = pairs
    for _ in range(2):
        rotate, rotateErr, _ = vmatching.retrieveRotation(
            pairDataset(used, config),
            x_ap,
            priorErr**2,
            settings.obsSigmaPx**2,
            config,
        )
        res = zResidual(used, rotate, config)
        spread = 1.4826 * np.median(np.abs(res - np.median(res)))
        keep = np.abs(res - np.median(res)) <= max(3 * spread, settings.obsSigmaPx)
        if keep.all():
            break
        used = used[keep].reset_index(drop=True)
    return rotate[STATE], rotateErr[STATE], used


def estimateDay(config, day):
    """
    Alignment of the cameras for one day (see module docstring).

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.

    Returns
    -------
    dict
        ``time``, ``transformation``, ``transformation_err``, ``accepted`` and
        diagnostics per step (``steps``).
    """
    settings = config.insects.rotation
    tabs = {
        role: paths.listIntervalFiles(
            config, "level2track", config[role], day, byInterval=True
        )
        .drop_duplicates("interval", keep="last")
        .set_index("interval")
        for role in ("leader", "follower")
    }
    both = tabs["leader"].index.intersection(tabs["follower"].index)
    data = {}
    for interval in both:
        with xr.open_dataset(tabs["leader"].loc[interval, "fname"]) as ds:
            leader = ds.load()
        with xr.open_dataset(tabs["follower"].loc[interval, "fname"]) as ds:
            follower = ds.load()
        if leader.sizes["pid"] and follower.sizes["pid"]:
            data[interval] = (leader, follower)

    prior, priorErr, priorTime = tools.getPrevRotationEstimates(
        np.datetime64(pd.Timestamp(day)), config
    )
    rotate = {k: float(prior[k]) for k in STATE}
    rotateErr = {k: float(priorErr[k]) for k in STATE}
    result = {
        "time": f"{day}-000000",
        "prior_time": str(priorTime),
        "prior": dict(rotate),
        "steps": [],
        "accepted": False,
    }
    for sigmaZ in settings.sigmaZSchedule:
        cfg = _withRotation(config, rotate, rotateErr, sigmaZ)
        parts = [intervalPairs(l, f, i, cfg) for i, (l, f) in data.items()]
        parts = [p for p in parts if len(p)]
        pairs = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        step = {"sigmaZ": float(sigmaZ), "n_pairs": len(pairs)}
        if len(pairs) < settings.minPairs:
            result["steps"].append(step)
            break
        sample = selectPairs(pairs, settings)
        try:
            newRotate, newErr, used = fitRotation(sample, rotate, cfg)
        except Exception as err:  # OE did not converge
            step["error"] = str(err)
            result["steps"].append(step)
            break
        res = zResidual(used, newRotate, cfg)
        step.update(
            n_track_pairs=int(
                pairs.groupby(["interval", "leader_track", "follower_track"]).ngroups
            ),
            n_fit=len(used),
            residual_median=float(np.median(res)),
            residual_spread=float(1.4826 * np.median(np.abs(res - np.median(res)))),
            **{k: float(newRotate[k]) for k in STATE},
        )
        result["steps"].append(step)
        rotate = {k: float(newRotate[k]) for k in STATE}
        rotateErr = {k: float(newErr[k]) for k in STATE}
    else:
        last = result["steps"][-1]
        result["accepted"] = bool(
            last.get("n_fit", 0) >= settings.minPairs
            and last["residual_spread"] <= settings.maxResidualSpreadPx
        )
    result["transformation"] = rotate
    result["transformation_err"] = rotateErr
    return result


def writeEstimate(config, day, skipExisting=True):
    """Estimate the alignment of a day and write it (see `rotationFile`)."""
    fname = rotationFile(config, day)
    if skipExisting and os.path.isfile(fname):
        return fname
    result = estimateDay(config, day)
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    with open(fname + ".tmp", "w") as f:
        yaml.safe_dump(result, f, sort_keys=False)
    os.replace(fname + ".tmp", fname)
    return fname
