"""
Calibration of the forewing length (FWL) with manual measurements.

For each of the insects measured by hand (``insects.ancillary.fwlManual``: the largest
forewing over the frames of the track, see data/manual/README.md), the valid
leg-free lengths of its frames are read from the Level 2 track files of the camera that
Level 3 sizes it with, exactly as in Level 3 (`level3.validLegFreeLengths`).

(a) FWL estimated from the median leg-free length against the manual FWL. (b) Leg-free
length of every frame divided by the manual FWL of its insect; the median over the
insects of their median ratio is the factor ``insects.level3.legFree.toFWL``.

    python figures/calibration.py config/auwald_insects.yaml
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr

import common
from visssinsects import config as cfgModule
from visssinsects import level3, paths

WITHIN = 0.2  # agreement band: estimated FWL within this fraction of the manual one


def trackFile(config, role, stamp):
    """Level 2 track file of one camera with the given file time stamp."""
    pattern = os.path.join(
        paths.levelDir(config, "level2track", stamp[:8]),
        f"level2track_*{config[role]}*_{stamp}.nc",
    )
    return glob.glob(pattern)[0]


def tracks(config, key):
    """Detections of one track (``stamp_role_trackid``) of a Level 2 file."""
    stamp, role, tid = key.rsplit("_", 2)
    with xr.open_dataset(trackFile(config, role, stamp)) as ds:
        sel = np.flatnonzero(ds.track_id.values == int(tid))
        return ds[["Dmax", "length_legfree"]].isel(pid=sel).load()


def insectLengths(config, manual):
    """
    Valid leg-free lengths of the frames of every manually measured insect.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    manual : pandas.DataFrame
        Manual measurements (one row per frame), see data/manual/README.md.

    Returns
    -------
    insects : pandas.DataFrame
        Per insect: Level 3 id, manual FWL (largest of its frames) and the Level 3
        median leg-free length (for the check).
    frames : pandas.DataFrame
        Per valid frame: insect and leg-free length [mm].
    """
    rows, frames = [], []
    for insect, g in manual.groupby("insect"):
        r = g.iloc[0]
        with xr.open_dataset(trackFile(config, r.camera, r.interval)) as ds:
            tid = int(ds.track_id.values[ds.pid.values == r.pid][0])
        key = f"{r.interval}_{r.camera}_{tid}"
        day = paths.intervalOf(pd.Timestamp(r.interval)).strftime("%Y%m%d")
        with xr.open_dataset(
            paths.levelFile(config, "level3insects", "both", day)
        ) as ds:
            l3 = ds.drop_dims("interval").load()
        hit = [
            iid
            for iid, t in zip(l3.insect_id.values, l3[f"{r.camera}_track"].values)
            if key in str(t).split(";")
        ][0]
        ins = l3.sel(insect_id=hit)
        sizeTracks = str(ins[f"{str(ins.size_camera.values)}_track"].values)
        dets = [tracks(config, k) for k in sizeTracks.split(";")]
        lengths = level3.validLegFreeLengths(dets, config)
        rows.append(
            {
                "insect": insect,
                "insect_id": hit,
                "manual": g.fwl_mm.max(),
                "level3": float(ins.length_legfree.values),
                "median": np.median(lengths),
                "n": len(lengths),
            }
        )
        frames.append(pd.DataFrame({"insect": insect, "legfree": lengths}))
    return pd.DataFrame(rows).set_index("insect"), pd.concat(frames)


def main():
    args = common.parseArgs(__doc__)
    config = cfgModule.readSettings(args.config)
    common.setStyle()
    manual = pd.read_csv(config.insects.ancillary.fwlManual)
    ins, frames = insectLengths(config, manual)
    if not np.allclose(ins["median"], ins.level3, rtol=1e-6):
        print("warning: median leg-free length differs from Level 3 (rerun level3?)")

    toFWL = config.insects.level3.legFree.toFWL
    factor = np.median(ins["median"] / ins.manual)
    if abs(factor - toFWL) > 0.005:
        print(f"warning: calibrated factor {factor:.3f} differs from toFWL {toFWL}")
    ins["fwl"] = ins["median"] / toFWL
    q = frames.groupby("insect").legfree.quantile([0.25, 0.75]).unstack()
    rho = spearmanr(ins.manual, ins.fwl)[0]
    within = np.mean(np.abs(np.log(ins.fwl / ins.manual)) < np.log(1 + WITHIN))

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(common.WIDTH, 3.1), gridspec_kw=dict(wspace=0.3)
    )
    # (a) estimated against manual FWL
    vals = np.concatenate([ins.manual, q[0.25] / toFWL, q[0.75] / toFWL])
    lim = (0.8 * vals.min(), 1.25 * vals.max())
    x = np.geomspace(*lim, 10)
    a.fill_between(
        x,
        x / (1 + WITHIN),
        x * (1 + WITHIN),
        color=common.GREY,
        alpha=0.2,
        lw=0,
        label=f"within {100 * WITHIN:.0f} %",
    )
    a.plot(x, x, color="k", lw=0.8, label="1:1")
    a.errorbar(
        ins.manual,
        ins.fwl,
        yerr=[ins.fwl - q[0.25] / toFWL, q[0.75] / toFWL - ins.fwl],
        fmt="o",
        ms=3.5,
        color=common.BLUE,
        elinewidth=0.6,
        label="insect\n(bar: 25–75 % of its frames)",
    )
    a.set(
        xlim=lim,
        ylim=lim,
        xscale="log",
        yscale="log",
        aspect="equal",
        xlabel="manual FWL (mm)",
        ylabel=f"median leg-free length / {toFWL:.2f} (mm)",
    )
    a.text(
        0.96,
        0.04,
        f"n = {len(ins)}\n$\\rho$ = {rho:.2f}\n"
        f"{100 * within:.0f} % within {100 * WITHIN:.0f} %",
        transform=a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
    )
    a.legend(loc="upper left", fontsize=7)
    common.plainLogTicks(a)
    common.panelLabel(a, "a")

    # (b) leg-free length of each frame / manual FWL, each insect weighted equally
    ratio = frames.legfree.values / ins.manual.reindex(frames.insect).values
    weight = 1 / frames.groupby("insect").legfree.transform("size").values
    b.hist(
        ratio,
        bins=np.arange(0.6, max(3.2, ratio.max()) + 0.1, 0.1),
        weights=100 * weight / weight.sum(),
        color=common.SKY,
        edgecolor="white",
        lw=0.4,
    )
    b.axvline(toFWL, color=common.RED, lw=1.5, label=f"factor {toFWL:.2f}")
    b.set(
        xlabel="leg-free length of a frame / manual FWL",
        ylabel="frames (%, each insect weighted equally)",
    )
    b.legend(loc="upper right", fontsize=7)
    common.panelLabel(b, "b")
    common.saveFigure(fig, "calibration")

    common.writeMacros(
        "calibration",
        {
            "calibNInsects": common.fmt(len(ins)),
            "calibFactor": common.fmt(factor, 2),
            "calibMedianFramesShown": common.fmt(
                float(manual.groupby("insect").n_frames_shown.first().median())
            ),
            "calibNFrames": common.fmt(len(frames)),
            "calibMedianFrames": common.fmt(float(ins.n.median())),
            "calibRho": common.fmt(rho, 2),
            "calibWithinPercent": common.fmt(100 * within),
            "calibWithinBandPercent": common.fmt(100 * WITHIN),
        },
    )


if __name__ == "__main__":
    main()
