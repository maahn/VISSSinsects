"""
Method figure: detection, body and leg-free length, tracking and matching of one insect.

All panels are drawn from the stored data of one example insect
(``config.insects.analysis.figures.method.insectId``): the image crops and masks of
the imagesL1detect archives, the level2track and level2match files and the level 3
record. The geometry of panels b and d is recomputed with `visssinsects.bodywing`,
which is the same computation as in the processing.
"""

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.gridspec import GridSpec
from VISSSlib import tools

import common
from visssinsects import bodywing, config as cfgModule, detection, paths, quicklooks

FRAME = (1280, 1024)  # image size [px]
INTERVAL = pd.Timedelta("10min")


def trackDetections(config, role, trackGlobal, interval):
    """Detections of one track (all files of the day) with their archive and file."""
    day = interval.strftime("%Y%m%d")
    tab = paths.listIntervalFiles(
        config, "level2track", config[role], day, byInterval=True
    )
    rows = []
    for fname in tab["fname"]:
        with xr.open_dataset(fname) as ds:
            names = dict(zip(ds["track"].values.tolist(), ds["track_global"].values))
            ids = [i for i, g in names.items() if g == trackGlobal]
            if not ids:
                continue
            det = ds.isel(pid=np.isin(ds["track_id"].values, ids))
            rows.append(
                pd.DataFrame(
                    {
                        "pid": det["pid"].values,
                        "capture_id": det["capture_id"].values,
                        "time": det["capture_time"].values,
                        "x": det["position_centroid"].values[:, 0],
                        "y": det["position_centroid"].values[:, 1],
                        "blur": det["blur"].values,
                        "FWL": det["FWL"].values,
                        "Dmax": det["Dmax"].values,
                        "local_track": det["track_id"].values,
                        "archive": quicklooks._imageArchive(fname, config),
                        "file": fname,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True).sort_values("time")


def readCrop(archive, pid, archives):
    """Image and mask of one detection."""
    if archive not in archives:
        archives[archive] = tools.imageZipFile(archive, mode="r")
    im = archives[archive].extractnpy("%07i" % pid)
    return im[..., 0], im[..., 1]


def outline(mask):
    """Outer contour of a mask as (n, 2) array."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    return cnt, np.vstack([cnt[:, 0, :], cnt[:1, 0, :]])


def pad(img, shape, value=None):
    """Centre an image on a canvas of the given shape (cropped if larger)."""
    if value is None:
        # background of the crop: median of its border pixels
        border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
        value = np.median(border)
    out = np.full(shape, value, dtype=img.dtype)
    h, w = min(img.shape[0], shape[0]), min(img.shape[1], shape[1])
    y0, x0 = (shape[0] - h) // 2, (shape[1] - w) // 2
    iy, ix = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = img[iy : iy + h, ix : ix + w]
    return out


def scaleBar(ax, img, mmPerPx, mm=1.0):
    """1 mm scale bar above the upper right corner of an image axis."""
    px = mm / mmPerPx
    w = img.shape[1]
    ax.plot([w - 1 - px, w - 1], [-3, -3], color="k", lw=2, clip_on=False)
    ax.text(w - 1 - px / 2, -5, f"{mm:g} mm", ha="center", va="bottom", fontsize=6)


def main():
    args = common.parseArgs(__doc__)
    config = cfgModule.readSettings(args.config)
    common.setStyle()
    settings = config.insects.analysis.figures.method
    mmPerPx = 1e-3 / config.calibration.slope
    insectId = str(settings.insectId)
    day = insectId[:8]
    with xr.open_dataset(paths.levelFile(config, "level3insects", "both", day)) as ds:
        insect = ds.drop_dims("interval").sel(insect_id=insectId).load()
    interval = pd.Timestamp(insect["interval_start"].values)
    det = {
        role: trackDetections(
            config, role, str(insect[f"{role}_track"].values), interval
        )
        for role in ("leader", "follower")
    }
    archives = {}

    # matched pairs of detections (level2match of the interval)
    match = paths.listIntervalFiles(
        config, "level2match", "both", day, byInterval=True
    ).set_index("interval")["fname"]
    with xr.open_dataset(match[interval]) as ds:
        pairs = pd.DataFrame(
            {
                "leader_pid": ds["pair_leader_pid"].values,
                "follower_pid": ds["pair_follower_pid"].values,
                "score": ds["pair_score"].values,
            }
        )
    pairs = pairs[
        pairs["leader_pid"].isin(det["leader"]["pid"])
        & pairs["follower_pid"].isin(det["follower"]["pid"])
    ]

    fig = plt.figure(figsize=(common.WIDTH, 5.5))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.75, 0.55, 0.55], hspace=0.42)
    top = gs[0].subgridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.5)

    # (a) detection on a typical leader frame: body length and leg-free length of the
    # frame closest to the Level 3 values of the insect (the same frame is used in b)
    lead = det["leader"]
    opening = detection.bodyOpening(config)
    legPx = detection.legOpeningPx(config)
    allPieces = config.insects.detection.get("contourJoin") == "group"
    toFWL = config.insects.level3.legFree.toFWL

    def legFree(mask):
        """Leg-free mask and its longest extent (p1, p2, length [px]) or None."""
        m = bodywing.legFreeMask(mask, legPx)
        return m, bodywing.feretLine(m, largestOnly=not allPieces)

    misfit = []
    for _, d in lead.iterrows():
        im, ma = readCrop(d["archive"], d["pid"], archives)
        cr = im.copy()
        cr[ma == 0] = 255
        f = bodywing.bodyWingFeatures(
            cr, ma, None, config.calibration.slope, bodyOpening=opening
        )
        line = legFree(ma)[1]
        lf = line[2] * mmPerPx if line is not None else np.nan
        misfit.append(
            abs(np.log(f["body_length"] / float(insect["body_length"])))
            + abs(np.log(lf / float(insect["length_legfree"])))
        )
    misfit = pd.Series(misfit, index=lead.index)
    best = lead.loc[misfit.idxmin() if misfit.notna().any() else lead["blur"].idxmax()]
    img, mask = readCrop(best["archive"], best["pid"], archives)
    cnt, line = outline(mask)
    ax = fig.add_subplot(top[0])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.plot(line[:, 0], line[:, 1], color=common.ORANGE, lw=1, label="mask outline")
    (cx, cy), r = cv2.minEnclosingCircle(cnt)
    ax.add_patch(
        plt.Circle(
            (cx, cy),
            r,
            fill=False,
            ls="--",
            color=common.PURPLE,
            lw=1,
            label=f"$D_\\mathrm{{max}}$ = {2 * r * mmPerPx:.1f} mm",
        )
    )
    (ex, ey), (ew, eh), ea = cv2.fitEllipseDirect(cnt)
    t = np.linspace(0, 2 * np.pi, 100)
    ca, sa = np.cos(np.deg2rad(ea)), np.sin(np.deg2rad(ea))
    ax.plot(
        ex + ew / 2 * np.cos(t) * ca - eh / 2 * np.sin(t) * sa,
        ey + ew / 2 * np.cos(t) * sa + eh / 2 * np.sin(t) * ca,
        color=common.SKY,
        lw=1,
        label="fitted ellipse",
    )
    ax.set_xlim(min(-0.5, cx - r - 1), max(img.shape[1] - 0.5, cx + r + 1))
    ax.set_ylim(max(img.shape[0] - 0.5, cy + r + 1), min(-0.5, cy - r - 1))
    scaleBar(ax, img, mmPerPx)
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=6, ncol=1)
    common.panelLabel(ax, "a")

    # (b) body and leg-free length on the same frame as panel a
    frameB = best
    imgB, maskB = readCrop(frameB["archive"], frameB["pid"], archives)
    crop = imgB.copy()
    crop[maskB == 0] = 255
    geo = bodywing.bodyWingGeometry(
        crop, maskB, config.calibration.slope, bodyOpening=opening
    )
    ax = fig.add_subplot(top[1])
    ax.imshow(imgB, cmap="gray", vmin=0, vmax=255)
    freeMask, freeLine = legFree(maskB)
    cnts, _ = cv2.findContours(freeMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for k, c in enumerate(cnts):
        c = np.vstack([c[:, 0, :], c[:1, 0, :]])
        ax.plot(
            c[:, 0],
            c[:, 1],
            color=common.GREEN,
            lw=1,
            label="without legs and antennae" if k == 0 else None,
        )
    if geo is not None:
        bc = geo["bodyContour"][:, 0, :]
        bc = np.vstack([bc, bc[:1]])
        ax.plot(bc[:, 0], bc[:, 1], color=common.PURPLE, lw=1, label="body")
        v = geo["body"]["vertices"]
        ax.plot(
            [v[0][0], v[1][0]],
            [v[0][1], v[1][1]],
            color=common.BLUE,
            lw=1.5,
            label=f"body length {geo['features']['body_length']:.1f} mm",
        )
    if freeLine is not None:
        p1, p2, length = freeLine
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            color=common.RED,
            lw=1.5,
            label=f"leg-free length {length * mmPerPx:.1f} mm",
        )
    ax.set_xlim(-0.5, imgB.shape[1] - 0.5)
    ax.set_ylim(imgB.shape[0] - 0.5, -0.5)
    scaleBar(ax, imgB, mmPerPx)
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=6, ncol=1)
    common.panelLabel(ax, "b")

    # (c, right) 3D flight path from the matched pairs: the cameras look from
    # perpendicular horizontal directions, so the horizontal image position of each
    # camera is one horizontal coordinate and the image row the common height
    ax = fig.add_subplot(top[2], projection="3d")
    xyz = (
        pairs[["leader_pid", "follower_pid"]]
        .merge(
            det["leader"][["pid", "time", "x", "y"]].rename(
                columns={"pid": "leader_pid", "x": "xL", "y": "yL"}
            ),
            on="leader_pid",
        )
        .merge(
            det["follower"][["pid", "x"]].rename(
                columns={"pid": "follower_pid", "x": "xF"}
            ),
            on="follower_pid",
        )
        .sort_values("time")
    )
    X = xyz["xL"].values * mmPerPx
    Y = xyz["xF"].values * mmPerPx
    Z = (FRAME[1] - xyz["yL"].values) * mmPerPx
    ms = (xyz["time"] - xyz["time"].iloc[0]).dt.total_seconds().values * 1e3
    ax.plot(X, Y, Z, color=common.GREY, lw=0.6)
    sc = ax.scatter(X, Y, Z, c=ms, cmap="viridis", s=8, depthshade=False)
    ax.set_xlim(0, FRAME[0] * mmPerPx)
    ax.set_ylim(0, FRAME[0] * mmPerPx)
    ax.set_zlim(0, FRAME[1] * mmPerPx)
    ax.set_box_aspect((FRAME[0], FRAME[0], FRAME[1]))
    ax.set_xlabel("leader x (mm)", fontsize=6, labelpad=-6)
    ax.set_ylabel("follower x (mm)", fontsize=6, labelpad=-6)
    ax.set_zlabel("height (mm)", fontsize=6, labelpad=-4)
    ax.tick_params(labelsize=5, pad=-2)
    for setTicks in (ax.set_xticks, ax.set_yticks):
        setTicks([0, 25, 50, 75])
    ax.set_zticks([0, 20, 40, 60])
    ax.view_init(elev=20, azim=-60)
    # pad keeps the colour bar clear of the height label
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.3, shrink=0.7)
    cb.set_label("time (ms)")
    ax.text2D(0.0, 1.04, "c", transform=ax.transAxes, fontweight="bold", fontsize=9)

    # (d) track: leader crops along the track
    nShow = int(settings.nTrackFrames)
    idx = np.linspace(0, len(lead) - 1, nShow).round().astype(int)
    crops = [
        readCrop(r["archive"], r["pid"], archives)[0]
        for _, r in lead.iloc[idx].iterrows()
    ]
    size = (max(c.shape[0] for c in crops), max(c.shape[1] for c in crops))
    row = gs[1].subgridspec(1, nShow, wspace=0.05)
    for k, (cimg, (_, r)) in enumerate(zip(crops, lead.iloc[idx].iterrows())):
        ax = fig.add_subplot(row[k])
        ax.imshow(pad(cimg, size), cmap="gray", vmin=0, vmax=255)
        ms = (r["time"] - lead["time"].iloc[0]).total_seconds() * 1e3
        title = f"{ms:.0f} ms"
        line = legFree(readCrop(r["archive"], r["pid"], archives)[1])[1]
        if line is not None:
            # offset of the crop on the padded canvas (see `pad`)
            off = np.array(
                [(size[1] - cimg.shape[1]) // 2, (size[0] - cimg.shape[0]) // 2]
            )
            p1, p2 = line[0] + off, line[1] + off
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=common.RED, lw=1)
            title += f"\n{line[2] * mmPerPx:.1f} mm"
        ax.set_title(title, fontsize=6, pad=2)
        ax.axis("off")
        if k == 0:
            common.panelLabel(ax, "d", x=-0.15, y=1.15)

    # (e) matching: matched leader/follower pairs
    nPairs = int(settings.nPairs)
    pairs = pairs.merge(
        lead[["pid", "time", "archive"]].rename(
            columns={"pid": "leader_pid", "archive": "leader_archive"}
        ),
        on="leader_pid",
    ).merge(
        det["follower"][["pid", "archive"]].rename(
            columns={"pid": "follower_pid", "archive": "follower_archive"}
        ),
        on="follower_pid",
    )
    pairs = pairs.sort_values("time")
    pidx = np.linspace(0, len(pairs) - 1, nPairs).round().astype(int)
    shown = pairs.iloc[pidx]
    imgsL = [
        readCrop(r["leader_archive"], r["leader_pid"], archives)[0]
        for _, r in shown.iterrows()
    ]
    imgsF = [
        readCrop(r["follower_archive"], r["follower_pid"], archives)[0]
        for _, r in shown.iterrows()
    ]
    size = (
        max(c.shape[0] for c in imgsL + imgsF),
        max(c.shape[1] for c in imgsL + imgsF),
    )
    # leader and follower image of a pair touch; the gaps between the pairs take the
    # space of the gaps of row d, so that the images have the same size there
    gapD = 0.05 * (2 * nPairs - 1) / (nPairs - 1)  # in image widths
    row = gs[2].subgridspec(1, nPairs, wspace=gapD / 2)
    for k, (il, iff, (_, r)) in enumerate(zip(imgsL, imgsF, shown.iterrows())):
        ms = (r["time"] - lead["time"].iloc[0]).total_seconds() * 1e3
        pair = row[k].subgridspec(1, 2, wspace=0)
        for j, (cimg, name) in enumerate(((il, "L"), (iff, "F"))):
            ax = fig.add_subplot(pair[j])
            ax.imshow(pad(cimg, size), cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{name} {ms:.0f} ms", fontsize=6, pad=2)
            ax.axis("off")
            if k == 0 and j == 0:
                common.panelLabel(ax, "e", x=-0.15, y=1.15)

    common.saveFigure(fig, "method")
    duration = (insect["end_time"] - insect["start_time"]).values / np.timedelta64(
        1, "ms"
    )
    common.writeMacros(
        "method",
        {
            "methodInsectTime": pd.Timestamp(insect["start_time"].values).strftime(
                "%-d %B %Y, %H:%M"
            ),
            "methodNFramesLeader": common.fmt(int(insect["n_frames_leader"])),
            "methodNFramesFollower": common.fmt(int(insect["n_frames_follower"])),
            "methodNPairs": common.fmt(int(insect["n_matched_pairs"])),
            "methodDurationMs": common.fmt(duration),
            "methodDmax": common.fmt(float(insect["Dmax_max"]), 1),
            "methodFWL": common.fmt(float(insect["FWL"]), 1),
            "methodLegFree": common.fmt(float(insect["length_legfree"]), 1),
            "methodNLegFree": common.fmt(int(insect["n_legfree"])),
            "methodBodyLength": common.fmt(float(insect["body_length"]), 1),
            "methodBiomass": common.fmt(float(insect["biomass_mg"]), 2),
            "methodBodyOpeningPercent": common.fmt(100 * opening),
        },
    )


if __name__ == "__main__":
    main()
