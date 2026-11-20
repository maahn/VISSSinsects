"""
Daily quicklook of the level 3 insects for quality checks.

Modelled on `VISSSlib.quicklooks.createLevel1matchParticlesQuicklook`: the day is split
into ``nTiles`` time slices with the same number of insects, and every tile shows a
random selection of the insects that start in it. An insect is shown by its sharpest
detection of the leader and, if matched, of the follower camera side by side. A colour
bar under each insect gives its class (`insectClass`; green = analysis sample), the
label its number of frames and, if seen by both cameras, "M" and the number of
matched frames. With ``config.insects.quicklooks.particles.sampleOnly`` only the
insects used in the analyses are shown (`analysis.analysisSample`: the analysis sample
in the usable intervals).
"""

import os

import cv2
import matplotlib as mpl
import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image, ImageDraw, ImageFont
from VISSSlib import tools
from VISSSlib.quicklooks import Packer_patched, _crop

from . import __version__, paths

# colour bar under each insect (RGB)
CLASS_COLORS = {
    "matched": (0, 160, 0),
    ">= minFrames": (30, 90, 230),
    "< minFrames": (240, 140, 0),
}
_BACKGROUND = 50
_BAR_HEIGHT = 4


def quicklookFile(config, day):
    """File name of the insect quicklook of a day."""
    level = "level3insectsParticles"
    base = config["pathQuicklooks"].format(
        level=level, version=__version__, site=config["site"]
    )
    name = f"{level}_V{__version__}_{config['site']}_{day}.png"
    return os.path.join(base, day[:4], day[4:6], name)


def _imageArchive(trackFile, config):
    """imagesL1detect archive belonging to a level2track file (None if missing)."""
    stamp = os.path.basename(trackFile).split("_")[-1].replace(".nc", "")
    camera = os.path.basename(trackFile).split("_")[-2]
    fname = os.path.join(
        paths.levelDir(config, "imagesL1detect", stamp[:8]),
        f"imagesL1detect_*{camera}_{stamp}.bin",
    )
    import glob

    found = glob.glob(fname)
    return found[0] if found else None


DETECTION_COLUMNS = [
    "track_global",
    "segment",
    "pid",
    "capture_time",
    "x",
    "y",
    "blur",
    "Dmax",
    "archive",
]


def dayDetections(config, day, role):
    """
    All tracked detections of one camera and day.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.
    role : str
        ``leader`` or ``follower``.

    Returns
    -------
    pandas.DataFrame
        Columns `DETECTION_COLUMNS`: global track id, ``segment`` (file stamp and
        track number inside the file, i.e. the piece of a track before stitching),
        ``pid``, ``capture_time``, centroid ``x``/``y`` [px], ``blur``, ``Dmax`` [px]
        and ``archive`` (imagesL1detect file name or None).
    """
    tab = paths.listIntervalFiles(
        config, "level2track", config[role], day, byInterval=True
    )
    rows = []
    for fname in tab["fname"]:
        stamp = os.path.basename(fname).split("_")[-1].replace(".nc", "")
        with xr.open_dataset(fname) as ds:
            names = dict(zip(ds["track"].values.tolist(), ds["track_global"].values))
            trackId = ds["track_id"].values
            position = ds["position_centroid"].values
            det = pd.DataFrame(
                {
                    "track_global": [names[t] for t in trackId],
                    "segment": [f"{stamp}_{t}" for t in trackId],
                    "pid": ds["pid"].values,
                    "capture_time": ds["capture_time"].values,
                    "x": position[:, 0],
                    "y": position[:, 1],
                    "blur": ds["blur"].values,
                    "Dmax": ds["Dmax"].values,
                }
            )
        det["archive"] = _imageArchive(fname, config)
        rows.append(det)
    if len(rows) == 0:
        return pd.DataFrame(columns=DETECTION_COLUMNS)
    return pd.concat(rows, ignore_index=True)[DETECTION_COLUMNS]


def bestDetections(config, day, role, detections=None):
    """
    Sharpest detection of every track of one camera and day.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.
    role : str
        ``leader`` or ``follower``.
    detections : pandas.DataFrame, optional
        Output of `dayDetections` (read if not given).

    Returns
    -------
    pandas.DataFrame
        Index ``track_global``; columns ``pid``, ``blur``, ``Dmax`` and ``archive``
        (imagesL1detect file name or None).
    """
    if detections is None:
        detections = dayDetections(config, day, role)
    det = detections[["track_global", "pid", "blur", "Dmax", "archive"]]
    det = det.sort_values(["blur", "Dmax"], ascending=False)
    return det.drop_duplicates("track_global").set_index("track_global")


def _pickDetection(trackIds, best):
    """Sharpest detection of an insect over its tracks of one camera (None if none)."""
    if not isinstance(trackIds, str) or trackIds == "":
        return None
    ids = [t for t in trackIds.split(";") if t in best.index]
    if len(ids) == 0:
        return None
    sub = best.loc[ids].sort_values(["blur", "Dmax"], ascending=False)
    return sub.iloc[0]


def insectClass(insects, config):
    """
    Class of each insect (keys of `CLASS_COLORS`).

    ``matched`` is the analysis sample (`analysis.addSampleFlags`: both cameras,
    at least ``insects.analysis.minMatchedPairs`` matched frames); the others are
    split by the level 3 frame minimum.
    """
    from .analysis import addSampleFlags

    cls = np.full(len(insects), "< minFrames", dtype=object)
    cls[insects["enough_frames"].values.astype(bool)] = ">= minFrames"
    if len(insects):
        cls[addSampleFlags(insects, config)["in_volume"].values] = "matched"
    return cls


def classLegend(config, short=False):
    """Legend text of every class of `CLASS_COLORS` (short: for narrow labels)."""
    minFrames = config.insects.level3.minFramesLevel3
    pairs = config.insects.analysis.minMatchedPairs
    return {
        "matched": (
            "in sample" if short else f"sample: both cameras, >= {pairs} matched frames"
        ),
        ">= minFrames": f"other, >= {minFrames} frames",
        "< minFrames": f"other, < {minFrames} frames",
    }


def _label(text):
    im = np.zeros((100, 100), dtype=np.uint8)
    im = cv2.putText(im, text, (0, 50), cv2.FONT_HERSHEY_PLAIN, 0.75, 255, 1)
    im = _crop(im)
    im[im == 0] = _BACKGROUND
    return im


def insectImage(insect, best, archives, maxSize=(150, 100)):
    """
    Image of one insect: sharpest leader and follower crops, label and class bar.

    Parameters
    ----------
    insect : pandas.Series
        Row of the level 3 table, with ``class``.
    best : dict
        role -> output of `bestDetections`.
    archives : dict
        Cache of open image archives (file name -> archive).
    maxSize : tuple of int, optional
        Largest height and width [px] of the crops; larger ones are shrunk and the
        factor is added to the label (e.g. "/3").

    Returns
    -------
    numpy.ndarray or None
        RGB image, None if no crop was found.
    """
    crops = []
    for role in ("leader", "follower"):
        det = _pickDetection(insect[f"{role}_track"], best[role])
        if det is None or det["archive"] is None:
            continue
        if det["archive"] not in archives:
            archives[det["archive"]] = tools.imageZipFile(det["archive"], mode="r")
        try:
            crops.append(
                archives[det["archive"]].extractnpy("%07i" % det["pid"])[..., 0]
            )
        except KeyError:
            continue
    if len(crops) == 0:
        return None
    im = crops[0]
    for crop in crops[1:]:
        im = tools.concatImgX(im, crop, background=_BACKGROUND)
    text = "%i" % insect["n_frames"]
    if insect["matched"]:
        text += "M%i" % insect["n_matched_pairs"]
    shrink = int(np.ceil(max(im.shape[0] / maxSize[0], im.shape[1] / maxSize[1])))
    if shrink > 1:
        size = (max(1, im.shape[1] // shrink), max(1, im.shape[0] // shrink))
        im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        text += "/%i" % shrink
    label = _label(text)
    if label.shape[1] <= im.shape[1]:
        im = tools.concatImgY(im, label, background=_BACKGROUND)
    im = np.pad(im, [(0, 1), (0, 1)], constant_values=0)
    rgb = np.repeat(im[..., None], 3, axis=2)
    bar = np.zeros((_BAR_HEIGHT, rgb.shape[1], 3), dtype=np.uint8)
    bar[:] = CLASS_COLORS[insect["class"]]
    return np.vstack((rgb, bar))


def _tile(images, width, heightMax):
    """Pack images into one tile of fixed size."""
    if len(images) == 0:
        return np.zeros((heightMax, width, 3), dtype=np.uint8)
    mosaic = Packer_patched([Image.fromarray(im) for im in images]).pack(
        container_width=width, container_height_max=heightMax
    )
    mosaic = np.array(mosaic.convert("RGB"))
    if mosaic.shape[1] < width:
        mosaic = np.pad(mosaic, [(0, 0), (0, width - mosaic.shape[1]), (0, 0)])
    return mosaic[:heightMax, :width]


def createInsectQuicklook(
    config,
    day,
    nTiles=60,
    nRows=4,
    containerWidth=200,
    containerHeightMax=300,
    extra=1,
    skipExisting=True,
):
    """
    Quicklook of the insects of one day.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.
    nTiles, nRows : int, optional
        Number of time tiles and of rows they are arranged in.
    containerWidth, containerHeightMax : int, optional
        Size of a tile [px].
    extra : int, optional
        Space between tiles [px].
    skipExisting : bool, optional
        Do nothing if the quicklook exists.

    Returns
    -------
    str or None
        File name, None if skipped.
    """
    fOut = quicklookFile(config, day)
    if skipExisting and os.path.isfile(fOut):
        return None
    l3 = os.path.join(
        paths.levelDir(config, "level3insects", day),
        f"level3insects_V{__version__}_{config['site']}_both_{day}.nc",
    )

    mplTtf = os.path.join(os.path.dirname(mpl.matplotlib_fname()), "fonts", "ttf")
    font = ImageFont.truetype(f"{mplTtf}/DejaVuSans.ttf", 35)
    fontL = ImageFont.truetype(f"{mplTtf}/DejaVuSans.ttf", 16)
    totalWidth = (containerWidth + extra) * nTiles // nRows
    header = 100  # two lines: title and scale bar, legend
    maxHeight = (20 + extra + containerHeightMax) * nRows + header + 10
    out = Image.new("RGB", (totalWidth, maxHeight), color=(255, 255, 255))
    draw = ImageDraw.Draw(out)

    nInsects, nPlotted = 0, 0
    sampleOnly = config.insects.quicklooks.particles.get("sampleOnly", False)
    if os.path.isfile(l3):
        with xr.open_dataset(l3) as ds:
            ds = ds.load()
        insects = ds.drop_dims("interval").to_dataframe().reset_index()
        if sampleOnly and len(insects):
            from .analysis import addUsableFlags, analysisSample

            intervals = ds[
                [v for v in ds.data_vars if ds[v].dims == ("interval",)]
            ].to_dataframe()
            insects = insects[
                analysisSample(insects, addUsableFlags(intervals, config), config)
            ]
    if not os.path.isfile(l3) or len(insects) == 0:
        draw.text((totalWidth // 3, maxHeight // 3), "no data", (0, 0, 0), font=font)
    else:
        nInsects = len(insects)
        insects["class"] = insectClass(insects, config)
        best = {
            role: bestDetections(config, day, role) for role in ("leader", "follower")
        }
        times = insects["start_time"].values
        edges = np.percentile(
            times.astype("datetime64[ns]").astype(np.int64),
            np.linspace(0, 100, nTiles + 1),
        ).astype("datetime64[ns]")
        archives = {}
        tiles = []
        for tt, (t1, t2) in enumerate(zip(edges[:-1], edges[1:])):
            last = tt == nTiles - 1
            sel = (times >= t1) & ((times <= t2) if last else (times < t2))
            sub = insects[sel].sample(frac=1, random_state=tt)
            images, area = [], 0
            for _, insect in sub.iterrows():
                im = insectImage(
                    insect,
                    best,
                    archives,
                    maxSize=(containerHeightMax // 2, containerWidth // 2),
                )
                if im is None:
                    continue
                images.append(im)
                area += im.shape[0] * im.shape[1]
                if len(sub) >= 5 and area > 0.95 * containerWidth * containerHeightMax:
                    break
            nPlotted += len(images)
            mosaic = _tile(images, containerWidth, containerHeightMax)
            label = Image.new("RGB", (containerWidth, 20), (255, 255, 255))
            text = "%s-%s" % (
                pd.Timestamp(t1).strftime("%H:%M:%S"),
                pd.Timestamp(t2).strftime("%H:%M:%S"),
            )
            if len(images) < len(sub):
                text += " (R)"
            ImageDraw.Draw(label).text((0, 0), text, (0, 0, 0), font=fontL)
            tiles.append(np.vstack((np.array(label), mosaic)))
        for archive in archives.values():
            archive.close()
        nCols = nTiles // nRows
        height = max(t.shape[0] for t in tiles)
        for nRow in range(nRows):
            x = 0
            for tile in tiles[nCols * nRow : nCols * (nRow + 1)]:
                out.paste(Image.fromarray(tile), (x, height * nRow + header))
                x += tile.shape[1] + extra

    # title with scale bar and colour legend
    tenmm = 1e6 / (1 / config.calibration.slope) / 100
    title = (
        "%s-%s-%s %s, %i of %i %s plotted (sharpest leader | follower crop), 10 mm ="
        % (
            day[:4],
            day[4:6],
            day[6:],
            config["name"],
            nPlotted,
            nInsects,
            "insects of the analysis sample" if sampleOnly else "insects",
        )
    )
    draw.text((0, 0), title, (0, 0, 0), font=font)
    x = draw.textlength(title, font=font) + 15
    draw.line((x, 30, x + round(tenmm), 30), fill=0, width=5)
    x, y = 0, 45
    legend = classLegend(config)
    if sampleOnly:
        legend = {"matched": legend["matched"] + ", usable intervals"}
    for name, text in legend.items():
        draw.rectangle((x, y + 12, x + 40, y + 32), fill=CLASS_COLORS[name])
        draw.text((x + 50, y), text, (0, 0, 0), font=font)
        x += 50 + draw.textlength(text, font=font) + 40
    draw.text(
        (x, y), "label: frames, M + number of matched frames", (0, 0, 0), font=font
    )

    os.makedirs(os.path.dirname(fOut), exist_ok=True)
    out.save(fOut)
    return fOut
