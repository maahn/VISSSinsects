"""Counts vs blur limit and example crops per blur class."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from visssinsects import analysis, quicklooks

NAME = "blur_limit"
BACKGROUND = 50


def limitLabel(limit):
    """Legend text of a blur limit."""
    return "no limit" if not limit else f"blur $\\geq$ {limit:g}"


def cropMosaic(config, insects, day, lo, hi, cfg, best, archives):
    """
    Mosaic of random level 3 insects of one day with ``lo <= blur_median < hi``.

    Returns
    -------
    numpy.ndarray
        RGB image, and the number of insects of the class on that day.
    """
    sel = insects[
        analysis.selectInsects(insects, "level3")
        & (insects["interval_start"].dt.strftime("%Y%m%d") == day)
        & (insects["blur_median"] >= lo)
        & (insects["blur_median"] < hi)
    ].copy()
    sel["class"] = quicklooks.insectClass(sel)
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(sel))
    images = []
    for i in order:
        im = quicklooks.insectImage(
            sel.iloc[i], best, archives, maxSize=tuple(cfg.maxSize)
        )
        if im is not None:
            images.append(im)
        if len(images) == cfg.nPerClass:
            break
    cellH = max([im.shape[0] for im in images] + [1]) + 2
    cellW = max([im.shape[1] for im in images] + [1]) + 2
    nCol = cfg.columns
    nRow = int(np.ceil(cfg.nPerClass / nCol))
    out = np.full((nRow * cellH, nCol * cellW, 3), BACKGROUND, dtype=np.uint8)
    for k, im in enumerate(images):
        r, c = divmod(k, nCol)
        out[
            r * cellH : r * cellH + im.shape[0], c * cellW : c * cellW + im.shape[1]
        ] = im
    return out, len(sel)


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    cfg = config.insects.analysis.figures
    limits = list(cfg.blurLimits)
    window = common.sunWindowSolarHours(config, intervals)
    macros = {}

    colors = [common.GREY, common.SKY, common.ORANGE, common.VERMILLION]
    totals, cycles, rates = {}, {}, {}
    for limit in limits:
        counts = analysis.intervalCounts(insects, intervals, "level3", minBlur=limit)
        cycles[limit] = analysis.dielCycle(counts, intervals, cfg.dielBinHours)
        totals[limit] = int(counts["n"].sum())
        for when in ("day", "night"):
            c = analysis.intervalCounts(
                insects, intervals, "level3", when=when, minBlur=limit
            )
            rates[(limit, when)] = c["n"].sum() / (len(c) / 6)
    names = ["none", "ten", "thirty", "hundred"]

    fig = plt.figure(figsize=(common.WIDTH, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.8])
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(limits))
    w = 0.38
    ax.bar(
        x - w / 2,
        [rates[(l, "day")] for l in limits],
        w,
        color=common.ORANGE,
        label="day",
    )
    ax.bar(
        x + w / 2,
        [rates[(l, "night")] for l in limits],
        w,
        color=common.BLUE,
        label="night",
    )
    ax.set_yscale("log")
    ax.set_ylim(1, 500)
    ax.set_xticks(x, [limitLabel(l) for l in limits], fontsize=6.5)
    ax.set_ylabel("Insects per observed hour")
    for i, l in enumerate(limits):
        ax.text(
            i,
            ax.get_ylim()[1],
            f"n = {totals[l]:,}",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    ax.legend(loc="upper right")
    common.panelLabel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    binH = cfg.dielBinHours
    for l, color in zip(limits, colors):
        d = cycles[l]
        xs = d["hour"] + binH / 2
        ax.plot(xs, d["mean"], "o-", ms=2.5, color=color, label=limitLabel(l))
        ax.fill_between(
            xs, d["mean"] - d["se"], d["mean"] + d["se"], color=color, alpha=0.25, lw=0
        )
    ax.set_yscale("log")
    common.shadeNight(ax, window)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 6))
    ax.set_xlabel("Local mean solar time (h)")
    ax.set_ylabel("Insects per observed hour")
    ax.legend(loc="upper center", fontsize=6)
    common.panelLabel(ax, "b")

    # example crops of one day per blur class
    cc = cfg.blurCrops
    day = cc.day
    best = {
        r: quicklooks.bestDetections(config, day, r) for r in ("leader", "follower")
    }
    archives = {}
    sub = gs[1, :].subgridspec(1, 4)
    edges = list(cc.edges)
    letters = "cdef"
    for k in range(4):
        lo, hi = edges[k], edges[k + 1]
        mosaic, nDay = cropMosaic(config, insects, day, lo, hi, cc, best, archives)
        axm = fig.add_subplot(sub[0, k])
        axm.imshow(mosaic)
        axm.set_xticks([])
        axm.set_yticks([])
        for spine in axm.spines.values():
            spine.set_visible(False)
        title = f"blur {lo:g}-{hi:g}" if hi < 1e6 else f"blur $\\geq$ {lo:g}"
        axm.set_title(f"{title}\n({nDay} insects on {day[6:]}.{day[4:6]}.)", fontsize=7)
        common.panelLabel(axm, letters[k], x=-0.02, y=1.12)
        macros[f"blurCrop{names[k].capitalize()}NDay"] = common.fmt(nDay)
    for a in archives.values():
        try:
            a.close()
        except Exception:
            pass
    common.saveFigure(fig, NAME)

    # numbers
    for l, name in zip(limits, names):
        n = name.capitalize()
        macros[f"blurTotal{n}"] = common.fmt(totals[l])
        macros[f"blurShare{n}"] = common.fmt(totals[l] / totals[limits[0]] * 100)
        macros[f"blurRateDay{n}"] = common.fmt(rates[(l, "day")], 1)
        macros[f"blurRateNight{n}"] = common.fmt(rates[(l, "night")], 1)
        d = cycles[l]
        macros[f"blurPeak{n}"] = common.fmt(d["mean"].max())
        macros[f"blurPeakHour{n}"] = common.fmt(
            d.loc[d["mean"].idxmax(), "hour"] + binH / 2, 1
        )
    macros["blurCropDay"] = f"{day[6:]}.{day[4:6]}.{day[:4]}"
    common.writeMacros(NAME, macros)
    print(macros)


if __name__ == "__main__":
    main()
