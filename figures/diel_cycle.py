"""Diel cycle of the insect rate in local mean solar time (analysis sample)."""

import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats

import common
from visssinsects import analysis

NAME = "diel_cycle"


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    binH = config.insects.analysis.figures.dielBinHours
    sample = config.insects.analysis.sample
    window = common.sunWindowSolarHours(config, intervals)

    counts = analysis.intervalCounts(insects, intervals, sample)
    cycle = analysis.dielCycle(
        counts, intervals, binH, config.insects.analysis.bootstrap
    )
    # all insects of at least minFramesLevel3 frames, in or outside the common volume:
    # only for the sample size and the shape of the cycle
    cycleAll = analysis.dielCycle(
        analysis.intervalCounts(insects, intervals, "level3"), intervals, binH
    )

    fig, ax = plt.subplots(figsize=(common.WIDTH, 3.0), constrained_layout=True)
    x = cycle["hour"] + binH / 2
    ax.plot(x, cycle["mean"], "o-", ms=3, color=common.VERMILLION, zorder=3)
    ax.fill_between(
        x,
        cycle["lo"],
        cycle["hi"],
        color=common.VERMILLION,
        alpha=0.3,
        lw=0,
        zorder=2,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Insects per observed hour")
    ax.set_xlabel("Local mean solar time (h)")
    common.shadeNight(ax, window)
    ax.axvline(12, color="0.5", lw=0.6, ls=":")
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlim(0, 24)
    common.saveFigure(fig, NAME)

    # numbers
    day = analysis.intervalCounts(insects, intervals, sample, when="day")
    night = analysis.intervalCounts(insects, intervals, sample, when="night")
    dayAll = analysis.intervalCounts(insects, intervals, "level3", when="day")
    nightAll = analysis.intervalCounts(insects, intervals, "level3", when="night")
    nDay, nNight = day["n"].sum(), night["n"].sum()
    rateDay = nDay / (len(day) / 6)
    rateNight = nNight / (len(night) / 6)
    # usable intervals only (dense rain: raindrop tracks of many frames)
    nAll = dayAll["n"].sum() + nightAll["n"].sum()
    nSample = nDay + nNight
    iPeak = cycle["mean"].idxmax()
    sub = cycle[(cycle["hour"] >= 9) & (cycle["hour"] < 17)]
    iDay = sub["mean"].idxmax()
    rhoShape = scipy.stats.spearmanr(cycle["mean"], cycleAll["mean"]).statistic
    # time between consecutive insects of the sample within usable intervals, and size,
    # by day and night (indications of light attraction)
    sel = insects[analysis.selectInsects(insects, sample)].copy()
    sel["interval"] = pd.DatetimeIndex(sel["interval_start"])
    sel = sel[sel["interval"].isin(intervals.index[intervals["usable"].astype(bool)])]
    sel["daylight"] = intervals["daylight"].astype(bool).reindex(sel["interval"]).values
    sel = sel.sort_values("start_time")
    gap = (
        sel.groupby("interval")["start_time"].diff().dt.total_seconds()
    )  # within one interval only
    perInterval = sel.groupby("interval").size()
    # frames per insect (time in view) of small and large insects by day and night,
    # and the blur of the insects outside the common volume (seen by one camera:
    # distance from its focal plane)
    large = sel["Dmax_max"] > config.insects.analysis.figures.dielLargeDmaxMm
    blurred = insects[
        analysis.selectInsects(insects, "level3") & ~insects["in_volume"].astype(bool)
    ]
    bStart = pd.DatetimeIndex(blurred["interval_start"])
    blurred = blurred[bStart.isin(intervals.index[intervals["usable"].astype(bool)])]
    bDay = (
        intervals["daylight"]
        .astype(bool)
        .reindex(pd.DatetimeIndex(blurred["interval_start"]))
    )
    bDay = bDay.values
    frames = {}
    for key, isDay in (("Day", True), ("Night", False)):
        when = sel["daylight"] == isDay
        frames[f"dielFrames{key}"] = common.fmt(sel.loc[when, "n_frames"].median())
        frames[f"dielFramesSmall{key}"] = common.fmt(
            sel.loc[when & ~large, "n_frames"].median()
        )
        frames[f"dielFramesLarge{key}"] = common.fmt(
            sel.loc[when & large, "n_frames"].median()
        )
        frames[f"dielBlurOutside{key}"] = common.fmt(
            blurred.loc[bDay == isDay, "blur_median"].median()
        )
    frames["dielLargeDmaxMm"] = common.fmt(
        config.insects.analysis.figures.dielLargeDmaxMm, 1
    )
    macros = {
        "dielNLevelThree": common.fmt(nAll),
        "dielNSample": common.fmt(nSample),
        "dielNSampleDay": common.fmt(nDay),
        "dielNSampleNight": common.fmt(nNight),
        "dielOutsideFactor": common.fmt(nAll / nSample),
        "dielOutsideFactorDay": common.fmt(dayAll["n"].sum() / nDay, 1),
        "dielOutsideFactorNight": common.fmt(nightAll["n"].sum() / nNight),
        "dielOutsideShapeRho": common.fmt(rhoShape, 2),
        "dielNightSharePercent": common.fmt(nNight / (nDay + nNight) * 100),
        "dielRateDay": common.fmt(rateDay, 1),
        "dielRateNight": common.fmt(rateNight, 1),
        "dielNightDayRatio": common.fmt(rateNight / rateDay, 1),
        "dielPeakNight": common.fmt(cycle.loc[iPeak, "mean"]),
        "dielPeakNightHour": common.fmt(cycle.loc[iPeak, "hour"] + binH / 2, 1),
        "dielPeakDay": common.fmt(cycle.loc[iDay, "mean"], 1),
        "dielPeakDayHour": common.fmt(cycle.loc[iDay, "hour"] + binH / 2, 1),
        "dielMinDay": common.fmt(
            cycle[(cycle["hour"] >= 5) & (cycle["hour"] < 12)]["mean"].min(), 1
        ),
        "dielZeroDayPercent": common.fmt(100 * (day["n"] == 0).mean()),
        "dielSunriseEarly": common.fmt(window["sunrise"].min(), 1),
        "dielSunriseLate": common.fmt(window["sunrise"].max(), 1),
        "dielSunsetEarly": common.fmt(window["sunset"].min(), 1),
        "dielSunsetLate": common.fmt(window["sunset"].max(), 1),
        "dielUsableDayH": common.fmt(len(day) / 6),
        "dielUsableNightH": common.fmt(len(night) / 6),
        "dielGapDayS": common.fmt(gap[sel["daylight"]].median()),
        "dielGapNightS": common.fmt(gap[~sel["daylight"]].median()),
        "dielMaxPerInterval": common.fmt(perInterval.max()),
        "dielDmaxDay": common.fmt(sel.loc[sel["daylight"], "Dmax_max"].median(), 1),
        "dielDmaxNight": common.fmt(sel.loc[~sel["daylight"], "Dmax_max"].median(), 1),
    }
    macros.update(frames)
    boot = config.insects.analysis.bootstrap
    macros["dielBootBlockDays"] = common.fmt(boot.blockDays)
    macros["dielBootNResample"] = common.fmt(boot.nResample)
    macros["dielBootLevel"] = common.fmt(boot.level)
    macros["dielLagOneMin"] = common.fmt(cycle["lag1"].min(), 2)
    macros["dielLagOneMax"] = common.fmt(cycle["lag1"].max(), 2)
    common.writeMacros(NAME, macros)
    print(cycle[["hour", "mean", "se", "lo", "hi", "n_days"]].to_string())


if __name__ == "__main__":
    main()
