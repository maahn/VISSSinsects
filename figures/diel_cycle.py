"""Diel cycle of the insect rate in local mean solar time (level3 and sharp)."""

import matplotlib.pyplot as plt
import numpy as np

import common
from visssinsects import analysis

NAME = "diel_cycle"


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    binH = config.insects.analysis.figures.dielBinHours
    window = common.sunWindowSolarHours(config, intervals)

    counts = {
        s: analysis.intervalCounts(insects, intervals, s) for s in ("level3", "sharp")
    }
    cycle = {s: analysis.dielCycle(c, intervals, binH) for s, c in counts.items()}

    fig, axes = plt.subplots(
        2, 1, figsize=(common.WIDTH, 5.2), sharex=True, constrained_layout=True
    )
    ax = axes[0]
    labels = {"level3": "level 3 ($\\geq$ 7 frames, any blur)", "sharp": "sharp"}
    colors = {"level3": common.BLUE, "sharp": common.VERMILLION}
    for s, d in cycle.items():
        x = d["hour"] + binH / 2
        ax.plot(x, d["mean"], "o-", ms=3, color=colors[s], label=labels[s], zorder=3)
        ax.fill_between(
            x,
            d["mean"] - d["se"],
            d["mean"] + d["se"],
            color=colors[s],
            alpha=0.3,
            lw=0,
            zorder=2,
        )
    ax.set_yscale("log")
    ax.set_ylabel("Insects per observed hour")
    common.shadeNight(ax, window)
    ax.axvline(12, color="0.5", lw=0.6, ls=":")
    ax.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0))
    ax.set_xlim(0, 24)
    common.panelLabel(ax, "a")

    ax = axes[1]
    l3, sh = cycle["level3"], cycle["sharp"]
    share = sh["mean"].values / l3["mean"].values * 100
    ax.plot(l3["hour"] + binH / 2, share, "o-", ms=3, color=common.GREEN, zorder=3)
    ax.set_ylabel("Sharp share of insects (%)")
    ax.set_xlabel("Local mean solar time (h)")
    ax.set_ylim(0, None)
    common.shadeNight(ax, window)
    ax.axvline(12, color="0.5", lw=0.6, ls=":")
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlim(0, 24)
    common.panelLabel(ax, "b")
    common.saveFigure(fig, NAME)

    # numbers
    day = analysis.intervalCounts(insects, intervals, "level3", when="day")
    night = analysis.intervalCounts(insects, intervals, "level3", when="night")
    dayS = analysis.intervalCounts(insects, intervals, "sharp", when="day")
    nightS = analysis.intervalCounts(insects, intervals, "sharp", when="night")
    nDay, nNight = day["n"].sum(), night["n"].sum()
    rateDay = nDay / (len(day) / 6)
    rateNight = nNight / (len(night) / 6)
    iPeak = l3["mean"].idxmax()
    sub = l3[(l3["hour"] >= 9) & (l3["hour"] < 17)]
    iDay = sub["mean"].idxmax()
    macros = {
        "dielNLevelThree": common.fmt(
            len(insects[analysis.selectInsects(insects, "level3")])
        ),
        "dielNSharp": common.fmt(
            len(insects[analysis.selectInsects(insects, "sharp")])
        ),
        "dielNightSharePercent": common.fmt(nNight / (nDay + nNight) * 100),
        "dielRateDay": common.fmt(rateDay, 1),
        "dielRateNight": common.fmt(rateNight, 1),
        "dielNightDayRatio": common.fmt(rateNight / rateDay, 1),
        "dielPeakNight": common.fmt(l3.loc[iPeak, "mean"]),
        "dielPeakNightHour": common.fmt(l3.loc[iPeak, "hour"] + binH / 2, 1),
        "dielPeakDay": common.fmt(l3.loc[iDay, "mean"], 1),
        "dielPeakDayHour": common.fmt(l3.loc[iDay, "hour"] + binH / 2, 1),
        "dielPeakSharpDay": common.fmt(
            sh[(sh["hour"] >= 9) & (sh["hour"] < 17)]["mean"].max(), 1
        ),
        "dielSharpShareDayPercent": common.fmt(dayS["n"].sum() / nDay * 100),
        "dielSharpShareNightPercent": common.fmt(nightS["n"].sum() / nNight * 100),
        "dielSunriseEarly": common.fmt(window["sunrise"].min(), 1),
        "dielSunriseLate": common.fmt(window["sunrise"].max(), 1),
        "dielSunsetEarly": common.fmt(window["sunset"].min(), 1),
        "dielSunsetLate": common.fmt(window["sunset"].max(), 1),
        "dielUsableDayH": common.fmt(len(day) / 6),
        "dielUsableNightH": common.fmt(len(night) / 6),
    }
    common.writeMacros(NAME, macros)
    print(l3[["hour", "mean", "se", "n_days"]].to_string())


if __name__ == "__main__":
    main()
