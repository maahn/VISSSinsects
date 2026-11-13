"""Season overview: daily temperature, rain and VISSS data coverage."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from visssinsects import analysis

NAME = "climate"


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)

    # daily weather of all days with intervals (also those without usable video):
    # dailyTable takes the days from the counts, so give it zeros for every interval
    allDays = pd.DataFrame({"n": 0}, index=intervals.index)
    daily = analysis.dailyTable(allDays, intervals, config=config)
    cover = analysis.dailyCoverage(intervals)
    gaps = analysis.gapStatistics(intervals)
    days = pd.date_range(intervals.index.min().normalize(), intervals.index.max())
    daily = daily.reindex(days)
    cover = cover.reindex(days)

    fig, axes = plt.subplots(
        3, 1, figsize=(common.WIDTH, 6.0), sharex=True, constrained_layout=True
    )
    ax = axes[0]
    ax.fill_between(
        days, daily["T_min"], daily["T_max"], color=common.SKY, alpha=0.5, lw=0
    )
    ax.plot(days, daily["T_mean"], color=common.BLUE, label="mean")
    ax.fill_between([], [], [], color=common.SKY, alpha=0.5, label="min to max")
    ax.set_ylabel("Air temperature (°C)")
    ax.legend(loc="upper right", ncol=2)
    common.panelLabel(ax, "a")

    ax = axes[1]
    ax.bar(days, daily["precipitation_mm"], width=1.0, color=common.BLUE)
    ax.set_ylabel("Daily rain (mm)")
    common.panelLabel(ax, "b")

    ax = axes[2]
    ax.bar(
        days,
        cover["usable"] * 100,
        width=1.0,
        color=common.SKY,
        label="VISSS usable (both cameras observed)",
    )
    ax.bar(
        days,
        cover["rain_flag"] * 100,
        width=1.0,
        color=common.VERMILLION,
        alpha=0.8,
        label="intervals flagged as rain",
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of the day (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.05, 1.0), ncol=2)
    common.panelLabel(ax, "c")
    common.seasonMonths(ax)
    ax.set_xlim(days[0], days[-1])
    common.saveFigure(fig, NAME)

    nDaysData = int((cover["usable"] > 0).sum())
    nDaysFull = int((cover["usable"] >= config.insects.analysis.minDailyCoverage).sum())
    ok = daily["T_mean"].notna()
    macros = {
        "climNDays": common.fmt(len(days)),
        "climNDaysData": common.fmt(nDaysData),
        "climNDaysCovered": common.fmt(nDaysFull),
        "climUsableH": common.fmt(intervals["usable"].sum() / 6),
        "climUsablePercent": common.fmt(intervals["usable"].mean() * 100, 0),
        "climTmean": common.fmt(intervals["temperature_degC"].mean(), 1),
        "climTmax": common.fmt(intervals["temperature_degC"].max(), 1),
        "climTmin": common.fmt(intervals["temperature_degC"].min(), 1),
        "climRainTotal": common.fmt(daily["precipitation_mm"].sum(), 0),
        "climRainDays": common.fmt(int((daily["precipitation_mm"] >= 1).sum())),
        "climRainIntervals": common.fmt(int(gaps.loc["gauge_rain", "n"])),
        "climGapRainPercent": common.fmt(gaps.loc["gauge_rain", "gap_fraction"] * 100),
        "climGapDryPercent": common.fmt(gaps.loc["gauge_dry", "gap_fraction"] * 100),
        "climGapRainSharePercent": common.fmt(
            gaps.loc["gauge_rain", "gap_share"] * 100
        ),
        "climWeatherDays": common.fmt(int(ok.sum())),
    }
    common.writeMacros(NAME, macros)
    print(gaps)
    print(daily["precipitation_mm"].describe())


if __name__ == "__main__":
    main()
