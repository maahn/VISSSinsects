"""Insect rate by day and at night vs weather: daily and interval scale (analysis sample)."""

import matplotlib.pyplot as plt
import numpy as np

import common
from visssinsects import analysis

NAME = "meteorology"

# daily variable -> (axis label, macro suffix)
DAILY = {
    "T_max": ("Daily maximum temperature (°C)", "Tmax"),
    "T_mean": ("Daily mean temperature (°C)", "Tmean"),
    "rh_mean": ("Daily mean relative humidity (%)", "RH"),
    "precipitation_h": ("Rain duration (h per day)", "RainH"),
    "wind_mean": ("Daily mean wind speed above canopy (m s$^{-1}$)", "Wind"),
}


def statText(rho, p, n):
    """Spearman text of a panel."""
    ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    return f"$\\rho$ = {rho:.2f}, {ptxt}\nn = {n}"


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    settings = config.insects.analysis.figures.meteorology
    minCov = config.insects.analysis.minDailyCoverage
    maxLag = config.insects.analysis.correlation.maxLagFraction
    macros = {}

    daily = {}
    for when in ("day", "night"):
        counts = analysis.intervalCounts(
            insects, intervals, config.insects.analysis.sample, when=when
        )
        daily[when] = analysis.dailyTable(
            counts, intervals, minCoverage=minCov, when=when
        )

    fig, axes = plt.subplots(3, 2, figsize=(common.WIDTH, 8.0), constrained_layout=True)
    axes = axes.ravel()
    for k, (col, (label, short)) in enumerate(DAILY.items()):
        ax = axes[k]
        texts = []
        for when, color, name in (
            ("day", common.BLUE, ""),
            ("night", common.PURPLE, "Night"),
        ):
            d = daily[when].asfreq("D")  # regular time axis for the autocorrelation
            x, y = d[col], d["n_per_h"]
            ax.plot(x, y, ".", color=color, alpha=0.35, ms=4, zorder=2)
            b = analysis.binnedMedian(x, y, settings.nBins, settings.minBinCount)
            ax.errorbar(
                b["x"],
                b["median"],
                yerr=[b["median"] - b["q25"], b["q75"] - b["median"]],
                fmt="o-",
                color=color,
                ms=4,
                capsize=2,
                zorder=3,
                label="Day" if when == "day" else "Night",
            )
            rho, p, n, nEff = analysis.spearmanSeries(x, y, maxLag)
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            texts.append(f"{when}: $\\rho$ = {rho:.2f}, {ptxt}")
            macros[f"met{name}{short}Rho"] = common.fmt(rho, 2)
            macros[f"met{name}{short}P"] = common.fmtP(p)
            macros[f"met{name}{short}N"] = common.fmt(n)
            macros[f"met{name}{short}NEff"] = common.fmt(nEff)
        ax.text(
            0.03, 0.97, "\n".join(texts), transform=ax.transAxes, va="top", fontsize=7
        )
        ax.set_xlabel(label)
        if col == "precipitation_h":
            # many dry days: linear up to one 10-min interval, logarithmic above
            ax.set_xscale("symlog", linthresh=1 / 6, linscale=0.4)
            ax.set_xticks([0, 0.2, 0.5, 1, 2, 5])
            ax.set_xticklabels(["0", "0.2", "0.5", "1", "2", "5"])
            ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_ylabel("Insects per hour")
        ax.set_yscale("log")
        common.plainLogTicks(ax, "y")
        common.panelLabel(ax, "abcdef"[k])
    axes[0].legend(loc="lower right")

    # interval scale, daytime, stratified by local solar time of day
    counts = analysis.intervalCounts(
        insects, intervals, config.insects.analysis.sample, when="day"
    )
    meta = intervals.loc[counts.index]
    rate = counts["n"] * 6.0
    ax = axes[5]
    edges = list(settings.strataHours)
    colors = [common.BLUE, common.ORANGE, common.VERMILLION]
    for i, name in enumerate(settings.strataNames):
        sel = (meta["solar_hour"] >= edges[i]) & (meta["solar_hour"] < edges[i + 1])
        x, y = meta.loc[sel, "temperature_degC"], rate[sel]
        # mean and standard error: most 10-min intervals have no or one insect, so
        # the median and quartiles only take the values 0, 6, 12 per hour
        b = analysis.binnedMedian(x, y, settings.nBins, settings.minBinCount)
        rho, p, n = analysis.spearman(x, y)
        lo = "sunrise" if edges[i] == edges[0] else f"{edges[i]:g} h"
        hi = "sunset" if edges[i + 1] == edges[-1] else f"{edges[i + 1]:g} h"
        label = f"{name} ({lo} to {hi}): $\\rho$ = {rho:.2f}, n = {n}"
        ax.errorbar(
            b["x"],
            b["mean"],
            yerr=b["se"],
            fmt="o-",
            color=colors[i],
            ms=3,
            capsize=1.5,
            lw=1,
            alpha=0.9,
            label=label,
        )
        macros[f"metInt{name.capitalize()}Rho"] = common.fmt(rho, 2)
        macros[f"metInt{name.capitalize()}N"] = common.fmt(n)
    # night: all intervals between sunset and sunrise
    cn = analysis.intervalCounts(
        insects, intervals, config.insects.analysis.sample, when="night"
    )
    metaN = intervals.loc[cn.index]
    x, y = metaN["temperature_degC"], cn["n"] * 6.0
    b = analysis.binnedMedian(x, y, settings.nBins, settings.minBinCount)
    rho, p, n = analysis.spearman(x, y)
    ax.errorbar(
        b["x"],
        b["mean"],
        yerr=b["se"],
        fmt="s-",
        color=common.PURPLE,
        ms=3,
        capsize=1.5,
        lw=1,
        alpha=0.9,
        label=f"night: $\\rho$ = {rho:.2f}, n = {n}",
    )
    ax.set_xlabel("Temperature of the 10-min interval (°C)")
    ax.set_ylabel("Insects per hour")
    ax.set_yscale("log")
    # room for the legend above the curves
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * (hi / lo) ** 0.6)
    ax.legend(loc="upper left", title="Local solar time", fontsize=6.5)
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    common.plainLogTicks(ax, "y")
    common.panelLabel(ax, "f")
    common.saveFigure(fig, NAME)

    # overall numbers
    macros["metIntNightRho"] = common.fmt(rho, 2)
    macros["metIntNightN"] = common.fmt(n)
    rho, p, n = analysis.spearman(meta["temperature_degC"], rate)
    macros["metIntAllDayRho"] = common.fmt(rho, 2)
    macros["metIntAllDayN"] = common.fmt(n)
    macros["metNDaysDay"] = common.fmt(daily["day"]["n_per_h"].notna().sum())
    macros["metNDaysNight"] = common.fmt(daily["night"]["n_per_h"].notna().sum())
    macros["metMinCoveragePercent"] = common.fmt(minCov * 100)
    macros["corrMaxLagPercent"] = common.fmt(maxLag * 100)
    common.writeMacros(NAME, macros)
    for k, v in macros.items():
        print(k, v)


if __name__ == "__main__":
    main()
