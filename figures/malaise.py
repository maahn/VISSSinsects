"""Weekly Malaise samples vs the VISSS rate by day and at night (counts and biomass)."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from visssinsects import analysis, ancillary

NAME = "malaise"


def vissSamples(insects, intervals, malaise, sample, when="day"):
    """VISSS rates per Malaise sample, with the coverage of the whole period."""
    counts = analysis.intervalCounts(insects, intervals, sample, when=when)
    sums = analysis.intervalSums(insects, intervals, "biomass_mg", sample, when=when)
    both = pd.concat([counts, sums], axis=1)
    out = analysis.periodTotals(both, intervals, malaise["start"], malaise["end"])
    # coverage of the whole period by usable intervals (day and night)
    allCounts = analysis.intervalCounts(insects, intervals, sample)
    cover = analysis.periodTotals(
        allCounts, intervals, malaise["start"], malaise["end"]
    )
    out["coverage_all"] = cover["coverage"].values
    out["observed_all_h"] = cover["observed_h"].values
    return out


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    cfg = config.insects.analysis.figures.malaise
    mal = ancillary.readMalaise(config)
    weekly = mal[mal["duration_h"] >= cfg.minWeeklyH].reset_index(drop=True)
    duration = (weekly["end"] - weekly["start"]) / pd.Timedelta("1h")
    weekly["malaise_mg_per_h"] = weekly["biomass_g"] * 1000 / duration
    visss = vissSamples(insects, intervals, weekly, config.insects.analysis.sample)
    night = vissSamples(
        insects, intervals, weekly, config.insects.analysis.sample, when="night"
    )
    weekly = pd.concat([weekly, visss.drop(columns=["start", "end"])], axis=1)
    weekly["night_n_per_h"] = night["n_per_h"].values
    weekly["night_biomass_mg_per_h"] = night["biomass_mg_per_h"].values
    weekly["mid"] = weekly["start"] + (weekly["end"] - weekly["start"]) / 2
    weekly["mid"] = weekly["mid"].dt.tz_localize(None)
    pd.set_option("display.width", 200)
    print(
        weekly[
            [
                "sample",
                "mid",
                "malaise_mg_per_h",
                "n_per_h",
                "biomass_mg_per_h",
                "observed_h",
                "coverage",
                "coverage_all",
            ]
        ]
    )

    series = [
        ("malaise_mg_per_h", "Malaise biomass", common.VERMILLION, "-"),
        ("n_per_h", "VISSS count, day", common.BLUE, "-"),
        ("biomass_mg_per_h", "VISSS biomass (FWL), day", common.GREEN, "-"),
        ("night_n_per_h", "VISSS count, night", common.BLUE, "--"),
        ("night_biomass_mg_per_h", "VISSS biomass (FWL), night", common.GREEN, "--"),
    ]
    fig = plt.figure(figsize=(common.WIDTH, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, :])
    for col, label, color, ls in series:
        y = weekly[col] / weekly[col].max()
        mfc = color if ls == "-" else "white"
        ax.plot(weekly["mid"], y, "o", ls=ls, ms=4, color=color, mfc=mfc, label=label)
    ax.set_ylabel("Weekly rate / season maximum")
    ax.set_ylim(0, 1.05)
    common.seasonMonths(ax)
    ax.legend(loc="upper right", ncol=2, fontsize=7)
    common.panelLabel(ax, "a")

    macros = {"malNWeekly": common.fmt(len(weekly))}
    pairs = [
        (
            "n_per_h",
            "VISSS count (insects h$^{-1}$)",
            common.BLUE,
            "Count",
        ),
        (
            "biomass_mg_per_h",
            "VISSS biomass (mg h$^{-1}$)",
            common.GREEN,
            "Biomass",
        ),
    ]
    for k, (col, label, color, short) in enumerate(pairs):
        ax = fig.add_subplot(gs[1, k])
        x = weekly["malaise_mg_per_h"]
        texts = []
        for when, prefix, mfc in (("day", "", color), ("night", "Night", "white")):
            y = weekly[col] if when == "day" else weekly[f"night_{col}"]
            ax.plot(x, y, "o", color=color, mfc=mfc, ms=5, label=when.capitalize())
            rho, p, n = analysis.spearman(x, y)
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            texts.append(f"{when}: $\\rho$ = {rho:.2f}, {ptxt}")
            macros[f"mal{prefix}{short}Rho"] = common.fmt(rho, 2)
            macros[f"mal{prefix}{short}P"] = common.fmtP(p)
            macros[f"mal{prefix}{short}N"] = common.fmt(n)
        ax.set_xscale("log")
        ax.set_yscale("log")
        common.plainLogTicks(ax)
        ax.text(
            0.04,
            0.96,
            "\n".join(texts) + f"\nn = {n}",
            transform=ax.transAxes,
            va="top",
            fontsize=7,
        )
        if col == "biomass_mg_per_h":
            common.oneToOne(ax)
        ax.legend(loc="center left" if col == "biomass_mg_per_h" else "lower right")
        ax.set_xlabel("Malaise biomass (mg h$^{-1}$)")
        ax.set_ylabel(label)
        common.panelLabel(ax, "bc"[k])
    common.saveFigure(fig, NAME)

    # coverage and sensitivity
    macros["malCoverageMin"] = common.fmt(weekly["coverage_all"].min() * 100)
    macros["malCoverageMedian"] = common.fmt(weekly["coverage_all"].median() * 100)
    macros["malCoverageMax"] = common.fmt(weekly["coverage_all"].max() * 100)
    macros["malObservedDayHMedian"] = common.fmt(weekly["observed_h"].median())
    macros["malMalaiseTotalG"] = common.fmt(weekly["biomass_g"].sum(), 0)
    low = weekly[weekly["coverage_all"] < 0.5]
    macros["malNLowCoverage"] = common.fmt(len(low))
    sub = weekly[weekly["coverage_all"] >= 0.5]
    r = analysis.spearman(sub["malaise_mg_per_h"], sub["n_per_h"])
    macros["malCountRhoCoverage"] = common.fmt(r[0], 2)
    macros["malCountPCoverage"] = common.fmtP(r[1])
    macros["malCountNCoverage"] = common.fmt(r[2])
    # per-sample coverage as a table of macros (sample number written as letters)
    macros["malCoveragePerSample"] = ", ".join(
        f"{int(r.sample)}: {r.coverage_all * 100:.0f}\\%" for r in weekly.itertuples()
    )
    common.writeMacros(NAME, macros)
    cov = weekly[["sample", "coverage_all", "coverage", "observed_h", "observed_all_h"]]
    print(cov.to_string())
    print(macros)


if __name__ == "__main__":
    main()
