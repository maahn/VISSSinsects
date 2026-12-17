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


def trapRateMacros(config, insects, intervals, weekly):
    """Effective trap sampling rate from the daytime VISSS biomass concentration."""
    cfg = config.insects.analysis.figures.malaise
    X = analysis.concentrationIntegrals(
        insects, intervals, config, weekly["start"], weekly["end"], "biomass_mg"
    )
    ok = (X[["cover_day", "cover_night"]] >= cfg.trapMinCoverage).all(axis=1).values
    M = weekly["biomass_g"].values[ok] * 1000  # mg
    Xd, Xn = X["X_day"].values[ok], X["X_night"].values[ok]
    level = config.insects.analysis.bootstrap.level
    day = analysis.trapRate(M, Xd, cfg.trapNBoot, level)
    both = analysis.trapRate(M, Xd + Xn, cfg.trapNBoot, level)
    late = weekly["start"].dt.tz_localize(None) >= pd.Timestamp(cfg.trapLateSeason)
    late = late.values[ok]
    # separate fits before and from the start of the late season
    early = analysis.trapRate(M[~late], Xd[~late], cfg.trapNBoot, level)
    autumn = analysis.trapRate(M[late], Xd[late], cfg.trapNBoot, level)
    for name, r in (("all", day), ("early", early), ("late", autumn)):
        print(
            f"trap rate (day, {name}) [m3/h]:",
            *np.round(np.array([r["k"], r["kLo"], r["kHi"]]) * 3600),
        )
    print("catch / prediction:", np.round(day["ratio"], 2))
    m3h = lambda v: common.fmt(round(v * 3600, -1))  # noqa: E731, m3/h to 10
    return {
        "malTrapN": common.fmt(ok.sum()),
        "malTrapRate": m3h(day["k"]),
        "malTrapRateLow": m3h(day["kLo"]),
        "malTrapRateHigh": m3h(day["kHi"]),
        "malTrapRateEarly": m3h(early["k"]),
        "malTrapRateEarlyLow": m3h(early["kLo"]),
        "malTrapRateEarlyHigh": m3h(early["kHi"]),
        "malTrapRateLate": m3h(autumn["k"]),
        "malTrapRateLateLow": m3h(autumn["kLo"]),
        "malTrapRateLateHigh": m3h(autumn["kHi"]),
        "malTrapNBoot": common.fmt(cfg.trapNBoot),
        "malTrapLevel": common.fmt(level),
        "malTrapRtwo": common.fmt(day["r2"], 2),
        "malTrapRtwoNight": common.fmt(both["r2"], 2),
        "malTrapNightSharePercent": common.fmt(100 * Xn.sum() / (Xd + Xn).sum()),
        "malTrapRatioMin": common.fmt(day["ratio"].min(), 2),
        "malTrapRatioMax": common.fmt(day["ratio"].max(), 2),
        "malTrapRatioEarlyMin": common.fmt(day["ratio"][~late].min(), 2),
        "malTrapRatioEarlyMax": common.fmt(day["ratio"][~late].max(), 2),
        "malTrapRatioLateMin": common.fmt(day["ratio"][late].min(), 2),
        "malTrapRatioLateMax": common.fmt(day["ratio"][late].max(), 2),
        "malTrapRatioEarlyMedian": common.fmt(np.median(day["ratio"][~late]), 2),
        "malTrapRatioLateMedian": common.fmt(np.median(day["ratio"][late]), 2),
        "malTrapNLate": common.fmt(late.sum()),
    }


def shortSampleMacros(mal, cfg):
    """
    Trap catch per hour in the samples of 11-14 June, which are shorter than a week.

    The samples of at most ``cfg.maxHourlyH`` were all taken during the day and are
    pooled; the two longer ones include the night.
    """
    short = mal[mal["duration_h"] <= cfg.maxHourlyH]
    longer = mal[
        (mal["duration_h"] > cfg.maxHourlyH) & (mal["duration_h"] < cfg.minWeeklyH)
    ]
    if len(longer) != 2:
        raise ValueError(f"expected two samples including the night, got {len(longer)}")

    def rate(d):
        return common.fmt(d["biomass_g"].sum() * 1000 / d["duration_h"].sum())

    macros = {"malShortRate": rate(short)}
    for k, word in enumerate(("First", "Second")):
        macros[f"malNightSampleRate{word}"] = rate(longer.iloc[[k]])
        macros[f"malNightSampleH{word}"] = common.fmt(longer["duration_h"].iloc[k])
    macros["malShortMaxH"] = common.fmt(cfg.maxHourlyH)
    return macros


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    cfg = config.insects.analysis.figures.malaise
    maxLag = config.insects.analysis.correlation.maxLagFraction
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
        ("biomass_mg_per_h", "VISSS dry mass, day", common.GREEN, "-"),
        ("night_n_per_h", "VISSS count, night", common.BLUE, "--"),
        ("night_biomass_mg_per_h", "VISSS dry mass, night", common.GREEN, "--"),
    ]
    fig = plt.figure(figsize=(common.WIDTH, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, :])
    for col, label, color, ls in series:
        y = weekly[col] / weekly[col].max()
        if col != "malaise_mg_per_h":
            rho = analysis.spearman(weekly["malaise_mg_per_h"], weekly[col])[0]
            label = f"{label} ($\\rho$ = {rho:.2f})"
        mfc = color if ls == "-" else "white"
        ax.plot(weekly["mid"], y, "o", ls=ls, ms=4, color=color, mfc=mfc, label=label)
    ax.set_ylabel("Weekly value / season maximum")
    ax.set_ylim(0, 1.05)
    common.seasonMonths(ax)
    # above the panel: the lines reach the season maximum in all parts of the season
    ax.legend(
        loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2, fontsize=7, frameon=False
    )
    common.panelLabel(ax, "a")

    macros = {"malNWeekly": common.fmt(len(weekly))}
    macros.update(shortSampleMacros(mal, cfg))
    pairs = [
        (
            "n_per_h",
            "VISSS count (insects h$^{-1}$)",
            common.BLUE,
            "Count",
        ),
        (
            "biomass_mg_per_h",
            "VISSS dry mass (mg h$^{-1}$)",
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
            rho, p, n, nEff = analysis.spearmanSeries(x, y, maxLag)
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            texts.append(f"{when}: $\\rho$ = {rho:.2f}, {ptxt}")
            macros[f"mal{prefix}{short}Rho"] = common.fmt(rho, 2)
            macros[f"mal{prefix}{short}P"] = common.fmtP(p)
            macros[f"mal{prefix}{short}N"] = common.fmt(n)
            macros[f"mal{prefix}{short}NEff"] = common.fmt(nEff)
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
        ax.legend(loc="lower right")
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
    # samples with low coverage as gaps, so that the series keeps its time axis
    good = weekly["n_per_h"].where(weekly["coverage_all"] >= 0.5)
    r = analysis.spearmanSeries(weekly["malaise_mg_per_h"], good, maxLag)
    macros["malCountRhoCoverage"] = common.fmt(r[0], 2)
    macros["malCountPCoverage"] = common.fmtP(r[1])
    macros["malCountNCoverage"] = common.fmt(r[2])
    # summer weeks alone (before the late season): without the autumn decrease
    summer = weekly[
        weekly["start"].dt.tz_localize(None) < pd.Timestamp(cfg.trapLateSeason)
    ]
    r = analysis.spearmanSeries(
        summer["malaise_mg_per_h"], summer["biomass_mg_per_h"], maxLag
    )
    macros["malSummerBiomassRho"] = common.fmt(r[0], 2)
    macros["malSummerBiomassP"] = common.fmtP(r[1])
    macros["malSummerBiomassN"] = common.fmt(r[2])
    # per-sample coverage as a table of macros (sample number written as letters)
    macros["malCoveragePerSample"] = ", ".join(
        f"{int(r.sample)}: {r.coverage_all * 100:.0f}\\%" for r in weekly.itertuples()
    )
    macros.update(trapRateMacros(config, insects, intervals, weekly))
    common.writeMacros(NAME, macros)
    cov = weekly[["sample", "coverage_all", "coverage", "observed_h", "observed_all_h"]]
    print(cov.to_string())
    print(macros)


if __name__ == "__main__":
    main()
