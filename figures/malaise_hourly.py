"""Hourly Malaise samples (11-14 June) vs the VISSS rate in the same hours."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from visssinsects import analysis, ancillary

NAME = "malaise_hourly"


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    cfg = config.insects.analysis.figures.malaise
    mal = ancillary.readMalaise(config)
    # short samples of the hourly campaign; the weekly samples (which contain them)
    # are left out. Samples longer than maxHourlyH but shorter than a week (the two
    # overnight ones) are shown with another symbol.
    hourly = mal[mal["duration_h"] < cfg.minWeeklyH].reset_index(drop=True)
    hourly["short"] = hourly["duration_h"] <= cfg.maxHourlyH
    duration = (hourly["end"] - hourly["start"]) / pd.Timedelta("1h")
    hourly["malaise_mg_per_h"] = hourly["biomass_g"] * 1000 / duration

    # all hours, day and night: rates per usable interval in the sample period
    counts = analysis.intervalCounts(insects, intervals, config.insects.analysis.sample)
    sums = analysis.intervalSums(
        insects, intervals, "biomass_mg", config.insects.analysis.sample
    )
    both = pd.concat([counts, sums], axis=1)
    visss = analysis.periodTotals(both, intervals, hourly["start"], hourly["end"])
    hourly = pd.concat([hourly, visss.drop(columns=["start", "end"])], axis=1)
    # share of the observed intervals that lie in daylight
    start = hourly["start"].dt.tz_localize(None)
    end = hourly["end"].dt.tz_localize(None)
    light = intervals["daylight"].astype(bool) & intervals["usable"].astype(bool)
    usable = intervals["usable"].astype(bool)
    hourly["day_share"] = [
        light[s : e - pd.Timedelta("1s")].sum()
        / max(usable[s : e - pd.Timedelta("1s")].sum(), 1)
        for s, e in zip(start, end)
    ]
    hourly["night"] = hourly["day_share"] < 0.99  # sample includes night
    hourly["mid"] = (
        (start + (end - start) / 2)
        .dt.tz_localize("UTC")
        .dt.tz_convert(ancillary.LOCAL_TZ)
        .dt.tz_localize(None)
    )
    ok = hourly["observed_h"] > 0
    pd.set_option("display.width", 220)
    print(
        hourly[
            [
                "sample",
                "mid",
                "duration_h",
                "malaise_mg_per_h",
                "n_per_h",
                "biomass_mg_per_h",
                "observed_h",
                "coverage",
                "day_share",
            ]
        ]
    )

    fig = plt.figure(figsize=(common.WIDTH, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, :])
    series = [
        ("malaise_mg_per_h", "Malaise biomass", common.VERMILLION),
        ("n_per_h", "VISSS count", common.BLUE),
        ("biomass_mg_per_h", "VISSS biomass (FWL)", common.GREEN),
    ]
    for col, label, color in series:
        y = hourly[col] / hourly.loc[ok, col].max()
        # day and night samples are not connected over the nightly gap
        ax.plot(hourly["mid"][ok], y[ok], "o", ms=4, color=color, label=label)
    ax.set_ylabel("Rate / maximum of the samples")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Local civil time (CEST), centre of the sample")
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper right", ncol=1)
    common.panelLabel(ax, "a")

    macros = {
        "malHNSamples": common.fmt(int(ok.sum())),
        "malHNShort": common.fmt(int((ok & hourly["short"]).sum())),
        "malHNNight": common.fmt(int((ok & hourly["night"]).sum())),
        "malHCoverageMin": common.fmt(hourly.loc[ok, "coverage"].min() * 100),
        "malHCoverageMedian": common.fmt(hourly.loc[ok, "coverage"].median() * 100),
        "malHNNoVideo": common.fmt(int((~ok).sum())),
    }
    pairs = [
        ("n_per_h", "VISSS count (insects h$^{-1}$)", "Count"),
        ("biomass_mg_per_h", "VISSS biomass (mg h$^{-1}$)", "Biomass"),
    ]
    for k, (col, label, short) in enumerate(pairs):
        ax = fig.add_subplot(gs[1, k])
        d = hourly[ok]
        for night, marker, fill in ((False, "o", True), (True, "s", False)):
            for isShort, alpha in ((True, 1.0), (False, 1.0)):
                sel = d[(d["night"] == night) & (d["short"] == isShort)]
                if len(sel) == 0:
                    continue
                ax.plot(
                    sel["malaise_mg_per_h"],
                    sel[col],
                    marker if isShort else "D",
                    ms=5,
                    mfc=common.BLUE if fill else "none",
                    mec=common.BLUE,
                    ls="",
                    label=(
                        "hour, day"
                        if isShort and not night
                        else (
                            "hour, night"
                            if isShort
                            else (
                                "multi-hour, incl. night"
                                if night
                                else "multi-hour, day"
                            )
                        )
                    ),
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        common.plainLogTicks(ax)
        rho, p, n = analysis.spearman(d["malaise_mg_per_h"], d[col])
        txt = f"$\\rho$ = {rho:.2f}, p = {p:.3f}, n = {n}"
        ds = d[d["short"]]
        rs, ps, ns = analysis.spearman(ds["malaise_mg_per_h"], ds[col])
        txt += f"\nhourly only: $\\rho$ = {rs:.2f}, p = {ps:.3f}, n = {ns}"
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", fontsize=6.5)
        ax.set_xlabel("Malaise biomass (mg h$^{-1}$)")
        ax.set_ylabel(label)
        ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 4)
        if col == "biomass_mg_per_h":
            common.oneToOne(ax)
        if k == 0:
            ax.legend(loc="lower left", fontsize=6)
        common.panelLabel(ax, "bc"[k])
        macros[f"malH{short}Rho"] = common.fmt(rho, 2)
        macros[f"malH{short}P"] = common.fmtP(p)
        macros[f"malH{short}N"] = common.fmt(n)
        macros[f"malH{short}HourlyRho"] = common.fmt(rs, 2)
        macros[f"malH{short}HourlyP"] = common.fmtP(ps)
        macros[f"malH{short}HourlyN"] = common.fmt(ns)
    common.saveFigure(fig, NAME)
    common.writeMacros(NAME, macros)
    print(macros)


if __name__ == "__main__":
    main()
