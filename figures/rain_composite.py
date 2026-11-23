"""Rain events by day and at night: insect rate relative to the pre-onset baseline."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from visssinsects import analysis

NAME = "rain_composite"
AMS_CLASSES = ["light", "moderate", "heavy"]
COLORS = {
    "light": common.SKY,
    "moderate": common.ORANGE,
    "heavy": common.VERMILLION,
    "moderate/heavy": common.VERMILLION,
}
# macro name part of each class
SHORT = {
    "light": "Light",
    "moderate": "Moderate",
    "heavy": "Heavy",
    "moderate/heavy": "ModHeavy",
}


def compositeClasses(events, cfg):
    """
    Classes of the composite: the AMS classes, or light and moderate/heavy.

    With ``rainComposite.combineModerateHeavy`` the few moderate and heavy events are
    averaged together.
    """
    if cfg.get("combineModerateHeavy", False):
        merged = events["class"].replace(
            {"moderate": "moderate/heavy", "heavy": "moderate/heavy"}
        )
        return events.assign(**{"class": merged}), ["light", "moderate/heavy"]
    return events, AMS_CLASSES


def classMacros(events, prefix):
    """Number, duration, peak rate and usable share of the events per AMS class."""
    macros = {}
    for cls in AMS_CLASSES:
        nEv = events[events["class"] == cls]
        short = SHORT[cls]
        macros[f"rain{prefix}NEvents{short}"] = common.fmt(len(nEv))
        macros[f"rain{prefix}MedianDuration{short}"] = common.fmt(
            nEv["duration_min"].median()
        )
        macros[f"rain{prefix}MedianPeak{short}"] = common.fmt(
            nEv["peak_rate_mmh"].median(), 1
        )
        macros[f"rain{prefix}ObservedFraction{short}"] = common.fmt(
            nEv["observed_fraction"].mean() * 100
        )
    return macros


def heavyRainCheck(insects, intervals, config):
    """
    Insects of the sample in heavy gauge rain and in dry intervals.

    Heavy: at least ``rainComposite.heavyCheckMinMm`` gauge rain in the interval.
    Dry: no rain flag and more than one hour from gauge rain. Rates by day and at
    night, number and median size; scripts/rain_sharp_check.py gives more
    properties and quicklooks.
    """
    cfg = config.insects.analysis.figures.rainComposite
    usable = intervals["usable"].astype(bool)
    daylight = intervals["daylight"].astype(bool)
    heavy = usable & (intervals["precipitation_mm"] >= cfg.heavyCheckMinMm)
    dry = (
        usable & (intervals["rain"] == 0) & (analysis.hoursFromGaugeRain(intervals) > 1)
    )
    sel = insects[analysis.selectInsects(insects, config.insects.analysis.sample)]
    start = pd.DatetimeIndex(sel["interval_start"])
    macros = {}
    for name, mask in (("Heavy", heavy), ("Dry", dry)):
        for when, m in (("Day", mask & daylight), ("Night", mask & ~daylight)):
            ins = sel[start.isin(intervals.index[m])]
            macros[f"rainCheck{name}Rate{when}"] = common.fmt(
                len(ins) / (m.sum() / 6), 1
            )
        ins = sel[start.isin(intervals.index[mask])]
        macros[f"rainCheck{name}N"] = common.fmt(len(ins))
        macros[f"rainCheck{name}Intervals"] = common.fmt(mask.sum())
        macros[f"rainCheck{name}DmaxMedian"] = common.fmt(
            ins["Dmax_median"].median(), 1
        )
    macros["rainCheckHeavyMinMm"] = common.fmt(cfg.heavyCheckMinMm, 1)
    return macros


BIN_WORDS = {
    -60: "MinusSixty",
    -30: "MinusThirty",
    0: "Zero",
    30: "Thirty",
    60: "Sixty",
    90: "Ninety",
    120: "OneTwenty",
    150: "OneFifty",
}


def binnedMean(binned, cls):
    """Mean, SE and number of events per bin of one class."""
    g = binned[binned["class"] == cls].groupby("bin_start")
    return g["relative"].mean(), g["relative"].sem(), g["relative"].count(), g


def composite(axes, events, classes, counts, intervals, cfg, lags, baseline, prefix):
    """
    Composite of one set of events (day or night) in a column of three panels.

    The relative rate is averaged over ``cfg.binMin`` bins per event
    (`analysis.binComposite`) and shown with that of dry control onsets at the same
    time of day (`analysis.controlOnsets`). ``classes`` are the values of
    ``events["class"]`` shown.

    Returns the macros (names start with ``rain{prefix}``) and the rates relative to
    the baseline.
    """
    comp = analysis.rainComposite(counts, intervals, events, lags)
    rel = analysis.relativeToBaseline(comp, "n", baseline, cfg.minBaselineIntervals)
    used = events.loc[rel["event"].unique()]
    # dry control onsets at the same time of day (other days), dry over the whole
    # period shown
    window = (cfg.lagsMin[0], cfg.lagsMin[1])
    ctrlEvents = analysis.controlOnsets(
        events, intervals, cfg.controlMaxShiftDays, window
    )
    ctrlRel = analysis.relativeToBaseline(
        analysis.rainComposite(counts, intervals, ctrlEvents, lags),
        "n",
        baseline,
        cfg.minBaselineIntervals,
    )
    binned = analysis.binComposite(rel, cfg.binMin, cfg.minBinIntervals)
    ctrlBinned = analysis.binComposite(ctrlRel, cfg.binMin, cfg.minBinIntervals)
    half = cfg.binMin / 2
    macros = {
        f"rain{prefix}NEventsUsed": common.fmt(len(used)),
    }
    for cls in classes:
        sub = rel[rel["class"] == cls]
        nEv = events[events["class"] == cls]
        short = SHORT[cls]
        col = COLORS[cls]
        macros[f"rain{prefix}NEvents{short}"] = common.fmt(len(nEv))
        macros[f"rain{prefix}NUsed{short}"] = common.fmt((used["class"] == cls).sum())
        macros[f"rain{prefix}MedianDuration{short}"] = common.fmt(
            nEv["duration_min"].median()
        )
        macros[f"rain{prefix}MedianPeak{short}"] = common.fmt(
            nEv["peak_rate_mmh"].median(), 1
        )
        macros[f"rain{prefix}ObservedFraction{short}"] = common.fmt(
            nEv["observed_fraction"].mean() * 100
        )
        for data, ctrlCurve in ((binned, False), (ctrlBinned, True)):
            mean, se, n, g = binnedMean(data, cls)
            show = n[n >= cfg.minEvents].index
            x = show + half
            axes[0].plot(
                x,
                mean[show],
                "o--" if ctrlCurve else "o-",
                ms=3,
                color=col,
                mfc="white" if ctrlCurve else col,
                zorder=3,
                label=f"{cls}, dry control" if ctrlCurve else cls,
            )
            axes[0].fill_between(
                x,
                (mean - se)[show],
                (mean + se)[show],
                color=col,
                alpha=0.1 if ctrlCurve else 0.25,
                lw=0,
                zorder=2,
            )
            kind = "Control" if ctrlCurve else ""
            for b, word in BIN_WORDS.items():
                if b in show:
                    macros[f"rain{prefix}Bin{kind}{short}{word}"] = common.fmt(
                        mean[b], 2
                    )
            if ctrlCurve:
                continue
            raining = g["raining"].mean()
            axes[1].plot(
                n.index + half,
                n.values,
                "o-",
                ms=3,
                color=col,
                label=f"{cls} (n = {len(nEv)})",
            )
            axes[2].plot(
                raining.index + half, raining.values * 100, "o-", ms=3, color=col
            )
            for b, word in BIN_WORDS.items():
                if b in show:
                    macros[f"rain{prefix}Bin{short}N{word}"] = common.fmt(n[b])
        # per event: mean relative rate in the window after the onset (robust to the
        # single intervals of single events that dominate the mean at one lag),
        # compared with dry control onsets at the same time of day
        after = analysis.windowRatio(sub, cfg.afterLagsMin)
        ctrl = analysis.windowRatio(ctrlRel[ctrlRel["class"] == cls], cfg.afterLagsMin)
        macros[f"rain{prefix}After{short}Median"] = common.fmt(after.median(), 2)
        macros[f"rain{prefix}After{short}N"] = common.fmt(len(after))
        macros[f"rain{prefix}After{short}NBelow"] = common.fmt((after < 1).sum())
        macros[f"rain{prefix}Control{short}Median"] = common.fmt(ctrl.median(), 2)
        macros[f"rain{prefix}Control{short}N"] = common.fmt(len(ctrl))
        macros[f"rain{prefix}Control{short}BelowPercent"] = common.fmt(
            100 * (ctrl < 1).mean()
        )
        p = analysis.medianBelowControl(after, ctrl, cfg.controlNResample)
        macros[f"rain{prefix}After{short}P"] = common.fmtP(p)
        print(
            f"{prefix or 'Day'} {cls}: after/baseline median {after.median():.2f}"
            f" ({(after < 1).sum()}/{len(after)} below 1), control"
            f" {ctrl.median():.2f} ({100 * (ctrl < 1).mean():.0f} % below 1,"
            f" n = {len(ctrl)}), p = {p:.4f}"
        )
        # onset interval (10 min): mean and median over events, events above baseline
        zero = sub.loc[sub["lag_min"] == 0, "relative"].dropna()
        macros[f"rain{prefix}Onset{short}Mean"] = common.fmt(zero.mean(), 1)
        macros[f"rain{prefix}Onset{short}Median"] = common.fmt(zero.median(), 1)
        macros[f"rain{prefix}Onset{short}NUp"] = common.fmt((zero > 1).sum())
        macros[f"rain{prefix}Onset{short}N"] = common.fmt(len(zero))
        macros[f"rain{prefix}Onset{short}Max"] = common.fmt(zero.max(), 0)
        print(f"   bins {binnedMean(binned, cls)[0].round(2).to_dict()}")
        print(f"   control {binnedMean(ctrlBinned, cls)[0].round(2).to_dict()}")
    for ax in axes:
        ax.axvline(0, color="0.4", lw=0.8)
    axes[0].axhline(1, color="0.5", lw=0.6)
    axes[0].axvspan(
        cfg.baselineLagsMin[0],
        cfg.baselineLagsMin[1] + 10,
        color="0.5",
        alpha=0.1,
        lw=0,
    )
    axes[1].legend(loc="center", fontsize=7)
    axes[1].set_ylim(0, None)
    axes[2].set_ylim(0, 100)
    axes[2].set_xlabel("Time relative to rain onset (min)")
    return macros, rel, used


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    cfg = config.insects.analysis.figures.rainComposite
    lags = np.arange(cfg.lagsMin[0], cfg.lagsMin[1] + 1, 10)
    baseline = list(np.arange(cfg.baselineLagsMin[0], cfg.baselineLagsMin[1] + 1, 10))

    events = analysis.rainEvents(intervals, config)
    # day (night) events: the onset interval lies between sunrise and sunset (not);
    # the rates use only the intervals of the same part of the day, so that the
    # baseline is not mixed with the other one
    day = intervals["daylight"].astype(bool).reindex(events["onset"]).values
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(common.WIDTH, 7.2),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    macros = {"rainNEventsAll": common.fmt(len(events))}
    for k, (when, prefix, sel) in enumerate(
        (("day", "", day), ("night", "Night", ~day))
    ):
        ev = events[sel].copy()
        macros.update(classMacros(ev, prefix))
        ev, classes = compositeClasses(ev, cfg)
        counts = analysis.intervalCounts(
            insects, intervals, config.insects.analysis.sample, when=when
        )
        m, rel, used = composite(
            axes[:, k], ev, classes, counts, intervals, cfg, lags, baseline, prefix
        )
        macros.update(m)
        macros[f"rainNEvents{'Day' if when == 'day' else 'Night'}"] = common.fmt(
            len(ev)
        )
        macros[f"rain{prefix}MedianDurationAll"] = common.fmt(
            ev["duration_min"].median()
        )
        # time of day of the onsets of the events with a baseline (controls share it)
        onsetHour = intervals["solar_hour"].reindex(used["onset"]).median()
        macros[f"rain{prefix}OnsetMedianSolarHour"] = common.fmt(onsetHour, 1)
        macros[f"rain{prefix}ObservedFractionAll"] = common.fmt(
            ev["observed_fraction"].mean() * 100
        )
        axes[0, k].set_title(
            f"Events starting {'by day' if when == 'day' else 'at night'}"
        )
        print(when)
        print(
            ev.groupby("class")[["duration_min", "peak_rate_mmh", "observed_fraction"]]
            .describe()
            .T.to_string()
        )
        print(
            rel.groupby(["class", "lag_min"])["relative"]
            .agg(["count", "mean", "sem", "median"])
            .to_string()
        )
    axes[0, 0].set_ylim(0, cfg.figureMaxRelative)
    axes[0, 0].legend(loc="upper left", fontsize=6.5, ncol=2)
    axes[0, 0].set_ylabel("Insect rate / pre-onset baseline")
    axes[1, 0].set_ylabel("Events with a usable\n30-min bin")
    axes[2, 0].set_ylabel("Intervals with gauge\nrain (%)")
    for ax, letter in zip(axes.ravel(), "abcdef"):
        common.panelLabel(ax, letter)
    common.saveFigure(fig, NAME)

    macros["rainBaselineStart"] = common.fmt(-cfg.baselineLagsMin[0])
    macros["rainBaselineEnd"] = common.fmt(-cfg.baselineLagsMin[1])
    macros["rainAfterStart"] = common.fmt(cfg.afterLagsMin[0])
    macros["rainAfterEnd"] = common.fmt(cfg.afterLagsMin[1])
    macros["rainControlMaxShiftDays"] = common.fmt(cfg.controlMaxShiftDays)
    macros["rainControlNResample"] = common.fmt(cfg.controlNResample)
    macros["rainBinMin"] = common.fmt(cfg.binMin)
    macros["rainMinBinIntervals"] = common.fmt(cfg.minBinIntervals)
    macros["rainLagEnd"] = common.fmt(cfg.lagsMin[1])
    macros.update(heavyRainCheck(insects, intervals, config))
    common.writeMacros(NAME, macros)


if __name__ == "__main__":
    main()
