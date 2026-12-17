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


def binnedMedian(binned, cls, nResample, level):
    """
    Median over events per bin of one class, its bootstrap interval and the number of
    events.

    The relative rate of an event in a bin is a ratio of small counts, so the median
    takes few distinct values (0, 0.5, 1, ...); the mean is dominated by single events.
    """
    g = binned[binned["class"] == cls].groupby("bin_start")["relative"]
    stats = g.apply(lambda v: analysis.medianInterval(v, nResample, level))
    median = stats.map(lambda s: s[0])
    return median, stats.map(lambda s: s[1]), stats.map(lambda s: s[2]), g.count()


def relativeRates(events, counts, intervals, cfg, baselineLagsMin, windowMin):
    """
    Rates relative to the pre-onset baseline of the rain events and of their controls.

    The dry control onsets (`analysis.controlOnsets`) lie at the same time of day on
    other days and are dry over ``windowMin``, the lags [min] of the composite.
    """
    lags = np.arange(windowMin[0], windowMin[1] + 1, 10)
    baseline = list(np.arange(baselineLagsMin[0], baselineLagsMin[1] + 1, 10))

    def relative(ev):
        comp = analysis.rainComposite(counts, intervals, ev, lags)
        return analysis.relativeToBaseline(
            comp, "n", baseline, cfg.minBaselineIntervals
        )

    ctrlEvents = analysis.controlOnsets(
        events, intervals, cfg.controlMaxShiftDays, windowMin
    )
    return relative(events), relative(ctrlEvents)


def sensitivityMacros(events, classes, counts, intervals, cfg, level, prefix):
    """
    Per-event ratio after the onset for other windows and baselines.

    Each variant in ``cfg.sensitivity`` replaces the window after the onset
    (``afterLagsMin``) or the baseline (``baselineLagsMin``); the lags of the
    composite and the dry period of the controls are extended to cover them.
    """
    macros = {}
    for name, var in cfg.sensitivity.items():
        after = var.get("afterLagsMin", cfg.afterLagsMin)
        base = var.get("baselineLagsMin", cfg.baselineLagsMin)
        window = (min(cfg.lagsMin[0], base[0]), max(cfg.lagsMin[1], after[1]))
        rel, ctrlRel = relativeRates(events, counts, intervals, cfg, base, window)
        tag = f"rain{prefix}Sens{name[0].upper()}{name[1:]}"
        macros[f"{tag}AfterStart"] = common.fmt(after[0])
        macros[f"{tag}AfterEnd"] = common.fmt(after[1])
        macros[f"{tag}BaselineStart"] = common.fmt(-base[0])
        macros[f"{tag}BaselineEnd"] = common.fmt(-base[1])
        for cls in classes:
            ev = analysis.windowRatio(rel[rel["class"] == cls], after)
            ctrl = analysis.windowRatio(ctrlRel[ctrlRel["class"] == cls], after)
            ratio, lo, hi = analysis.medianRatioInterval(
                ev, ctrl, cfg.controlNResample, level
            )
            p = analysis.medianBelowControl(ev, ctrl, cfg.controlNResample)
            short = SHORT[cls]
            macros[f"{tag}{short}Median"] = common.fmt(ev.median(), 2)
            macros[f"{tag}{short}ControlMedian"] = common.fmt(ctrl.median(), 2)
            macros[f"{tag}{short}N"] = common.fmt(len(ev))
            macros[f"{tag}{short}P"] = common.fmtP(p)
            macros[f"{tag}{short}Ratio"] = common.fmt(ratio, 2)
            macros[f"{tag}{short}RatioLow"] = common.fmt(lo, 2)
            macros[f"{tag}{short}RatioHigh"] = common.fmt(hi, 2)
            print(
                f"{prefix or 'Day'} {cls} {name} (baseline {base}, after {after}):"
                f" median {ev.median():.2f} (n = {len(ev)}), control"
                f" {ctrl.median():.2f}, ratio {ratio:.2f} ({lo:.2f}-{hi:.2f}),"
                f" p = {p:.4f}"
            )
    return macros


def composite(ax, events, classes, counts, intervals, cfg, level, prefix):
    """
    Composite of one set of events (day or night) in one panel.

    The relative rate is averaged over ``cfg.binMin`` bins per event
    (`analysis.binComposite`) and shown with that of dry control onsets at the same
    time of day (`analysis.controlOnsets`). ``classes`` are the values of
    ``events["class"]`` shown.

    Returns the macros (names start with ``rain{prefix}``) and the rates relative to
    the baseline.
    """
    rel, ctrlRel = relativeRates(
        events, counts, intervals, cfg, cfg.baselineLagsMin, cfg.lagsMin
    )
    used = events.loc[rel["event"].unique()]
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
            median, lo, hi, n = binnedMedian(data, cls, cfg.controlNResample, level)
            show = n[n >= cfg.minEvents].index
            x = show + half
            nUsed = (used["class"] == cls).sum()
            ax.plot(
                x,
                median[show],
                "o--" if ctrlCurve else "o-",
                ms=3,
                color=col,
                mfc="white" if ctrlCurve else col,
                zorder=3,
                label=f"{cls}, dry control" if ctrlCurve else f"{cls} (n = {nUsed})",
            )
            ax.fill_between(
                x,
                lo[show],
                hi[show],
                color=col,
                alpha=0.1 if ctrlCurve else 0.25,
                lw=0,
                zorder=2,
            )
            kind = "Control" if ctrlCurve else ""
            # range of the medians after the onset (from the onset bin, from 30 min)
            for start, word in ((0, "FromZero"), (30, "FromThirty")):
                after = median[show][show >= start]
                for stat in ("Min", "Max"):
                    value = after.min() if stat == "Min" else after.max()
                    macros[f"rain{prefix}Bin{kind}{short}{word}{stat}"] = common.fmt(
                        value, 1
                    )
            for b, word in BIN_WORDS.items():
                if b in show:
                    macros[f"rain{prefix}Bin{kind}{short}{word}"] = common.fmt(
                        median[b], 2
                    )
            if ctrlCurve:
                continue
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
        # median of the events relative to that of the controls, with a bootstrap
        # interval over events and controls
        ratio, lo, hi = analysis.medianRatioInterval(
            after, ctrl, cfg.controlNResample, level
        )
        macros[f"rain{prefix}After{short}Ratio"] = common.fmt(ratio, 2)
        macros[f"rain{prefix}After{short}RatioLow"] = common.fmt(lo, 2)
        macros[f"rain{prefix}After{short}RatioHigh"] = common.fmt(hi, 2)
        print(
            f"{prefix or 'Day'} {cls}: after/baseline median {after.median():.2f}"
            f" ({(after < 1).sum()}/{len(after)} below 1), control"
            f" {ctrl.median():.2f} ({100 * (ctrl < 1).mean():.0f} % below 1,"
            f" n = {len(ctrl)}), p = {p:.4f}, ratio {ratio:.2f} ({lo:.2f}-{hi:.2f})"
        )
        # onset interval (10 min): mean and median over events, events above baseline
        zero = sub.loc[sub["lag_min"] == 0, "relative"].dropna()
        macros[f"rain{prefix}Onset{short}Mean"] = common.fmt(zero.mean(), 1)
        macros[f"rain{prefix}Onset{short}Median"] = common.fmt(zero.median(), 1)
        macros[f"rain{prefix}Onset{short}NUp"] = common.fmt((zero > 1).sum())
        macros[f"rain{prefix}Onset{short}N"] = common.fmt(len(zero))
        macros[f"rain{prefix}Onset{short}Max"] = common.fmt(zero.max(), 0)
        for name, data in (("bins", binned), ("control", ctrlBinned)):
            median = binnedMedian(data, cls, cfg.controlNResample, level)[0]
            print(f"   {name} {median.round(2).to_dict()}")
    ax.axvline(0, color="0.4", lw=0.8)
    ax.axhline(1, color="0.5", lw=0.6)
    ax.axvspan(
        cfg.baselineLagsMin[0],
        cfg.baselineLagsMin[1] + 10,
        color="0.5",
        alpha=0.1,
        lw=0,
    )
    ax.set_xlabel("Time relative to rain onset (min)")
    return macros, rel, used


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    cfg = config.insects.analysis.figures.rainComposite
    level = config.insects.analysis.bootstrap.level

    events = analysis.rainEvents(intervals, config)
    # day (night) events: the onset interval lies between sunrise and sunset (not);
    # the rates use only the intervals of the same part of the day, so that the
    # baseline is not mixed with the other one
    day = intervals["daylight"].astype(bool).reindex(events["onset"]).values
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(common.WIDTH, 3.2),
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
            axes[k], ev, classes, counts, intervals, cfg, level, prefix
        )
        macros.update(m)
        macros.update(
            sensitivityMacros(ev, classes, counts, intervals, cfg, level, prefix)
        )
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
        axes[k].set_title(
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
    axes[0].set_ylim(0, cfg.figureMaxRelative)
    for ax in axes:
        ax.legend(loc="upper left", fontsize=6, ncol=2)
    axes[0].set_ylabel("Insect rate / pre-onset baseline\n(median over events)")
    for ax, letter in zip(axes, "ab"):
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
    macros["rainLevel"] = common.fmt(level)
    macros.update(heavyRainCheck(insects, intervals, config))
    common.writeMacros(NAME, macros)


if __name__ == "__main__":
    main()
