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


def composite(axes, events, classes, counts, intervals, cfg, lags, baseline, prefix):
    """
    Composite of one set of events (day or night) in a column of three panels.

    ``classes`` are the values of ``events["class"]`` shown.

    Returns the macros (names start with ``rain{prefix}``) and the rates relative to
    the baseline.
    """
    comp = analysis.rainComposite(counts, intervals, events, lags)
    rel = analysis.relativeToBaseline(comp, "n", baseline, cfg.minBaselineIntervals)
    used = events.loc[rel["event"].unique()]
    # dry control onsets at the same time of day (other days)
    window = (cfg.baselineLagsMin[0], cfg.afterLagsMin[1])
    ctrlEvents = analysis.controlOnsets(
        events, intervals, cfg.controlMaxShiftDays, window
    )
    ctrlLags = [lag for lag in lags if window[0] <= lag <= window[1]]
    ctrlRel = analysis.relativeToBaseline(
        analysis.rainComposite(counts, intervals, ctrlEvents, ctrlLags),
        "n",
        baseline,
        cfg.minBaselineIntervals,
    )
    macros = {
        f"rain{prefix}NEventsUsed": common.fmt(len(used)),
    }
    for cls in classes:
        sub = rel[rel["class"] == cls]
        nEv = events[events["class"] == cls]
        short = SHORT[cls]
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
        g = sub.groupby("lag_min")
        n = g["relative"].count()
        mean = g["relative"].mean()
        se = g["relative"].sem()
        show = n[n >= cfg.minEvents].index
        col = COLORS[cls]
        label = f"{cls} (n = {len(nEv)})"
        axes[0].plot(show, mean[show], "o-", ms=3, color=col, zorder=3)
        axes[0].fill_between(
            show,
            (mean - se)[show],
            (mean + se)[show],
            color=col,
            alpha=0.25,
            lw=0,
            zorder=2,
        )
        axes[1].plot(n.index, n.values, "o-", ms=3, color=col, label=label)
        frac = g["raining"].apply(lambda v: v.dropna().astype(float).mean())
        axes[2].plot(frac.index, frac.values * 100, "o-", ms=3, color=col, label=cls)
        for lag, word in ((0, "Zero"), (60, "Sixty"), (120, "OneTwenty")):
            if lag in mean.index:
                macros[f"rain{prefix}Rel{short}Lag{word}"] = common.fmt(mean[lag], 2)
                macros[f"rain{prefix}Rel{short}N{word}"] = common.fmt(n[lag])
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
        # events with more insects in the onset interval than in the baseline
        zero = sub[sub["lag_min"] == 0]
        macros[f"rain{prefix}NUp{short}LagZero"] = common.fmt(
            (zero["relative"] > 1).sum()
        )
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
    ymax = 5
    axes[0].set_ylim(0, ymax)
    off = []
    for cls in classes:
        g = rel[rel["class"] == cls].groupby("lag_min")["relative"]
        m, n, se = g.mean(), g.count(), g.sem()
        for lag in m.index[(m > ymax) & (n >= cfg.minEvents)]:
            off.append(f"{cls}, {lag} min: {m[lag]:.1f} $\\pm$ {se[lag]:.1f}")
            axes[0].plot(lag, ymax, "^", color=COLORS[cls], clip_on=False)
    if off:
        axes[0].text(
            0.2,
            0.97,
            "off scale (mean $\\pm$ SE): " + "; ".join(off),
            transform=axes[0].transAxes,
            va="top",
            fontsize=6.5,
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
    axes[0, 0].set_ylabel("Insect rate / pre-onset baseline")
    axes[1, 0].set_ylabel("Events with a usable\ninterval")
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
    macros.update(heavyRainCheck(insects, intervals, config))
    common.writeMacros(NAME, macros)


if __name__ == "__main__":
    main()
