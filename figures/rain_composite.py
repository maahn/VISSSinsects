"""Daytime rain events: insect rate relative to the pre-onset baseline."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
from visssinsects import analysis

NAME = "rain_composite"
CLASSES = ["light", "moderate", "heavy"]
COLORS = {"light": common.SKY, "moderate": common.ORANGE, "heavy": common.VERMILLION}


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    cfg = config.insects.analysis.figures.rainComposite
    lags = np.arange(cfg.lagsMin[0], cfg.lagsMin[1] + 1, 10)
    baseline = list(np.arange(cfg.baselineLagsMin[0], cfg.baselineLagsMin[1] + 1, 10))

    events = analysis.rainEvents(intervals, config)
    # daytime events: the onset interval lies between sunrise and sunset
    day = intervals["daylight"].astype(bool).reindex(events["onset"]).values
    daytime = events[day].copy()
    counts = analysis.intervalCounts(
        insects, intervals, config.insects.analysis.sample, when="day"
    )
    comp = analysis.rainComposite(counts, intervals, daytime, lags)
    rel = analysis.relativeToBaseline(comp, "n", baseline, cfg.minBaselineIntervals)
    used = daytime.loc[rel["event"].unique()]

    fig, axes = plt.subplots(
        3, 1, figsize=(common.WIDTH, 7.2), sharex=True, constrained_layout=True
    )
    macros = {
        "rainNEventsAll": common.fmt(len(events)),
        "rainNEventsDay": common.fmt(len(daytime)),
        "rainNEventsUsed": common.fmt(len(used)),
    }
    for cls in CLASSES:
        sub = rel[rel["class"] == cls]
        nEv = daytime[daytime["class"] == cls]
        short = cls.capitalize()
        macros[f"rainNEvents{short}"] = common.fmt(len(nEv))
        macros[f"rainNUsed{short}"] = common.fmt((used["class"] == cls).sum())
        macros[f"rainMedianDuration{short}"] = common.fmt(nEv["duration_min"].median())
        macros[f"rainMedianPeak{short}"] = common.fmt(nEv["peak_rate_mmh"].median(), 1)
        macros[f"rainObservedFraction{short}"] = common.fmt(
            nEv["observed_fraction"].mean() * 100
        )
        g = sub.groupby("lag_min")
        n = g["relative"].count()
        mean = g["relative"].mean()
        se = g["relative"].sem()
        show = n[n >= cfg.minEvents].index
        col = COLORS[cls]
        label = f"{cls} (n = {len(nEv)})"
        axes[0].plot(show, mean[show], "o-", ms=3, color=col, label=label, zorder=3)
        axes[0].fill_between(
            show,
            (mean - se)[show],
            (mean + se)[show],
            color=col,
            alpha=0.25,
            lw=0,
            zorder=2,
        )
        axes[1].plot(n.index, n.values, "o-", ms=3, color=col, label=cls)
        frac = g["raining"].apply(lambda v: v.dropna().astype(float).mean())
        axes[2].plot(frac.index, frac.values * 100, "o-", ms=3, color=col, label=cls)
        for lag, word in ((60, "Sixty"), (120, "OneTwenty")):
            if lag in mean.index:
                macros[f"rainRel{short}Lag{word}"] = common.fmt(mean[lag], 2)
                macros[f"rainRel{short}N{word}"] = common.fmt(n[lag])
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
    axes[0].set_ylabel("Insect rate / pre-onset baseline")
    ymax = 5
    axes[0].set_ylim(0, ymax)
    off = []
    for cls in CLASSES:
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
    axes[0].legend(
        title="Daytime events:",
        loc="lower left",
        bbox_to_anchor=(0.08, 1.0),
        ncol=3,
        title_fontsize=7,
    )
    axes[1].set_ylabel("Events with a usable\ninterval")
    axes[1].set_ylim(0, None)
    axes[2].set_ylabel("Intervals with gauge\nrain (%)")
    axes[2].set_ylim(0, 100)
    axes[2].set_xlabel("Time relative to rain onset (min)")
    for ax, letter in zip(axes, "abc"):
        common.panelLabel(ax, letter)
    common.saveFigure(fig, NAME)

    macros["rainBaselineStart"] = common.fmt(-cfg.baselineLagsMin[0])
    macros["rainBaselineEnd"] = common.fmt(-cfg.baselineLagsMin[1])
    macros["rainMedianDurationAll"] = common.fmt(daytime["duration_min"].median())
    macros["rainObservedFractionAll"] = common.fmt(
        daytime["observed_fraction"].mean() * 100
    )
    common.writeMacros(NAME, macros)
    print(
        daytime.groupby("class")[["duration_min", "peak_rate_mmh", "observed_fraction"]]
        .describe()
        .T.to_string()
    )
    print(
        rel.groupby(["class", "lag_min"])["relative"]
        .agg(["count", "mean", "sem", "median"])
        .to_string()
    )


if __name__ == "__main__":
    main()
