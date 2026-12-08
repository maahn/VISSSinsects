"""Size-resolved diel cycle (analysis sample): biomass and body length classes."""

import matplotlib.pyplot as plt
import numpy as np

import common
from visssinsects import analysis

NAME = "diel_size"


def classLabel(interval, unit, last):
    """Legend text of a class; the last one is open-ended."""
    if interval.right == last:
        return f"$\\geq$ {interval.left:g} {unit}"
    return f"{interval.left:g}-{interval.right:g} {unit}"


def main():
    args = common.parseArgs(__doc__)
    config, insects, intervals = common.loadData(args)
    fig_cfg = config.insects.analysis.figures.dielSize
    binH = fig_cfg.binHours
    window = common.sunWindowSolarHours(config, intervals)

    panels = [
        ("biomass_mg", fig_cfg.biomassBinsMg, "mg", "Dry mass class"),
        ("body_length", fig_cfg.bodyLengthBinsMm, "mm", "Body length class"),
    ]
    fig, axes = plt.subplots(
        2, 1, figsize=(common.WIDTH, 6.4), sharex=True, constrained_layout=True
    )
    macros = {}
    cmap = plt.get_cmap("viridis")
    for k, (ax, (col, bins, unit, title)) in enumerate(zip(axes, panels)):
        counts = analysis.intervalCounts(
            insects, intervals, config.insects.analysis.sample, by=col, bins=bins
        )
        cycle = analysis.dielCycle(
            counts, intervals, binH, config.insects.analysis.bootstrap
        )
        nPer = counts.sum()
        small = nPer[nPer < fig_cfg.minClassInsects]
        if len(small):
            print(f"WARNING classes with < {fig_cfg.minClassInsects} insects: {small}")
        classes = list(counts.columns)
        for i, cls in enumerate(classes):
            d = cycle[cycle["class"] == cls]
            norm = d["mean"].mean()  # the class's own 24 h mean
            x = d["hour"] + binH / 2
            color = cmap(0.0 + 0.9 * i / max(len(classes) - 1, 1))
            label = f"{classLabel(cls, unit, bins[-1])} (n = {int(nPer[cls]):,})"
            ax.plot(x, d["mean"] / norm, "o-", ms=3, color=color, label=label, zorder=3)
            ax.fill_between(
                x,
                d["relLo"],
                d["relHi"],
                color=color,
                alpha=0.18,
                lw=0,
                zorder=2,
            )
            peak = d.loc[d["mean"].idxmax()]
            short = "Biomass" if col == "biomass_mg" else "Length"
            macros[f"dielSize{short}Class{chr(65 + i)}N"] = common.fmt(nPer[cls])
            macros[f"dielSize{short}Class{chr(65 + i)}PeakHour"] = common.fmt(
                peak["hour"] + binH / 2, 0
            )
            macros[f"dielSize{short}Class{chr(65 + i)}PeakRatio"] = common.fmt(
                peak["mean"] / norm, 1
            )
        ax.axhline(1, color="0.5", lw=0.6)
        common.shadeNight(ax, window)
        ax.axvline(12, color="0.5", lw=0.6, ls=":")
        ax.set_ylabel("Insect rate / own 24 h mean")
        ax.set_xlim(0, 24)
        ax.set_ylim(0, None)
        ax.legend(title=title, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.0))
        common.panelLabel(ax, "ab"[k])
    axes[1].set_xlabel("Local mean solar time (h)")
    axes[1].set_xticks(range(0, 25, 3))
    common.saveFigure(fig, NAME)

    sharp = insects[analysis.selectInsects(insects, config.insects.analysis.sample)]
    macros["dielSizeNBiomass"] = common.fmt(sharp["biomass_mg"].notna().sum())
    macros["dielSizeNLength"] = common.fmt(
        (sharp["body_length"] < fig_cfg.bodyLengthBinsMm[-1]).sum()
    )
    macros["dielSizeLengthDropped"] = common.fmt(
        (sharp["body_length"] >= fig_cfg.bodyLengthBinsMm[-1]).sum()
    )
    macros["dielSizeBinHours"] = common.fmt(binH)
    common.writeMacros(NAME, macros)


if __name__ == "__main__":
    main()
