"""Shared helpers of the paper figure scripts: arguments, data, style, output."""

import argparse
import os
import pickle
import re
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from visssinsects import analysis, ancillary, config as cfgModule  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "overleaf" / "figs"
NUMDIR = ROOT / "figures" / "numbers"

# Okabe-Ito colour-blind safe palette
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
VERMILLION, SKY, PURPLE, YELLOW = "#D55E00", "#56B4E9", "#CC79A7", "#F0E442"
GREY = "#7f7f7f"
CYCLE = [BLUE, VERMILLION, GREEN, ORANGE, PURPLE, SKY]

# page widths [in]
WIDTH = 7.2


def setStyle():
    """Set the matplotlib style of all figures."""
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=CYCLE),
            "lines.linewidth": 1.2,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def parseArgs(description=None):
    """
    Command line: settings file and optional season cache.

    Returns
    -------
    argparse.Namespace
        ``config`` (settings file) and ``cache`` (pickle of `analysis.loadSeason`,
        written if missing; None to always call `analysis.loadSeason`).
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", help="settings file, e.g. config/auwald_insects.yaml")
    parser.add_argument(
        "--cache", default=None, help="pickle with the loadSeason result (speed-up)"
    )
    return parser.parse_args()


def loadData(args):
    """
    Settings, insects and intervals of the season.

    Parameters
    ----------
    args : argparse.Namespace
        From `parseArgs`.

    Returns
    -------
    config : addict.Dict
    insects, intervals : pandas.DataFrame
        `analysis.loadSeason`.
    """
    config = cfgModule.readSettings(args.config)
    if args.cache and os.path.isfile(args.cache):
        with open(args.cache, "rb") as f:
            insects, intervals = pickle.load(f)
    else:
        insects, intervals = analysis.loadSeason(config)
        if args.cache:
            with open(args.cache, "wb") as f:
                pickle.dump((insects, intervals), f)
    insects = analysis.addSampleFlags(insects, config)
    setStyle()
    return config, insects, intervals


def saveFigure(fig, name):
    """Save a figure as PDF and PNG (300 dpi) in overleaf/figs."""
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIGDIR / name}.pdf/.png")


def fmt(value, digits=0):
    """Number as text for a macro (thousands separated by a thin space)."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, (int, np.integer)) or digits == 0:
        return f"{int(round(value)):,}".replace(",", "\\,")
    return f"{value:.{digits}f}"


def fmtP(p):
    """p value as LaTeX text."""
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.3f}$" if p < 0.1 else f"${p:.2f}$"


def writeMacros(name, macros):
    """
    Write the numbers quoted in the text as LaTeX macros.

    Parameters
    ----------
    name : str
        Figure name; the file is ``figures/numbers/<name>.tex``.
    macros : dict
        Macro name (letters only, LaTeX does not allow digits) -> text.
    """
    NUMDIR.mkdir(parents=True, exist_ok=True)
    lines = [f"% numbers of figures/{name}.py, do not edit"]
    for key, val in macros.items():
        if not re.fullmatch(r"[A-Za-z]+", key):
            raise ValueError(f"macro name {key} must consist of letters only")
        lines.append(f"\\newcommand{{\\{key}}}{{{val}}}")
    (NUMDIR / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {NUMDIR / name}.tex ({len(macros)} macros)")


def panelLabel(ax, text, x=-0.02, y=1.04):
    """Bold panel letter above the upper left corner of an axes."""
    ax.text(
        x, y, text, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom"
    )


def sunWindowSolarHours(config, intervals):
    """
    Sunrise and sunset in local mean solar hours for every day of the intervals.

    Returns
    -------
    pandas.DataFrame
        Index: solar date; columns ``sunrise``, ``sunset`` [h].
    """
    days = pd.DatetimeIndex(intervals.index.normalize().unique())
    sun = ancillary.readSolarTimes(config).reindex(days)
    out = pd.DataFrame(index=days)
    for col in ("sunrise", "sunset"):
        solar = ancillary.localSolarTime(sun[col].dt.tz_localize(None))
        out[col] = solar.dt.hour + solar.dt.minute / 60
    return out


def shadeNight(ax, window):
    """
    Shade the night in an axes with solar hour on x.

    Dark grey: night on every day (before the earliest sunrise, after the latest
    sunset); light grey: night on some days (range of sunrise and sunset over the
    season). This is a band, not an average.
    """
    rise, sets = window["sunrise"], window["sunset"]
    kw = dict(color="0.2", lw=0, zorder=0)
    ax.axvspan(0, rise.min(), alpha=0.18, **kw)
    ax.axvspan(rise.min(), rise.max(), alpha=0.07, **kw)
    ax.axvspan(sets.min(), sets.max(), alpha=0.07, **kw)
    ax.axvspan(sets.max(), 24, alpha=0.18, **kw)


def seasonMonths(ax):
    """Month ticks on a date axis."""
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def plainLogTicks(ax, which="both"):
    """Label log axes with plain numbers (1, 10, 100; 2, 5 on the minor ticks)."""
    from matplotlib.ticker import FuncFormatter, LogLocator

    fmtr = FuncFormatter(lambda v, _: f"{v:g}")
    for axis, on in (
        (ax.xaxis, which in ("x", "both")),
        (ax.yaxis, which in ("y", "both")),
    ):
        if on:
            axis.set_major_formatter(fmtr)
            axis.set_minor_locator(LogLocator(subs=(2, 5), numticks=20))
            axis.set_minor_formatter(fmtr)


def oneToOne(ax):
    """
    Dashed 1:1 line on a log-log panel whose axes have the same unit.

    Both axes get the same limits (the union of the current ones), so that the
    offset from the line is the ratio of the two quantities.
    """
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], ls="--", color=GREY, lw=0.8, zorder=1, label="1:1")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    if hi / lo > 300:  # minor tick labels would overlap
        from matplotlib.ticker import NullFormatter

        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
