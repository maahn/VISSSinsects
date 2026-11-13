"""
Season analysis of the level 3 insects.

All statistics are normalised by the time the instrument observed: an interval is
usable if both cameras observed it (``leader_observed`` and ``follower_observed``),
because an insect counts once whichever camera saw it and the observation volume is
that of both cameras. Intervals without video are a data gap; they cluster in rain
(poor cellular connection, large rain files), so rain statistics use the crane gauge
and keep the gaps as missing values.

Times are UTC (time-zone naive) unless the name says otherwise; the diel cycle uses
local mean solar time (`visssinsects.ancillary.localSolarTime`).

Parameters are in ``config.insects.analysis``.
"""

import numpy as np
import pandas as pd

from . import ancillary, level3

INTERVAL = pd.Timedelta("10min")


def loadSeason(config, days=None):
    """
    Level 3 insects and intervals of the season with weather and solar time.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    days : iterable of str, optional
        Days (YYYYMMDD), default the whole period.

    Returns
    -------
    pandas.DataFrame
        Insects (`level3.processDay`).
    pandas.DataFrame
        Intervals (index ``interval``, start of the 10-min interval) with the level 3
        interval table, ``usable`` (both cameras observed), the crane weather of the
        interval, ``solar_time`` (local mean solar time of the interval centre),
        ``solar_hour`` (decimal hour), ``solar_date`` and ``daylight`` (between
        sunrise and sunset).
    """
    insects, intervals = level3.readSeason(config, days)
    intervals = intervals.sort_index()
    intervals["usable"] = intervals["leader_observed"].astype(bool) & intervals[
        "follower_observed"
    ].astype(bool)
    weather = ancillary.readWeather(config)
    weather.index = weather.index.tz_localize(None)
    weather = weather[~weather.index.duplicated()]
    intervals = intervals.join(weather.reindex(intervals.index))
    centre = intervals.index + INTERVAL / 2
    solar = ancillary.localSolarTime(centre)
    intervals["solar_time"] = solar
    intervals["solar_hour"] = (
        solar.hour + solar.minute / 60 + solar.second / 3600
    ).values
    intervals["solar_date"] = solar.normalize()
    sun = ancillary.readSolarTimes(config)
    sun = sun.reindex(centre.normalize())
    rise = sun["sunrise"].dt.tz_localize(None).values
    sets = sun["sunset"].dt.tz_localize(None).values
    intervals["daylight"] = (centre.values >= rise) & (centre.values < sets)
    return insects, intervals


def selectInsects(insects, sample):
    """
    Boolean mask of the insects of a sample.

    Parameters
    ----------
    insects : pandas.DataFrame
        Level 3 insects.
    sample : str
        ``all``, ``level3`` (at least ``minFramesLevel3`` frames, any blur) or
        ``sharp`` (level3 and sharp; FWL and biomass are meaningful only for these).

    Returns
    -------
    pandas.Series of bool
    """
    if sample == "all":
        return pd.Series(True, index=insects.index)
    mask = insects["enough_frames"].astype(bool)
    if sample == "level3":
        return mask
    if sample == "sharp":
        return mask & insects["sharp"].astype(bool)
    raise ValueError(f"unknown sample {sample}")


def intervalCounts(insects, intervals, sample="level3", by=None, bins=None, when="all"):
    """
    Number of insects per usable interval, optionally per class.

    Parameters
    ----------
    insects, intervals : pandas.DataFrame
        From `loadSeason`.
    sample : str, optional
        See `selectInsects`.
    by : str, optional
        Insect column to classify by (e.g. ``biomass_mg``).
    bins : sequence of float, optional
        Class edges for ``by`` (left-closed). Insects outside the bins or without a
        value are dropped.
    when : str, optional
        ``all``, ``day`` (between sunrise and sunset) or ``night``. Night counts are
        dominated by insects attracted by the VISSS backlight (and counted several
        times while they circle it), so rates that describe the natural activity
        use ``day``.

    Returns
    -------
    pandas.DataFrame
        Index: the usable intervals (of the day or night); one column ``n`` or one
        column per class (``pandas.Interval``).
    """
    keep = intervals["usable"].astype(bool)
    if when == "day":
        keep &= intervals["daylight"].astype(bool)
    elif when == "night":
        keep &= ~intervals["daylight"].astype(bool)
    elif when != "all":
        raise ValueError(f"unknown when {when}")
    usable = intervals.index[keep]
    sel = insects[selectInsects(insects, sample)]
    if by is None:
        counts = sel.groupby("interval_start").size().to_frame("n")
    else:
        classes = pd.cut(sel[by], bins, right=False)
        counts = (
            sel.groupby(["interval_start", classes], observed=False)
            .size()
            .unstack(fill_value=0)
        )
    counts = counts.reindex(usable, fill_value=0)
    counts.index.name = "interval"
    return counts


def dielCycle(counts, intervals, binHours=1):
    """
    Mean diel cycle of the insect rate in local mean solar time.

    The rate of every (solar day, hour bin) is the mean over its usable intervals;
    the cycle is the mean over the days with its standard error, so that days with
    few usable intervals do not get more weight and the SE reflects the
    day-to-day variability.

    Parameters
    ----------
    counts : pandas.DataFrame
        `intervalCounts`.
    intervals : pandas.DataFrame
        `loadSeason`.
    binHours : float, optional
        Width of the time bins [h].

    Returns
    -------
    pandas.DataFrame
        Columns ``hour`` (start of the bin), ``class`` (count column), ``mean``,
        ``se`` [insects per hour], ``n_days``.
    """
    meta = intervals.loc[counts.index]
    hourBin = np.floor(meta["solar_hour"].values / binHours) * binHours
    perHour = counts * (pd.Timedelta("1h") / INTERVAL)
    perHour["hour"] = hourBin
    perHour["day"] = meta["solar_date"].values
    daily = perHour.groupby(["day", "hour"]).mean()
    out = []
    for col in counts.columns:
        g = daily[col].groupby(level="hour")
        out.append(
            pd.DataFrame(
                {
                    "hour": g.mean().index,
                    "class": col,
                    "mean": g.mean().values,
                    "se": g.sem().values,
                    "n_days": g.count().values,
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def periodTotals(counts, intervals, starts, ends):
    """
    Insects of time periods (e.g. Malaise samples), normalised by observed time.

    Parameters
    ----------
    counts : pandas.DataFrame
        `intervalCounts`.
    intervals : pandas.DataFrame
        `loadSeason`.
    starts, ends : sequence of datetime
        Periods [start, end) in UTC; intervals count if they start inside.

    Returns
    -------
    pandas.DataFrame
        One row per period: ``observed_h``, ``coverage`` (observed / period
        length), the counts of every column and ``{column}_per_h``.
    """
    starts = pd.DatetimeIndex(pd.to_datetime(starts))
    ends = pd.DatetimeIndex(pd.to_datetime(ends))
    if starts.tz is not None:
        starts, ends = starts.tz_localize(None), ends.tz_localize(None)
    rows = []
    for start, end in zip(starts, ends):
        sub = counts[(counts.index >= start) & (counts.index < end)]
        observed = len(sub) * INTERVAL / pd.Timedelta("1h")
        row = {
            "start": start,
            "end": end,
            "observed_h": observed,
            "coverage": observed / ((end - start) / pd.Timedelta("1h")),
        }
        for col in counts.columns:
            row[col] = sub[col].sum()
            row[f"{col}_per_h"] = sub[col].sum() / observed if observed else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def dailyTable(counts, intervals, minCoverage=None, config=None):
    """
    Daily (UTC) insect rates and weather.

    Parameters
    ----------
    counts : pandas.DataFrame
        `intervalCounts`.
    intervals : pandas.DataFrame
        `loadSeason` (weather columns of all intervals, observed or not).
    minCoverage : float, optional
        Days with a smaller observed fraction get NaN rates; default
        ``config.insects.analysis.minDailyCoverage``.

    Returns
    -------
    pandas.DataFrame
        Index ``date``: ``coverage``, ``{column}_per_h`` and the daily weather
        ``T_min``, ``T_max``, ``T_mean`` [°C], ``precipitation_mm``,
        ``precipitation_h``, ``wind_mean`` [m/s], ``rh_mean`` [%].
    """
    if minCoverage is None:
        minCoverage = config.insects.analysis.minDailyCoverage
    day = counts.index.normalize()
    perDay = counts.groupby(day).sum()
    nUsable = counts.groupby(day).size()
    coverage = nUsable / (pd.Timedelta("1D") / INTERVAL)
    out = pd.DataFrame({"coverage": coverage})
    for col in counts.columns:
        rate = perDay[col] / (nUsable * INTERVAL / pd.Timedelta("1h"))
        out[f"{col}_per_h"] = rate.where(coverage >= minCoverage)
    w = intervals.groupby(intervals.index.normalize())
    out = out.join(
        pd.DataFrame(
            {
                "T_min": w["temperature_degC"].min(),
                "T_max": w["temperature_degC"].max(),
                "T_mean": w["temperature_degC"].mean(),
                "precipitation_mm": w["precipitation_mm"].sum(min_count=1),
                "precipitation_h": w["precipitation_duration_s"].sum(min_count=1)
                / 3600,
                "wind_mean": w["wind_speed_ms"].mean(),
                "rh_mean": w["relative_humidity_percent"].mean(),
            }
        ),
        how="left",
    )
    out.index.name = "date"
    return out


def rainEvents(intervals, config):
    """
    Rain events from the crane gauge.

    An event is a run of intervals with gauge rain (duration > 0) in which dry
    gaps are at most ``maxGapMin`` long. Only events preceded by at least
    ``minDryBeforeMin`` without rain are kept, so that the time before the onset is
    a dry reference. The class (light / moderate / heavy) follows the peak 10-min
    rain rate with the AMS limits ``rateClasses`` [mm/h].

    Parameters
    ----------
    intervals : pandas.DataFrame
        `loadSeason`.
    config : addict.Dict
        Settings; uses ``config.insects.analysis.rainEvents``.

    Returns
    -------
    pandas.DataFrame
        One row per event: ``onset``, ``end`` (start of the last rain interval),
        ``duration_min``, ``total_mm``, ``peak_rate_mmh``, ``class``,
        ``observed_fraction`` (usable intervals during the event).
    """
    settings = config.insects.analysis.rainEvents
    duration = intervals["precipitation_duration_s"]
    wet = (duration > 0).values
    times = intervals.index
    events, start, last = [], None, None
    for t, isWet in zip(times, wet):
        if not isWet:
            continue
        if (
            start is not None
            and t - last <= pd.Timedelta(minutes=settings.maxGapMin) + INTERVAL
        ):
            last = t
            continue
        if start is not None:
            events.append((start, last))
        start, last = t, t
    if start is not None:
        events.append((start, last))
    rows = []
    known = duration.notna()
    for onset, end in events:
        before = intervals.loc[
            onset - pd.Timedelta(minutes=settings.minDryBeforeMin) : onset - INTERVAL
        ]
        expected = settings.minDryBeforeMin // 10
        if len(before) < expected or not known.loc[before.index].all():
            continue
        if (before["precipitation_duration_s"] > 0).any():
            continue
        sub = intervals.loc[onset:end]
        peak = sub["precipitation_mm"].max() * 6
        rows.append(
            {
                "onset": onset,
                "end": end,
                "duration_min": (end - onset + INTERVAL) / pd.Timedelta("1min"),
                "total_mm": sub["precipitation_mm"].sum(),
                "peak_rate_mmh": peak,
                "class": _rainClass(peak, settings.rateClasses),
                "observed_fraction": sub["usable"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _rainClass(rate, limits):
    light, heavy = limits
    if rate < light:
        return "light"
    if rate < heavy:
        return "moderate"
    return "heavy"


def rainComposite(counts, intervals, events, lagsMin):
    """
    Insect rate relative to the onset of rain events.

    Parameters
    ----------
    counts : pandas.DataFrame
        `intervalCounts` (usable intervals only; others are missing).
    intervals : pandas.DataFrame
        `loadSeason`.
    events : pandas.DataFrame
        `rainEvents`.
    lagsMin : sequence of int
        Lags relative to the onset [min], multiples of 10.

    Returns
    -------
    pandas.DataFrame
        Long table: ``event`` (row of ``events``), ``class``, ``lag_min``,
        ``raining`` (gauge rain in that interval) and the count columns per hour
        (NaN if the interval was not usable).
    """
    rows = []
    perHour = counts * (pd.Timedelta("1h") / INTERVAL)
    for i, ev in events.iterrows():
        for lag in lagsMin:
            t = ev["onset"] + pd.Timedelta(minutes=lag)
            row = {"event": i, "class": ev["class"], "lag_min": lag}
            row["raining"] = (
                bool(intervals["precipitation_duration_s"].get(t, np.nan) > 0)
                if t in intervals.index
                else np.nan
            )
            values = perHour.loc[t] if t in perHour.index else None
            for col in counts.columns:
                row[col] = values[col] if values is not None else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
