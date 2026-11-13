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


def selectInsects(insects, sample, minBlur=None):
    """
    Boolean mask of the insects of a sample.

    Parameters
    ----------
    insects : pandas.DataFrame
        Level 3 insects.
    sample : str
        ``all``, ``level3`` (at least ``minFramesLevel3`` frames, any blur) or
        ``sharp`` (level3 and sharp; FWL and biomass are meaningful only for these).
    minBlur : float, optional
        Keep only insects with ``blur_median >= minBlur`` (in addition to the
        sample). None or 0 keeps all.

    Returns
    -------
    pandas.Series of bool
    """
    if sample == "all":
        mask = pd.Series(True, index=insects.index)
    elif sample == "level3":
        mask = insects["enough_frames"].astype(bool)
    elif sample == "sharp":
        mask = insects["enough_frames"].astype(bool) & insects["sharp"].astype(bool)
    else:
        raise ValueError(f"unknown sample {sample}")
    if minBlur:
        mask = mask & (insects["blur_median"] >= minBlur)
    return mask


def intervalCounts(
    insects, intervals, sample="level3", by=None, bins=None, when="all", minBlur=None
):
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
    minBlur : float, optional
        See `selectInsects`.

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
    sel = insects[selectInsects(insects, sample, minBlur)]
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


def intervalSums(insects, intervals, column, sample="sharp", when="all"):
    """
    Sum of an insect property (e.g. ``biomass_mg``) per usable interval.

    Parameters
    ----------
    insects, intervals : pandas.DataFrame
        From `loadSeason`.
    column : str
        Insect column; NaN values count as 0.
    sample, when : str, optional
        See `intervalCounts`.

    Returns
    -------
    pandas.DataFrame
        Index as `intervalCounts`; one column named ``column``.
    """
    keep = intervals["usable"].astype(bool)
    if when == "day":
        keep &= intervals["daylight"].astype(bool)
    elif when == "night":
        keep &= ~intervals["daylight"].astype(bool)
    elif when != "all":
        raise ValueError(f"unknown when {when}")
    sel = insects[selectInsects(insects, sample)]
    sums = sel.groupby("interval_start")[column].sum().to_frame(column)
    sums = sums.reindex(intervals.index[keep], fill_value=0.0)
    sums.index.name = "interval"
    return sums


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


def dailyTable(counts, intervals, minCoverage=None, config=None, when="all"):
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
    when : str, optional
        ``all``, ``day`` or ``night``: the selection used for ``counts``. With
        ``day`` or ``night`` the ``coverage`` is the usable fraction of the day's
        daylight (night) intervals instead of the 144 intervals of the day, so that
        ``minCoverage`` means the same for every selection.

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
    total = pd.Timedelta("1D") / INTERVAL
    if when == "all":
        coverage = nUsable / total
    elif when in ("day", "night"):
        light = intervals["daylight"].astype(bool)
        inSelection = light if when == "day" else ~light
        nSelection = inSelection.groupby(intervals.index.normalize()).sum()
        coverage = nUsable / nSelection.reindex(nUsable.index)
    else:
        raise ValueError(f"unknown when {when}")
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


def spearman(x, y):
    """
    Spearman rank correlation of the pairs without missing values.

    Parameters
    ----------
    x, y : array-like
        Same length.

    Returns
    -------
    rho, p : float
        Coefficient and two-sided p value (NaN for fewer than 3 pairs).
    n : int
        Number of pairs used.
    """
    from scipy import stats

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, np.nan, int(ok.sum())
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p), int(ok.sum())


def binnedMedian(x, y, nBins=8, minCount=10):
    """
    Median and interquartile range of y in classes of x with equal numbers of pairs.

    Parameters
    ----------
    x, y : array-like
        Same length; pairs with a missing value are dropped.
    nBins : int, optional
        Number of quantile classes of x (fewer if x has many equal values).
    minCount : int, optional
        Classes with fewer pairs are dropped.

    Returns
    -------
    pandas.DataFrame
        Per class: ``x`` (median of x), ``x_lo``, ``x_hi`` (class edges), ``n``,
        ``q25``, ``median``, ``q75`` of y.
    """
    df = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)})
    df = df.dropna()
    if len(df) == 0:
        return pd.DataFrame(columns=["x", "x_lo", "x_hi", "n", "q25", "median", "q75"])
    cls = pd.qcut(df["x"], nBins, duplicates="drop")
    g = df.groupby(cls, observed=True)
    out = pd.DataFrame(
        {
            "x": g["x"].median(),
            "x_lo": g["x"].min(),
            "x_hi": g["x"].max(),
            "n": g.size(),
            "q25": g["y"].quantile(0.25),
            "median": g["y"].median(),
            "q75": g["y"].quantile(0.75),
        }
    )
    return out[out["n"] >= minCount].reset_index(drop=True)


def relativeToBaseline(composite, column, baselineLagsMin, minBaseline=3):
    """
    Express a rain composite relative to the pre-onset baseline of each event.

    Parameters
    ----------
    composite : pandas.DataFrame
        `rainComposite`.
    column : str
        Count column.
    baselineLagsMin : sequence of int
        Lags [min] that form the baseline (before the onset).
    minBaseline : int, optional
        Events with fewer usable baseline intervals are dropped.

    Returns
    -------
    pandas.DataFrame
        The composite with ``baseline`` (mean rate in the baseline lags) and
        ``relative`` (rate / baseline); events with fewer than ``minBaseline``
        usable baseline intervals or a baseline of 0 are dropped.
    """
    base = composite[composite["lag_min"].isin(baselineLagsMin)]
    grp = base.groupby("event")[column]
    baseline = grp.mean()[grp.count() >= minBaseline]
    baseline = baseline[baseline > 0]
    out = composite[composite["event"].isin(baseline.index)].copy()
    out["baseline"] = out["event"].map(baseline)
    out["relative"] = out[column] / out["baseline"]
    return out


def dailyCoverage(intervals):
    """
    Daily (UTC) data coverage and rain share.

    Parameters
    ----------
    intervals : pandas.DataFrame
        `loadSeason`.

    Returns
    -------
    pandas.DataFrame
        Index ``date``: ``usable`` (fraction of the 144 intervals with both cameras
        observed), ``rain_flag`` (fraction of the intervals flagged as rain by the
        VISSS, see `visssinsects.rain`) and ``gauge_rain`` (fraction with gauge rain).
    """
    day = intervals.index.normalize()
    perDay = 144
    out = pd.DataFrame(
        {
            "usable": intervals["usable"].astype(float).groupby(day).sum() / perDay,
            "rain_flag": (intervals["rain"] == 1).groupby(day).sum() / perDay,
            "gauge_rain": (intervals["precipitation_duration_s"] > 0).groupby(day).sum()
            / perDay,
        }
    )
    out.index.name = "date"
    return out


def gapStatistics(intervals):
    """
    Share of intervals that are not usable (data gaps) in rain and without rain.

    Parameters
    ----------
    intervals : pandas.DataFrame
        `loadSeason`.

    Returns
    -------
    pandas.DataFrame
        Rows ``gauge_rain`` and ``gauge_dry`` (intervals with / without rain in the
        crane gauge; intervals without gauge data are left out): ``n`` intervals,
        ``n_gap`` not usable, ``gap_fraction``, ``gap_share`` (share of all gap
        intervals with a gauge value that fall in this row).
    """
    known = intervals["precipitation_duration_s"].notna()
    wet = intervals["precipitation_duration_s"] > 0
    gap = ~intervals["usable"].astype(bool)
    rows = {}
    for name, sel in (("gauge_rain", known & wet), ("gauge_dry", known & ~wet)):
        rows[name] = {"n": int(sel.sum()), "n_gap": int((sel & gap).sum())}
    out = pd.DataFrame(rows).T
    out["gap_fraction"] = out["n_gap"] / out["n"]
    out["gap_share"] = out["n_gap"] / out["n_gap"].sum()
    return out
