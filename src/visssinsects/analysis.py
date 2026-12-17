"""
Season analysis of the level 3 insects.

All statistics are normalised by the time the instrument observed: an interval is
usable if both cameras observed it (``leader_observed`` and ``follower_observed``),
because an insect counts once whichever camera saw it and the observation volume is
that of both cameras. Rain statistics use the crane gauge.

Times are UTC (time-zone naive) unless the name says otherwise; the diel cycle uses
local mean solar time (`visssinsects.ancillary.localSolarTime`).

Parameters are in ``config.insects.analysis``.
"""

import numpy as np
import pandas as pd

from . import ancillary, level3, paths, rain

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
        interval table, ``observed`` (both cameras observed), ``dense_rain`` (at least
        ``config.insects.rain.denseDrops`` drops in a camera: raindrops are linked into
        long tracks that match by chance), ``excluded`` (in
        ``config.insects.analysis.excludePeriods``), ``usable`` (observed, not dense
        rain and not excluded),
        the crane weather of the
        interval, ``solar_time`` (local mean solar time of the interval centre),
        ``solar_hour`` (decimal hour), ``solar_date`` and ``daylight`` (between
        sunrise and sunset).
    """
    insects, intervals = level3.readSeason(config, days)
    intervals = addUsableFlags(completeIntervals(intervals), config)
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
    insects = addSampleFlags(insects, config)
    return insects, intervals


def completeIntervals(intervals):
    """
    All 10-min intervals from the first to the last one recorded by a camera.

    Days without a level 3 file (no recording at all) have no rows in the level 3
    interval table; they are added as not observed, so that the gaps count as
    unusable time and get the weather. Intervals before the first and after the last
    recording (installation and removal day) are dropped.

    Parameters
    ----------
    intervals : pandas.DataFrame
        Level 3 interval table (index ``interval``) with ``{role}_observed``.

    Returns
    -------
    pandas.DataFrame
        Sorted table on the complete 10-min grid; added rows have status
        ``missing``, ``{role}_observed`` False and ``n_insects`` 0.
    """
    intervals = intervals.sort_index()
    observed = intervals["leader_observed"].astype(bool) | intervals[
        "follower_observed"
    ].astype(bool)
    if not observed.any():
        return intervals
    full = pd.date_range(
        intervals.index[observed][0], intervals.index[observed][-1], freq=INTERVAL
    )
    added = ~full.isin(intervals.index)
    out = intervals.reindex(full)
    out.index.name = intervals.index.name
    for role in ("leader", "follower"):
        out.loc[added, f"{role}_status"] = "missing"
        out[f"{role}_observed"] = out[f"{role}_observed"].fillna(False).astype(bool)
    if "n_insects" in out:
        out["n_insects"] = out["n_insects"].fillna(0).astype(int)
    return out


def addUsableFlags(intervals, config):
    """
    Add the usability of the intervals.

    Parameters
    ----------
    intervals : pandas.DataFrame
        Level 3 interval table (index ``interval``) with ``{role}_observed`` and
        ``{role}_n_drops``.
    config : addict.Dict
        Settings.

    Returns
    -------
    pandas.DataFrame
        Copy with ``observed`` (both cameras observed), ``dense_rain`` (at least
        ``config.insects.rain.denseDrops`` drops in a camera: raindrops are linked
        into long tracks that match by chance), ``excluded`` (in
        ``config.insects.analysis.excludePeriods``) and ``usable`` (observed, not
        dense rain and not excluded).
    """
    intervals = intervals.copy()
    intervals["observed"] = intervals["leader_observed"].astype(bool) & intervals[
        "follower_observed"
    ].astype(bool)
    drops = intervals[["leader_n_drops", "follower_n_drops"]].max(axis=1)
    intervals["dense_rain"] = drops >= config.insects.rain.denseDrops
    excluded = np.zeros(len(intervals), dtype=bool)
    for start, end in config.insects.analysis.get("excludePeriods", None) or []:
        excluded |= (intervals.index >= pd.Timestamp(start)) & (
            intervals.index < pd.Timestamp(end)
        )
    intervals["excluded"] = excluded
    intervals["usable"] = (
        intervals["observed"] & ~intervals["dense_rain"] & ~intervals["excluded"]
    )
    return intervals


def analysisSample(insects, intervals, config):
    """
    Insects used in the analyses: the configured sample in the usable intervals.

    Parameters
    ----------
    insects : pandas.DataFrame
        Level 3 insects with ``interval_start``.
    intervals : pandas.DataFrame
        Intervals with ``usable`` (`addUsableFlags`).
    config : addict.Dict
        Settings.

    Returns
    -------
    numpy.ndarray
        Boolean per insect.
    """
    if len(insects) == 0:
        return np.zeros(0, dtype=bool)
    usable = intervals.index[intervals["usable"].astype(bool)]
    inUsable = pd.DatetimeIndex(insects["interval_start"]).isin(usable)
    sample = selectInsects(
        addSampleFlags(insects, config), config.insects.analysis.sample
    )
    return np.asarray(sample) & inUsable


def addSampleFlags(insects, config):
    """
    Add ``in_volume``: the insect was seen by both cameras in the common volume.

    An insect is in the common observation volume if both cameras saw it in at
    least ``config.insects.analysis.minMatchedPairs`` matched frames. Its sampling
    volume is then defined by the geometry (`observationVolume`), whatever its blur;
    fewer shared frames are more often chance matches of two blurred objects.

    Parameters
    ----------
    insects : pandas.DataFrame
        Level 3 insects.
    config : addict.Dict
        Settings.

    Returns
    -------
    pandas.DataFrame
        Copy with the column ``in_volume``.
    """
    insects = insects.copy()
    insects["in_volume"] = (insects["camera"] == "both") & (
        insects["n_matched_pairs"] >= config.insects.analysis.minMatchedPairs
    )
    return insects


def selectInsects(insects, sample, minBlur=None):
    """
    Boolean mask of the insects of a sample.

    Parameters
    ----------
    insects : pandas.DataFrame
        Level 3 insects (with ``in_volume``, see `addSampleFlags`, for ``matched``).
    sample : str
        ``all``, ``level3`` (at least ``minFramesLevel3`` frames, any blur),
        ``sharp`` (level3 and sharp) or ``matched`` (in the common observation
        volume, see `addSampleFlags`; any blur, sized from the sharper camera).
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
    elif sample == "matched":
        mask = insects["in_volume"].astype(bool)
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


def observationVolume(insects, config):
    """
    Common observation volume of both cameras for every insect [m³].

    The volume in which an insect of its size (``Dmax_median``) is completely seen by
    both cameras (``VISSSlib.distributions.observationVolume``), with the camera
    alignment of its day (``config.rotate``).

    Parameters
    ----------
    insects : pandas.DataFrame
        Level 3 insects.
    config : addict.Dict
        Settings.

    Returns
    -------
    pandas.Series
        Volume [m³], index of ``insects``.
    """
    from VISSSlib import distributions, tools

    mmPerPx = 1e-3 / config.calibration.slope
    Dpx = insects["Dmax_median"].values / mmPerPx
    day = pd.DatetimeIndex(insects["interval_start"]).normalize()
    volume = np.full(len(insects), np.nan)
    for d in np.unique(day):
        sel = day == d
        rot, _ = tools.getPrevRotationEstimate(
            np.datetime64(pd.Timestamp(d) + pd.Timedelta("12h")),
            "transformation",
            config,
        )
        volume[sel] = distributions.observationVolume(
            Dpx[sel],
            config.frame_width,
            config.frame_height,
            rot["camera_phi"],
            rot["camera_theta"],
            rot["camera_Ofz"],
        )
    return pd.Series(volume * (mmPerPx * 1e-3) ** 3, index=insects.index)


def concentration(insects, intervals, config, when="all"):
    """
    Mean number of insects per cubic metre in the common observation volume.

    The time-averaged concentration is the sum over the insects in the volume of
    their time in the volume (matched frames / frame rate) divided by their
    observation volume, divided by the usable time.

    Parameters
    ----------
    insects, intervals : pandas.DataFrame
        From `loadSeason`.
    config : addict.Dict
        Settings.
    when : str, optional
        ``all``, ``day`` or ``night``, see `intervalCounts`.

    Returns
    -------
    float
        Insects per m³.
    """
    counts = intervalCounts(insects, intervals, "matched", when=when)
    sel = insects[selectInsects(insects, "matched")]
    sel = sel[pd.DatetimeIndex(sel["interval_start"]).isin(counts.index)]
    seconds = sel["n_matched_pairs"] / config.fps
    volume = observationVolume(sel, config)
    usable = len(counts) * INTERVAL.total_seconds()
    return float((seconds / volume).sum() / usable)


def fewPairsShare(insects, intervals, config, when="all"):
    """
    Insects matched in fewer than ``minMatchedPairs`` frames, relative to the sample.

    Parameters
    ----------
    insects, intervals : pandas.DataFrame
        From `loadSeason`.
    config : addict.Dict
        Settings.
    when : str, optional
        ``all``, ``day`` or ``night`` (see `intervalCounts`).

    Returns
    -------
    dict
        ``insects`` (number of such insects / number in the sample) and ``frames``
        (their matched frames / matched frames of the sample), in usable intervals.
    """
    ok = intervals["usable"].astype(bool)
    light = intervals["daylight"].astype(bool)
    if when == "day":
        ok = ok & light
    elif when == "night":
        ok = ok & ~light
    start = pd.DatetimeIndex(insects["interval_start"])
    x = insects[start.isin(intervals.index[ok]) & (insects["camera"] == "both")]
    pairs = x["n_matched_pairs"]
    few = pairs < config.insects.analysis.minMatchedPairs
    return {
        "insects": few.sum() / (~few).sum(),
        "frames": pairs[few].sum() / pairs[~few].sum(),
    }


def concentrationIntegrals(insects, intervals, config, starts, ends, column=None):
    """
    Time integral of the concentration by day and night for time periods.

    The integral over a part of the day (daylight or night) within a period is the
    mean over its usable intervals of the per-interval integral, times the number
    of intervals of that part, so gaps are filled with the observed mean.

    Parameters
    ----------
    insects, intervals : pandas.DataFrame
        From `loadSeason`.
    config : addict.Dict
        Settings.
    starts, ends : sequence of datetime
        Periods [start, end) in UTC; intervals count if they start inside.
    column : str, optional
        Insect column to weight with (e.g. ``biomass_mg``); None counts insects.

    Returns
    -------
    pandas.DataFrame
        One row per period: ``X_day``, ``X_night`` [s m⁻³, times the unit of
        ``column``] and ``cover_day``, ``cover_night`` (usable share).
    """
    sel = insects[selectInsects(insects, "matched")]
    sel = sel[pd.DatetimeIndex(sel["interval_start"]).isin(intervals.index)]
    weight = 1.0 if column is None else sel[column]
    contrib = sel["n_matched_pairs"] / config.fps / observationVolume(sel, config)
    perInterval = (contrib * weight).groupby(sel["interval_start"]).sum()
    starts = pd.DatetimeIndex(pd.to_datetime(starts))
    ends = pd.DatetimeIndex(pd.to_datetime(ends))
    if starts.tz is not None:
        starts, ends = starts.tz_localize(None), ends.tz_localize(None)
    usable = intervals["usable"].astype(bool).values
    light = intervals["daylight"].astype(bool).values
    rows = []
    for start, end in zip(starts, ends):
        inside = (intervals.index >= start) & (intervals.index < end)
        # intervals missing from the table (no data at all) are split between day
        # and night like the existing ones
        scale = ((end - start) / INTERVAL) / max(inside.sum(), 1)
        row = {}
        for name, part in (("day", light), ("night", ~light)):
            obs = intervals.index[inside & usable & part]
            n = (inside & part).sum() * scale
            mean = perInterval.reindex(obs).fillna(0).mean() if len(obs) else np.nan
            row[f"X_{name}"] = mean * n  # per-interval integral is s / V
            row[f"cover_{name}"] = len(obs) / n if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def trapRate(catch, integral, nBoot=2000, level=95, seed=0):
    """
    Effective sampling rate of a trap from the VISSS concentration.

    Least squares through the origin of ``catch = k * integral``, with a bootstrap
    over the periods. Insects fly actively into a trap, so ``k`` is an effective
    rate (flight activity and speed, trap size, retention), not an air flow.

    Parameters
    ----------
    catch : array_like
        Catch per period (e.g. mg).
    integral : array_like
        Time integral of the concentration per period (`concentrationIntegrals`,
        same unit as ``catch`` times s m⁻³).
    nBoot : int, optional
        Bootstrap samples.
    level : float, optional
        Confidence level [%] of the bootstrap interval.
    seed : int, optional
        Random seed.

    Returns
    -------
    dict
        ``k`` [m³ s⁻¹], ``kLo``, ``kHi`` (percentile bootstrap interval at
        ``level``), ``r2``, ``ratio`` (catch / prediction per period).
    """
    M = np.asarray(catch, float)
    X = np.asarray(integral, float)
    k = (M * X).sum() / (X * X).sum()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(nBoot):
        i = rng.integers(0, len(M), len(M))
        boot.append((M[i] * X[i]).sum() / (X[i] * X[i]).sum())
    kLo, kHi = np.percentile(boot, [(100 - level) / 2, (100 + level) / 2])
    r2 = 1 - ((M - k * X) ** 2).sum() / ((M - M.mean()) ** 2).sum()
    return {"k": k, "kLo": kLo, "kHi": kHi, "r2": r2, "ratio": M / (k * X)}


def skippedFrameShare(config, intervals):
    """
    Share of the recorded frames that the detection skipped in the usable intervals.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    intervals : pandas.DataFrame
        `loadSeason`.

    Returns
    -------
    float
        Skipped frames [%] of all frames of both cameras (`rain.skippedFrames`), NaN
        without the metaDetection files (e.g. with the published data package).
    """
    usable = intervals.index[intervals["usable"].astype(bool)]
    frames = skipped = 0
    for day in usable.strftime("%Y%m%d").unique():
        for role in rain.ROLES:
            files = paths.listIntervalFiles(
                config, "metaDetection", config[role], day, byInterval=True
            )
            for interval, fname in zip(files["interval"], files["fname"]):
                if interval in usable:
                    n, k = rain.skippedFrames(fname, config)
                    frames += n
                    skipped += k
    return 100 * skipped / frames if frames else np.nan


def blockResamples(n, blockLength, nResample, seed=0):
    """
    Indices of a circular moving-block bootstrap of a series.

    Blocks of consecutive entries are drawn with replacement, which keeps the
    autocorrelation within a block, until the length of the series is reached.

    Parameters
    ----------
    n : int
        Length of the series.
    blockLength : int
        Length of the blocks.
    nResample : int
        Number of resampled series.
    seed : int, optional
        Seed of the random generator.

    Returns
    -------
    numpy.ndarray
        Indices, shape (nResample, n).
    """
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (nResample, int(np.ceil(n / blockLength))))
    index = (starts[:, :, None] + np.arange(blockLength)) % n
    return index.reshape(nResample, -1)[:, :n]


def dielCycle(counts, intervals, binHours=1, bootstrap=None):
    """
    Mean diel cycle of the insect rate in local mean solar time.

    The rate of every (solar day, hour bin) is the mean over its usable intervals;
    the cycle is the mean over the days, so that days with few usable intervals do
    not get more weight. Consecutive days are not independent (weather, population),
    so the confidence interval comes from a moving-block bootstrap of whole days
    (`blockResamples` on the full calendar, gaps included). All hour bins and
    classes use the same resampled days.

    Parameters
    ----------
    counts : pandas.DataFrame
        `intervalCounts`.
    intervals : pandas.DataFrame
        `loadSeason`.
    binHours : float, optional
        Width of the time bins [h].
    bootstrap : dict, optional
        ``blockDays``, ``nResample`` and ``level`` (confidence level [%]),
        ``config.insects.analysis.bootstrap``.

    Returns
    -------
    pandas.DataFrame
        Columns ``hour`` (start of the bin), ``class`` (count column), ``mean``,
        ``se`` [insects per hour, assuming independent days], ``n_days``, ``lag1``
        (lag-1 autocorrelation of the daily rates, missing days skipped). With
        ``bootstrap`` also the confidence limits ``lo``, ``hi`` of the mean and
        ``relLo``, ``relHi`` of the mean divided by the mean over all hour bins.
    """
    meta = intervals.loc[counts.index]
    hourBin = np.floor(meta["solar_hour"].values / binHours) * binHours
    perHour = counts * (pd.Timedelta("1h") / INTERVAL)
    perHour["hour"] = hourBin
    perHour["day"] = pd.to_datetime(meta["solar_date"].values)
    daily = perHour.groupby(["day", "hour"]).mean()
    calendar = pd.date_range(perHour["day"].min(), perHour["day"].max())
    if bootstrap:
        index = blockResamples(
            len(calendar), bootstrap["blockDays"], bootstrap["nResample"]
        )
        tail = (100 - bootstrap["level"]) / 2
    out = []
    for col in counts.columns:
        g = daily[col].groupby(level="hour")
        cycle = pd.DataFrame(
            {
                "hour": g.mean().index,
                "class": col,
                "mean": g.mean().values,
                "se": g.sem().values,
                "n_days": g.count().values,
            }
        )
        table = daily[col].unstack("hour").reindex(calendar)
        cycle["lag1"] = [table[h].autocorr(1) for h in cycle["hour"]]
        if bootstrap:
            table = table.values
            valid = np.isfinite(table)
            total = np.where(valid, table, 0)[index].sum(axis=1)
            means = total / valid[index].sum(axis=1)  # (nResample, hour bins)
            relative = means / means.mean(axis=1, keepdims=True)
            limits = [tail, 100 - tail]
            cycle["lo"], cycle["hi"] = np.nanpercentile(means, limits, axis=0)
            cycle["relLo"], cycle["relHi"] = np.nanpercentile(relative, limits, axis=0)
        out.append(cycle)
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


def spearmanSeries(x, y, maxLagFraction=0.2):
    """
    Spearman rank correlation of two time series, with a p value for autocorrelation.

    Autocorrelated series contain fewer independent values than pairs, so that the
    usual p value is too small. The p value uses the effective number of pairs of
    Pyper and Peterman (1998, their Eq. 1), computed from the autocorrelations of
    the ranks: 1/nEff = 1/n + (2/n) sum_j (n - j)/n r_x(j) r_y(j).

    Parameters
    ----------
    x, y : array-like
        Same length, in time order on a regular time axis (gaps as NaN).
    maxLagFraction : float, optional
        Lags up to this fraction of the number of pairs are summed.

    Returns
    -------
    rho, p : float
        Coefficient and two-sided p value (t test with nEff - 2 degrees of freedom).
    n : int
        Number of pairs used.
    nEff : float
        Effective number of pairs (at most n).
    """
    from scipy import stats

    rho, _, n = spearman(x, y)
    if not np.isfinite(rho):
        return rho, np.nan, n, np.nan
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    rx = pd.Series(np.where(ok, x, np.nan)).rank()
    ry = pd.Series(np.where(ok, y, np.nan)).rank()
    total = 0.0
    for lag in range(1, int(maxLagFraction * n) + 1):
        term = (n - lag) / n * rx.autocorr(lag) * ry.autocorr(lag)
        if np.isfinite(term):
            total += term
    nEff = float(np.clip(1 / (1 / n + 2 * total / n), 3, n))
    if abs(rho) >= 1:
        return rho, 0.0, n, nEff
    t = rho * np.sqrt((nEff - 2) / (1 - rho**2))
    return rho, float(2 * stats.t.sf(abs(t), nEff - 2)), n, nEff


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
        ``q25``, ``median``, ``q75``, ``mean`` and ``se`` (standard error) of y.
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
            "mean": g["y"].mean(),
            "se": g["y"].sem(),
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


def windowRatio(relative, lagsMin):
    """
    Mean relative rate of each event in a window of lags.

    Parameters
    ----------
    relative : pandas.DataFrame
        `relativeToBaseline`.
    lagsMin : tuple of int
        First and last lag of the window [min].

    Returns
    -------
    pandas.Series
        Index ``event``; events without a usable interval in the window are left out.
    """
    a, b = lagsMin
    win = relative[(relative["lag_min"] >= a) & (relative["lag_min"] <= b)]
    return win.groupby("event")["relative"].mean().dropna()


def binComposite(relative, binMin, minIntervals):
    """
    Average a relative rain composite over time bins per event.

    A 10-min interval mostly contains no or one insect; bins of several intervals
    give a less noisy composite.

    Parameters
    ----------
    relative : pandas.DataFrame
        `relativeToBaseline`.
    binMin : int
        Bin length [min]; bins start at multiples of it (lag 0 starts a bin).
    minIntervals : int
        Bins of an event with fewer usable intervals are left out.

    Returns
    -------
    pandas.DataFrame
        One row per event and bin: ``event``, ``class``, ``bin_start`` [min],
        ``relative`` (mean over the usable intervals of the bin) and ``raining``
        (share of the intervals of the bin with gauge rain).
    """
    rel = relative.assign(bin_start=(relative["lag_min"] // binMin) * binMin)
    g = rel.groupby(["event", "bin_start"])
    out = pd.DataFrame(
        {
            "class": g["class"].first(),
            "relative": g["relative"].mean(),
            "n": g["relative"].count(),
            "raining": g["raining"].apply(lambda v: v.dropna().astype(float).mean()),
        }
    )
    out = out[out["n"] >= minIntervals].drop(columns="n")
    return out.reset_index()


def controlOnsets(events, intervals, maxShiftDays, windowMin):
    """
    Dry control onsets at the same time of day as the rain events.

    The relative rate after an onset is biased: the baseline has to be positive, and
    the rate follows the diel cycle. Onsets shifted by whole days, with the same
    analysis, give the distribution without rain.

    Parameters
    ----------
    events : pandas.DataFrame
        `rainEvents` (``onset``, ``class``).
    intervals : pandas.DataFrame
        `loadSeason` (``precipitation_duration_s``).
    maxShiftDays : int
        Shifts of -maxShiftDays to maxShiftDays days (without 0).
    windowMin : tuple of int
        Lags [min] relative to the onset that must have no gauge rain and lie in the
        season.

    Returns
    -------
    pandas.DataFrame
        ``onset``, ``class`` (of the event) and ``event`` (its index).
    """
    rainy = intervals["precipitation_duration_s"].fillna(0) > 0
    rows = []
    for i, ev in events.iterrows():
        for shift in range(-maxShiftDays, maxShiftDays + 1):
            if shift == 0:
                continue
            t = ev["onset"] + pd.Timedelta(days=shift)
            win = pd.date_range(
                t + pd.Timedelta(minutes=windowMin[0]),
                t + pd.Timedelta(minutes=windowMin[1]),
                freq=INTERVAL,
            )
            if win.isin(intervals.index).all() and not rainy.reindex(win).any():
                rows.append({"onset": t, "class": ev["class"], "event": i})
    return pd.DataFrame(rows, columns=["onset", "class", "event"])


def medianBelowControl(values, control, nResample, seed=0):
    """
    Share of control resamples whose median is at most the median of ``values``.

    Parameters
    ----------
    values, control : array-like
        Per-event values of the events and of the controls.
    nResample : int
        Number of resamples of ``len(values)`` controls (with replacement).
    seed : int, optional
        Random seed.

    Returns
    -------
    float
        One-sided p value of a median that low without rain.
    """
    values, control = np.asarray(values), np.asarray(control)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(control, (nResample, len(values))), axis=1)
    return float((meds <= np.median(values)).mean())


def medianRatioInterval(values, control, nResample, level=95, seed=0):
    """
    Ratio of the median of ``values`` to that of ``control`` with a bootstrap interval.

    Events and controls are resampled independently (with replacement).

    Parameters
    ----------
    values, control : array-like
        Per-event values of the events and of the controls.
    nResample : int
        Number of resamples.
    level : float, optional
        Confidence level [%] of the percentile interval.
    seed : int, optional
        Random seed.

    Returns
    -------
    tuple of float
        Ratio of the medians, lower and upper end of the interval.
    """
    values, control = np.asarray(values, float), np.asarray(control, float)
    rng = np.random.default_rng(seed)
    v = np.median(rng.choice(values, (nResample, len(values))), axis=1)
    c = np.median(rng.choice(control, (nResample, len(control))), axis=1)
    lo, hi = np.percentile(v / c, [(100 - level) / 2, (100 + level) / 2])
    return float(np.median(values) / np.median(control)), float(lo), float(hi)


def medianInterval(values, nResample, level=95, seed=0):
    """
    Median with a bootstrap percentile interval (resampling with replacement).

    Parameters
    ----------
    values : array-like
        Values, e.g. one per rain event.
    nResample : int
        Number of resamples.
    level : float, optional
        Confidence level [%] of the percentile interval.
    seed : int, optional
        Random seed.

    Returns
    -------
    tuple of float
        Median, lower and upper end of the interval.
    """
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(values, (nResample, len(values))), axis=1)
    lo, hi = np.percentile(m, [(100 - level) / 2, (100 + level) / 2])
    return float(np.median(values)), float(lo), float(hi)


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


def hoursFromGaugeRain(intervals):
    """
    Time from each interval to the nearest interval with gauge rain.

    Parameters
    ----------
    intervals : pandas.DataFrame
        `loadSeason` (``precipitation_duration_s``).

    Returns
    -------
    pandas.Series
        Hours to the closest interval with rain before or after (0 for intervals with
        rain, infinite if the gauge never reported rain).
    """
    wet = intervals["precipitation_duration_s"] > 0
    times = pd.Series(intervals.index.where(wet), index=intervals.index)
    before = (intervals.index - pd.DatetimeIndex(times.ffill())).total_seconds()
    after = (pd.DatetimeIndex(times.bfill()) - intervals.index).total_seconds()
    hours = np.fmin(np.asarray(before, float), np.asarray(after, float)) / 3600
    return pd.Series(np.nan_to_num(hours, nan=np.inf), index=intervals.index)


def rainFlagStatistics(intervals, farHours=1.0, minDurationS=60):
    """
    VISSS rain flag (`visssinsects.rain.rainFlag`) compared with the rain gauge.

    Parameters
    ----------
    intervals : pandas.DataFrame
        `loadSeason` (``rain``, ``precipitation_duration_s``).
    farHours : float, optional
        Dry intervals further than this from any gauge rain are used for the false
        alarms.
    minDurationS : float, optional
        Gauge rain duration for the second detection rate [s].

    Returns
    -------
    dict
        ``hit_rate`` (share of the intervals with gauge rain and a known flag that are
        flagged), ``hit_rate_long`` (the same for at least ``minDurationS`` of rain),
        ``false_alarm_far`` (share of the dry intervals further than ``farHours`` from
        gauge rain that are flagged) and the numbers of intervals ``n_rain`` and
        ``n_far``.
    """
    dur = intervals["precipitation_duration_s"]
    known = dur.notna() & intervals["rain"].notna()
    flag = intervals["rain"] == 1
    wet = known & (dur > 0)
    far = known & (dur == 0) & (hoursFromGaugeRain(intervals) > farHours)
    return {
        "hit_rate": flag[wet].mean(),
        "hit_rate_long": flag[known & (dur >= minDurationS)].mean(),
        "false_alarm_far": flag[far].mean(),
        "n_rain": int(wet.sum()),
        "n_far": int(far.sum()),
    }
