"""Readers for the ancillary data: Malaise trap, crane weather station, solar times.

All readers take the insect configuration (``visssinsects.config.readSettings``) and
use the file names in ``config.insects.ancillary``. Times are returned in UTC; the
original time zone of each file and the evidence for it are documented in the
respective reader.
"""

import numpy as np
import pandas as pd

# civil time zone of the site (CET in winter, CEST in summer)
LOCAL_TZ = "Europe/Berlin"

# original column name of the weather file -> (new name, unit given in the file)
WEATHER_COLUMNS = {
    "K1": ("k1_mV", "mV"),
    "K2": ("k2_mV", "mV"),
    "SPN1_Diff": ("radiation_diffuse_Wm2", "W/m²"),
    "SPN1_Total": ("radiation_global_Wm2", "W/m²"),
    "Vref": ("reference_voltage_mV", "mV"),
    "Bat": ("battery_voltage_V", "V"),
    "WiRi": ("wind_direction_deg", "Grad"),
    "WiGe": ("wind_speed_ms", "m/s"),
    "wg_peak": ("wind_gust_ms", "m/s"),
    "Ltemp": ("temperature_degC", "°C"),
    "relFeuchte": ("relative_humidity_percent", "%rF"),
    "Ldruck": ("pressure_hPa", "hPa"),
    "Regen": ("precipitation_mm", "mm"),
    "RegenDau": ("precipitation_duration_s", "s"),
    "HagelSum": ("hail_hits_cm2", "hits/cm2"),
    "HagelDau": ("hail_duration_s", "s"),
    "Uv": ("supply_voltage_V", "V"),
}

# fixed offset of the weather logger clock (CET without daylight saving time)
WEATHER_UTC_OFFSET_H = 1


def readMalaise(config):
    """
    Read the Malaise trap biomass samples.

    The file holds hourly samples for 11 to 14 June 2024 and weekly samples until
    9 October 2024. Sample 16 is the first weekly sample and includes the hourly
    samples 4 to 15 (see its annotation), so the hourly and weekly samples must not
    be added up.

    Time zone: the file and the lab protocol do not state a time zone. The times were
    noted by hand during field work (half-hour marks, hourly sampling from 09:30 to
    17:30 "during working hours"), so they are taken as local civil time, which is
    CEST (UTC+2) for the whole period. This is an assumption, not a verified fact.
    ``start`` and ``end`` are returned as time-zone-aware UTC times; use
    ``.dt.tz_convert("Europe/Berlin")`` to get the times as written in the file.

    Parameters
    ----------
    config : addict.Dict
        Insect configuration with ``config.insects.ancillary.malaise``.

    Returns
    -------
    pandas.DataFrame
        One row per sample with the columns ``sample``, ``start``, ``end`` (UTC),
        ``duration_h`` (as given in the file), ``biomass_g``, ``snail_biomass_g``,
        ``weather`` and ``annotations``. "N/A" is NaN.
    """
    raw = pd.read_csv(
        config.insects.ancillary.malaise, na_values=["N/A"], keep_default_na=True
    )

    def _time(dateCol, timeCol):
        local = pd.to_datetime(
            raw[dateCol] + " " + raw[timeCol], format="%d/%m/%Y %H:%M:%S"
        )
        return local.dt.tz_localize(LOCAL_TZ).dt.tz_convert("UTC")

    return pd.DataFrame(
        {
            "sample": raw["Sample"].astype(int),
            "start": _time("Startdate", "Starttime"),
            "end": _time("Enddate", "Endtime"),
            "duration_h": raw["dTime[h]"].astype(float),
            "biomass_g": raw["Biomass[g]"].astype(float),
            "snail_biomass_g": raw["SnailBiomass[g]"].astype(float),
            "weather": raw["Weather"],
            "annotations": raw["Annotations"],
        }
    )


def readWeather(config):
    """
    Read the 10-min data of the Leipzig Canopy Crane weather station.

    Time zone: the file states none. The logger runs on CET (UTC+1) all year, without
    daylight saving time. Evidence: the global radiation (SPN1) exceeds 5 W/m² from
    about 04:00 to 20:30 file time on 20 to 27 June 2024 and from about 05:50 to 18:10
    on 20 to 22 September 2024. Sunrise and sunset in Leipzig are 02:53/19:30 UTC and
    04:53/17:12 UTC on these days, i.e. 03:53/20:30 and 05:53/18:12 CET. The
    radiation-weighted mean time of day is 12:13 to 12:22 file time for June to
    September, which fits solar noon in CET (12:03 to 12:13) and neither UTC (11:10)
    nor CEST (13:10). The index is therefore file time minus 1 h.

    It is not documented whether a time stamp marks the start or the end of its
    10-min interval. The VISSS raindrop counts (`visssinsects.rain`) correlate best
    with the gauge rain duration if the time stamp is the end of the interval (Spearman
    0.178 vs. 0.165 for the start and 0.164 for one interval earlier, 118 days). With
    ``config.insects.ancillary.weatherStampAtEnd`` the index is therefore moved back
    by 10 min, so that it marks the start of the interval like the VISSS intervals.

    Parameters
    ----------
    config : addict.Dict
        Insect configuration with ``config.insects.ancillary.weather``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``time`` (UTC, time-zone aware, 10-min steps with a few gaps).
        Columns (the units are those in the second header row of the file):

        - ``temperature_degC`` : air temperature [°C]
        - ``relative_humidity_percent`` : relative humidity [%]
        - ``pressure_hPa`` : air pressure [hPa]
        - ``wind_speed_ms``, ``wind_gust_ms`` : mean and peak wind speed [m/s]
        - ``wind_direction_deg`` : wind direction [°]
        - ``precipitation_mm`` : rain amount in the 10-min interval [mm]
        - ``precipitation_duration_s`` : rain duration in the interval [s], 0 to 600
        - ``precipitation_intensity_mmh`` : mean rain rate of the interval [mm/h],
          derived here as ``precipitation_mm`` × 6 (not in the file)
        - ``hail_hits_cm2``, ``hail_duration_s`` : hail hits [1/cm²] and duration [s]
        - ``radiation_global_Wm2``, ``radiation_diffuse_Wm2`` : SPN1 total and
          diffuse radiation [W/m²]
        - ``battery_voltage_V``, ``supply_voltage_V``, ``reference_voltage_mV``,
          ``k1_mV``, ``k2_mV`` : housekeeping (``Bat``, ``Uv``, ``Vref``) and the
          two unused channels ``K1`` and ``K2``

        ``DataFrame.attrs["units"]`` maps each column to its unit.
    """
    # row 0: names, row 1: units, then data
    raw = pd.read_excel(config.insects.ancillary.weather, header=0, skiprows=[1])

    fileTime = pd.to_datetime(
        raw["YYYY-MM-DD"].astype(str) + " " + raw["Time"].astype(str),
        format="%Y-%m-%d %H:%M:%S",
    )
    time = (fileTime - pd.Timedelta(hours=WEATHER_UTC_OFFSET_H)).dt.tz_localize("UTC")
    if config.insects.ancillary.get("weatherStampAtEnd", False):
        time = time - pd.Timedelta(minutes=10)

    weather = raw[list(WEATHER_COLUMNS)].rename(
        columns={old: new for old, (new, _) in WEATHER_COLUMNS.items()}
    )
    weather = weather.astype(float)
    weather.index = pd.DatetimeIndex(time, name="time")
    weather["precipitation_intensity_mmh"] = weather["precipitation_mm"] * 6.0

    units = {new: unit for new, unit in WEATHER_COLUMNS.values()}
    units["wind_direction_deg"] = "°"
    units["relative_humidity_percent"] = "%"
    units["hail_hits_cm2"] = "1/cm²"
    units["precipitation_intensity_mmh"] = "mm/h"
    weather.attrs["units"] = units
    weather.attrs["sourceTimeZone"] = "CET (UTC+1), no daylight saving time"
    return weather


def readSolarTimes(config):
    """
    Read sunrise, solar noon and sunset for Leipzig for every day of 2024.

    Time zone: the file gives local civil time (Europe/Berlin) including daylight
    saving time. Evidence: solar noon jumps from 12:14 on 30 March to 13:14 on
    31 March 2024 and from 12:54 on 26 October to 11:54 on 27 October 2024, the two
    days of the clock change. Times are given to the minute.

    Parameters
    ----------
    config : addict.Dict
        Insect configuration with ``config.insects.ancillary.solarTimes``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``date`` (local calendar day, time-zone naive) with the
        time-zone-aware UTC columns ``sunrise``, ``solar_noon`` and ``sunset`` and
        ``daylength_h`` (day length in hours).
    """
    raw = pd.read_csv(config.insects.ancillary.solarTimes)
    # the file ends with blank rows
    raw = raw.dropna(subset=["Date", "Sunrise Time"])
    date = pd.to_datetime(raw["Date"], format="%d/%m/%Y")

    def _time(col):
        local = pd.to_datetime(
            raw["Date"] + " " + raw[col].str.strip(), format="%d/%m/%Y %H:%M"
        )
        return pd.DatetimeIndex(local).tz_localize(LOCAL_TZ).tz_convert("UTC")

    daylength = pd.to_timedelta(raw["Daylength"]).dt.total_seconds() / 3600.0
    solar = pd.DataFrame(
        {
            "sunrise": _time("Sunrise Time"),
            "solar_noon": _time("Solar Noon"),
            "sunset": _time("Sunset Time"),
            "daylength_h": daylength.to_numpy(),
        },
        index=pd.DatetimeIndex(date, name="date"),
    )
    return solar


def localSolarTime(times_utc, longitude=12.30):
    """
    Convert UTC to local mean solar time.

    Local mean solar time is UTC + longitude / 15 h (49.2 min for the site at
    12.30° E). The equation of time is ignored, so true solar noon deviates from
    12:00 local mean solar time by up to about ±16 min over a year (between about
    −6 and +13 min from June to October). Use ``readSolarTimes`` if the true
    solar noon is needed.

    Parameters
    ----------
    times_utc : array-like of datetime64, pandas.DatetimeIndex or pandas.Series
        Times in UTC. Time-zone-aware input is converted to UTC first.
    longitude : float, optional
        Longitude in degrees east. The default is the Leipzig Canopy Crane site.

    Returns
    -------
    pandas.DatetimeIndex or pandas.Series
        Time-zone-naive local mean solar time; a Series (same index) if a Series
        was given, a DatetimeIndex otherwise.
    """
    offset = pd.Timedelta(seconds=float(longitude) / 15.0 * 3600.0)
    if isinstance(times_utc, pd.Series):
        times = pd.to_datetime(times_utc)
        if times.dt.tz is not None:
            times = times.dt.tz_convert("UTC").dt.tz_localize(None)
        return times + offset
    times = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(times_utc)))
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)
    return times + offset
