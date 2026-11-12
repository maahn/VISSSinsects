"""Sanity checks for the ancillary data readers."""

import os

import numpy as np
import pandas as pd
import pytest

from visssinsects import ancillary
from visssinsects.config import REPO_ROOT, readSettings

PERIOD_START = pd.Timestamp("2024-06-11", tz="UTC")
PERIOD_END = pd.Timestamp("2024-10-09", tz="UTC")


@pytest.fixture(scope="module")
def config():
    return readSettings(os.path.join(REPO_ROOT, "config", "auwald_insects.yaml"))


def test_readMalaise(config):
    malaise = ancillary.readMalaise(config)
    assert list(malaise.columns) == [
        "sample",
        "start",
        "end",
        "duration_h",
        "biomass_g",
        "snail_biomass_g",
        "weather",
        "annotations",
    ]
    assert len(malaise) == 32
    assert malaise["sample"].is_unique
    assert str(malaise["start"].dt.tz) == "UTC"
    assert not malaise[["start", "end"]].duplicated().any()

    # covers the period
    assert malaise["start"].min().date() == PERIOD_START.date()
    assert malaise["end"].max().date() == PERIOD_END.date()

    # duration in the file agrees with end - start
    duration = (malaise["end"] - malaise["start"]).dt.total_seconds() / 3600
    assert (duration > 0).all()
    np.testing.assert_allclose(duration, malaise["duration_h"], atol=0.01)

    # the times in the file are local time (CEST): first sample starts 15:30
    assert malaise["start"].iloc[0] == pd.Timestamp("2024-06-11 13:30", tz="UTC")

    assert malaise["biomass_g"].notna().all()
    assert malaise["biomass_g"].between(0, 100).all()
    # "N/A" is parsed as NaN, not as a string
    assert malaise["snail_biomass_g"].dtype == float
    assert malaise["snail_biomass_g"].isna().sum() == 21
    assert malaise["snail_biomass_g"].dropna().between(0, 200).all()
    assert not (malaise["weather"] == "N/A").any()


def test_readWeather(config):
    weather = ancillary.readWeather(config)
    assert weather.index.name == "time"
    assert str(weather.index.tz) == "UTC"
    assert weather.index.is_monotonic_increasing
    assert not weather.index.duplicated().any()
    assert weather.index.min() <= PERIOD_START
    assert weather.index.max() >= PERIOD_END + pd.Timedelta(days=1)

    # 10-min data with only a few gaps
    step = pd.Series(weather.index).diff().dropna()
    assert step.min() == pd.Timedelta(minutes=10)
    assert (step == pd.Timedelta(minutes=10)).mean() > 0.999

    assert set(weather.columns) == set(weather.attrs["units"])
    assert not weather.isna().any().any()

    assert weather["temperature_degC"].between(-5, 40).all()
    assert weather["relative_humidity_percent"].between(5, 100).all()
    assert weather["pressure_hPa"].between(950, 1050).all()
    assert weather["wind_speed_ms"].between(0, 30).all()
    assert (weather["wind_gust_ms"] >= weather["wind_speed_ms"]).all()
    assert weather["wind_direction_deg"].between(0, 360).all()
    assert weather["precipitation_mm"].between(0, 30).all()
    assert weather["precipitation_duration_s"].between(0, 600).all()
    assert weather["radiation_global_Wm2"].between(-10, 1400).all()
    np.testing.assert_allclose(
        weather["precipitation_intensity_mmh"], weather["precipitation_mm"] * 6
    )
    # rain on some, but not most intervals
    assert 0.01 < (weather["precipitation_mm"] > 0).mean() < 0.2

    # time zone: the radiation-weighted time of day must be close to solar noon
    summer = weather.loc["2024-06-11":"2024-09-30", "radiation_global_Wm2"].clip(0)
    hour = summer.index.hour + summer.index.minute / 60
    noonUtc = (hour * summer).sum() / summer.sum()
    assert abs(noonUtc - 11.2) < 0.25


def test_readSolarTimes(config):
    solar = ancillary.readSolarTimes(config)
    assert len(solar) == 366
    assert not solar.index.duplicated().any()
    assert solar.index.min() <= PERIOD_START.tz_localize(None)
    assert solar.index.max() >= PERIOD_END.tz_localize(None)
    assert (solar["sunrise"] < solar["solar_noon"]).all()
    assert (solar["solar_noon"] < solar["sunset"]).all()

    # no daylight saving jump left in UTC: solar noon stays between 10:50 and 11:30
    noon = solar["solar_noon"].dt.hour + solar["solar_noon"].dt.minute / 60
    assert noon.between(10.8, 11.5).all()
    assert noon.diff().abs().max() < 0.05

    daylength = (solar["sunset"] - solar["sunrise"]).dt.total_seconds() / 3600
    np.testing.assert_allclose(daylength, solar["daylength_h"], atol=0.03)
    assert solar["daylength_h"].between(7.5, 17).all()
    assert solar.loc["2024-06-20", "sunrise"] == pd.Timestamp(
        "2024-06-20 02:53", tz="UTC"
    )


def test_localSolarTime(config):
    times = pd.DatetimeIndex(["2024-06-20 11:00", "2024-09-20 23:30"])
    lst = ancillary.localSolarTime(times)
    assert lst[0] == pd.Timestamp("2024-06-20 11:49:12")
    assert lst[1] == pd.Timestamp("2024-09-21 00:19:12")
    assert ancillary.localSolarTime(times, longitude=0)[0] == times[0]
    # time-zone-aware input and Series are accepted
    aware = pd.Series(times.tz_localize("UTC").tz_convert("Europe/Berlin"))
    assert ancillary.localSolarTime(aware).iloc[0] == lst[0]

    # true solar noon is within the equation of time of 12:00 mean solar time
    solar = ancillary.readSolarTimes(config)
    noon = ancillary.localSolarTime(solar["solar_noon"])
    deviation = (noon.dt.hour * 60 + noon.dt.minute) - 12 * 60
    assert deviation.abs().max() <= 18
