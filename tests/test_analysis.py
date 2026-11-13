"""Tests for the season analysis with synthetic intervals and insects."""

import addict
import numpy as np
import pandas as pd

from visssinsects import analysis


def _intervals(start="2024-07-01", periods=144 * 2):
    index = pd.date_range(start, periods=periods, freq="10min", name="interval")
    iv = pd.DataFrame(index=index)
    iv["leader_observed"] = True
    iv["follower_observed"] = True
    iv["usable"] = True
    iv["solar_hour"] = (index.hour + index.minute / 60).values
    iv["solar_date"] = index.normalize()
    iv["precipitation_duration_s"] = 0.0
    iv["precipitation_mm"] = 0.0
    return iv


def _insects(times, **cols):
    df = pd.DataFrame({"interval_start": pd.DatetimeIndex(times)})
    df["enough_frames"] = cols.get("enough_frames", True)
    df["sharp"] = cols.get("sharp", True)
    for k, v in cols.items():
        df[k] = v
    return df


def test_intervalCounts_usable_and_classes():
    iv = _intervals()
    iv.loc["2024-07-01 00:10", "usable"] = False
    ins = _insects(
        ["2024-07-01 00:00", "2024-07-01 00:00", "2024-07-01 00:10"],
        biomass_mg=[0.5, 3.0, 0.5],
        enough_frames=[True, True, False],
    )
    counts = analysis.intervalCounts(ins, iv)
    assert len(counts) == len(iv) - 1
    assert counts.loc["2024-07-01 00:00", "n"] == 2
    assert counts["n"].sum() == 2
    byClass = analysis.intervalCounts(ins, iv, by="biomass_mg", bins=[0, 1, 5])
    assert byClass.loc["2024-07-01 00:00"].tolist() == [1, 1]
    # sample "all" keeps the short track, but its interval is not usable
    assert analysis.intervalCounts(ins, iv, sample="all")["n"].sum() == 2


def test_dielCycle_mean_over_days():
    iv = _intervals()
    # day 1: 1 insect in every interval of hour 0, day 2: 3
    times = list(pd.date_range("2024-07-01 00:00", periods=6, freq="10min")) * 1
    times += list(pd.date_range("2024-07-02 00:00", periods=6, freq="10min")) * 3
    counts = analysis.intervalCounts(_insects(times), iv)
    diel = analysis.dielCycle(counts, iv)
    h0 = diel[diel["hour"] == 0].iloc[0]
    # per hour: 6 and 18, mean 12, SE = std(6, 18) / sqrt(2) = 6
    assert h0["mean"] == 12
    np.testing.assert_allclose(h0["se"], 6)
    assert h0["n_days"] == 2
    assert diel[diel["hour"] == 5]["mean"].iloc[0] == 0


def test_periodTotals_normalised_by_observed_time():
    iv = _intervals()
    iv.loc["2024-07-01 01:00":"2024-07-01 01:50", "usable"] = False
    times = pd.date_range("2024-07-01 00:00", periods=12, freq="10min")
    counts = analysis.intervalCounts(_insects(times), iv)
    tot = analysis.periodTotals(counts, iv, ["2024-07-01 00:00"], ["2024-07-01 02:00"])
    assert tot["observed_h"].iloc[0] == 1
    assert tot["coverage"].iloc[0] == 0.5
    assert tot["n"].iloc[0] == 6
    assert tot["n_per_h"].iloc[0] == 6


def test_rainEvents():
    config = addict.Dict(
        insects={
            "analysis": {
                "rainEvents": {
                    "maxGapMin": 20,
                    "minDryBeforeMin": 60,
                    "rateClasses": [2.5, 7.6],
                }
            }
        }
    )
    iv = _intervals()
    # event 1 at 10:00-10:40 with a 20-min gap, light; event 2 at 10:50 too close
    # (merged); event 3 at 20:00 heavy; event 4 at 20:50 lacks a dry hour before
    for t, mm in [
        ("2024-07-01 10:00", 0.1),
        ("2024-07-01 10:30", 0.2),
        ("2024-07-01 10:50", 0.1),
        ("2024-07-01 20:00", 2.0),
        ("2024-07-01 20:50", 0.1),
    ]:
        iv.loc[t, "precipitation_duration_s"] = 300
        iv.loc[t, "precipitation_mm"] = mm
    ev = analysis.rainEvents(iv, config)
    assert ev["onset"].tolist() == [
        pd.Timestamp("2024-07-01 10:00"),
        pd.Timestamp("2024-07-01 20:00"),
    ]
    assert ev["end"].iloc[0] == pd.Timestamp("2024-07-01 10:50")
    assert ev["duration_min"].iloc[0] == 60
    assert ev["class"].tolist() == ["light", "heavy"]
    comp = analysis.rainComposite(
        analysis.intervalCounts(_insects(["2024-07-01 09:50"]), iv), iv, ev, [-10, 0]
    )
    assert comp["n"].tolist() == [6, 0, 0, 0]
    assert comp["raining"].tolist() == [False, True, False, True]


def test_intervalCounts_day_night():
    iv = _intervals()
    iv["daylight"] = (iv.index.hour >= 6) & (iv.index.hour < 18)
    ins = _insects(["2024-07-01 03:00", "2024-07-01 12:00", "2024-07-01 12:00"])
    day = analysis.intervalCounts(ins, iv, when="day")
    night = analysis.intervalCounts(ins, iv, when="night")
    assert day["n"].sum() == 2 and night["n"].sum() == 1
    assert len(day) + len(night) == len(iv)
