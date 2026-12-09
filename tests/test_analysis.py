"""Tests for the season analysis with synthetic intervals and insects."""

import os

import addict
import numpy as np
import pandas as pd
import pytest

from visssinsects import analysis
from visssinsects.config import REPO_ROOT, readSettings


@pytest.fixture(scope="module")
def config():
    return readSettings(os.path.join(REPO_ROOT, "config", "auwald_insects.yaml"))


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
    assert "lag1" in diel
    assert diel[diel["hour"] == 5]["mean"].iloc[0] == 0


def test_blockResamples_keeps_blocks():
    index = analysis.blockResamples(10, 3, 50)
    assert index.shape == (50, 10)
    assert index.min() >= 0 and index.max() < 10
    # consecutive (circular) entries within each block
    np.testing.assert_array_equal((index[:, 1] - index[:, 0]) % 10, 1)
    np.testing.assert_array_equal((index[:, 5] - index[:, 3]) % 10, 2)


def test_dielCycle_bootstrap():
    iv = _intervals()
    times = list(pd.date_range("2024-07-01 00:00", periods=6, freq="10min")) * 1
    times += list(pd.date_range("2024-07-02 00:00", periods=6, freq="10min")) * 3
    counts = analysis.intervalCounts(_insects(times), iv)
    boot = {"blockDays": 1, "nResample": 500, "level": 95}
    diel = analysis.dielCycle(counts, iv, bootstrap=boot)
    h0 = diel[diel["hour"] == 0].iloc[0]
    # resamples of two days: mean 6, 12 or 18, the extremes each in a quarter
    assert (h0["lo"], h0["mean"], h0["hi"]) == (6, 12, 18)
    # all insects are in hour 0, so its share of the 24 h mean has no spread
    assert h0["relLo"] == h0["relHi"]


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


def test_selectInsects_minBlur():
    ins = _insects(["2024-07-01 00:00"] * 3, blur_median=[5.0, 50.0, 500.0])
    assert analysis.selectInsects(ins, "level3").sum() == 3
    assert analysis.selectInsects(ins, "level3", minBlur=10).sum() == 2
    iv = _intervals()
    counts = analysis.intervalCounts(ins, iv, minBlur=100)
    assert counts["n"].sum() == 1


def test_intervalSums():
    iv = _intervals()
    ins = _insects(
        ["2024-07-01 00:00", "2024-07-01 00:00", "2024-07-01 00:10"],
        biomass_mg=[0.5, np.nan, 2.0],
        sharp=[True, True, False],
    )
    sums = analysis.intervalSums(ins, iv, "biomass_mg", sample="sharp")
    assert len(sums) == len(iv)
    assert sums.loc["2024-07-01 00:00", "biomass_mg"] == 0.5
    assert sums["biomass_mg"].sum() == 0.5


def test_spearman_and_binnedMedian():
    x = np.arange(100.0)
    rho, p, n = analysis.spearman(x, x**2)
    assert np.isclose(rho, 1.0) and p < 1e-6 and n == 100
    y = x.copy()
    y[5] = np.nan
    assert analysis.spearman(x, y)[2] == 99
    assert np.isnan(analysis.spearman([1, 2], [1, 2])[0])
    # independent noise: about as many effective as actual pairs
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 400))
    rho, p, n, nEff = analysis.spearmanSeries(a, b)
    assert n == 400 and nEff > 300
    # two random walks: strongly autocorrelated, far fewer effective pairs
    rho, p, n, nEff = analysis.spearmanSeries(np.cumsum(a), np.cumsum(b))
    assert nEff < 40
    assert p > analysis.spearman(np.cumsum(a), np.cumsum(b))[1]
    b = analysis.binnedMedian(x, 2 * x, nBins=4, minCount=5)
    assert len(b) == 4 and (b["n"] == 25).all()
    assert np.all(np.diff(b["median"]) > 0)
    assert np.allclose(b["median"], 2 * b["x"])
    assert len(analysis.binnedMedian(x, x, nBins=4, minCount=30)) == 0


def test_relativeToBaseline():
    lags = [-30, -20, -10, 0, 10]
    rows = []
    for ev, base in enumerate([6.0, 0.0, 12.0]):
        for lag in lags:
            n = base if lag < 0 else base * 2
            rows.append({"event": ev, "class": "light", "lag_min": lag, "n": n})
    comp = pd.DataFrame(rows)
    comp.loc[(comp.event == 2) & (comp.lag_min < -10), "n"] = np.nan
    out = analysis.relativeToBaseline(comp, "n", [-30, -20, -10], minBaseline=2)
    # event 1 has baseline 0, event 2 has one usable baseline interval
    assert set(out["event"]) == {0}
    assert np.allclose(out.loc[out.lag_min >= 0, "relative"], 2.0)
    assert np.allclose(out.loc[out.lag_min < 0, "relative"], 1.0)


def test_windowRatio():
    rel = pd.DataFrame(
        {
            "event": [0, 0, 0, 1, 1, 2],
            "lag_min": [0, 20, 30, 20, 40, 20],
            "relative": [5.0, 1.0, 0.0, 2.0, np.nan, np.nan],
        }
    )
    out = analysis.windowRatio(rel, (20, 30))
    # the onset (lag 0) is outside the window; event 2 has no usable interval
    assert out.to_dict() == {0: 0.5, 1: 2.0}


def test_binComposite():
    rel = pd.DataFrame(
        {
            "event": [0] * 6 + [1] * 3,
            "class": ["heavy"] * 9,
            "lag_min": [-20, -10, 0, 10, 20, 30, 0, 10, 20],
            "relative": [1.0, 1.0, 3.0, np.nan, 0.0, 2.0, 1.0, np.nan, np.nan],
            "raining": [False, False, True, True, np.nan, False] + [True] * 3,
        }
    )
    out = analysis.binComposite(rel, 30, 2).set_index(["event", "bin_start"])
    # event 0: bin -30 (2 intervals), bin 0 (2 usable of 3), bin 30 (1: dropped);
    # event 1: bin 0 has one usable interval only
    assert list(out.index) == [(0, -30), (0, 0)]
    assert out.loc[(0, 0), "relative"] == 1.5
    assert out.loc[(0, 0), "raining"] == 1.0
    assert out.loc[(0, -30), "class"] == "heavy"


def test_controlOnsets_dry_same_time_of_day():
    iv = _intervals(start="2024-07-01", periods=144 * 5)
    iv.loc["2024-07-04 12:00", "precipitation_duration_s"] = 60.0
    events = pd.DataFrame(
        {"onset": [pd.Timestamp("2024-07-03 12:10")], "class": ["heavy"]}
    )
    out = analysis.controlOnsets(events, iv, 3, (-20, 30))
    # 07-04 has rain in the window, 07-06 is outside the season
    assert sorted(out["onset"].dt.day) == [1, 2, 5]
    assert (out["onset"].dt.time == pd.Timestamp("12:10").time()).all()
    assert (out["class"] == "heavy").all() and (out["event"] == 0).all()


def test_medianBelowControl():
    control = np.linspace(0.5, 1.5, 101)
    assert analysis.medianBelowControl([0.0] * 10, control, 1000) == 0.0
    assert analysis.medianBelowControl([5.0] * 10, control, 1000) == 1.0
    assert 0.3 < analysis.medianBelowControl([1.0] * 10, control, 1000) < 0.7


def test_dailyCoverage_and_gapStatistics():
    iv = _intervals(periods=144 * 2)
    iv["rain"] = 0.0
    iv.loc["2024-07-01 00:00":"2024-07-01 05:50", "rain"] = 1.0  # 36 intervals
    iv.loc["2024-07-01 00:00":"2024-07-01 05:50", "usable"] = False
    iv.loc["2024-07-01 00:00":"2024-07-01 02:50", "precipitation_duration_s"] = 300.0
    cov = analysis.dailyCoverage(iv)
    assert np.isclose(cov.loc["2024-07-01", "usable"], 1 - 36 / 144)
    assert np.isclose(cov.loc["2024-07-01", "rain_flag"], 36 / 144)
    assert np.isclose(cov.loc["2024-07-01", "gauge_rain"], 18 / 144)
    assert cov.loc["2024-07-02", "usable"] == 1.0
    gaps = analysis.gapStatistics(iv)
    assert gaps.loc["gauge_rain", "gap_fraction"] == 1.0
    assert np.isclose(gaps.loc["gauge_dry", "gap_fraction"], 18 / (288 - 18))
    assert np.isclose(gaps["gap_share"].sum(), 1.0)


def test_dailyTable_when_coverage():
    iv = _intervals(periods=144)
    iv["daylight"] = (iv.index.hour >= 6) & (iv.index.hour < 18)  # 72 intervals
    iv["temperature_degC"] = 10.0
    iv["wind_speed_ms"] = 1.0
    iv["relative_humidity_percent"] = 50.0
    iv.loc[iv.index.hour >= 12, "usable"] = False  # day: 36 of 72 usable
    ins = _insects(["2024-07-01 07:00"])
    counts = analysis.intervalCounts(ins, iv, when="day")
    daily = analysis.dailyTable(counts, iv, minCoverage=0.4, when="day")
    assert np.isclose(daily["coverage"].iloc[0], 0.5)
    assert np.isfinite(daily["n_per_h"].iloc[0])
    daily = analysis.dailyTable(counts, iv, minCoverage=0.4)
    assert np.isclose(daily["coverage"].iloc[0], 36 / 144)
    assert np.isnan(daily["n_per_h"].iloc[0])


def test_hoursFromGaugeRain():
    iv = _intervals(periods=12)
    iv.iloc[5, iv.columns.get_loc("precipitation_duration_s")] = 120.0
    hours = analysis.hoursFromGaugeRain(iv)
    assert hours.iloc[5] == 0
    assert np.isclose(hours.iloc[2], 0.5)
    assert np.isclose(hours.iloc[11], 1.0)
    assert np.isinf(analysis.hoursFromGaugeRain(_intervals(periods=3))).all()


def test_rainFlag_statistics():
    iv = _intervals(periods=144)
    rainy = iv.index[60:66]
    iv.loc[rainy, "precipitation_duration_s"] = 600.0
    iv.loc[rainy, "precipitation_mm"] = 0.5
    iv["rain"] = 0.0
    iv.loc[rainy[:3], "rain"] = 1.0
    iv.loc[iv.index[0], "rain"] = 1.0  # far from rain: false alarm
    flag = analysis.rainFlagStatistics(iv)
    assert np.isclose(flag["hit_rate"], 0.5)
    assert flag["n_rain"] == 6
    assert np.isclose(flag["false_alarm_far"], 1 / flag["n_far"])


def test_matched_sample_needs_both_cameras_and_pairs(config):
    n = config.insects.analysis.minMatchedPairs
    ins = _insects(
        ["2024-07-01 00:00"] * 4,
        camera=["both", "both", "leader", "both"],
        n_matched_pairs=[n, n - 1, 0, n + 5],
        sharp=[True, True, True, False],
    )
    ins = analysis.addSampleFlags(ins, config)
    assert ins["in_volume"].tolist() == [True, False, False, True]
    # blur does not matter for the matched sample
    assert analysis.selectInsects(ins, "matched").sum() == 2


def test_usable_flags_and_analysis_sample():
    config = addict.Dict(
        {
            "insects": {
                "rain": {"denseDrops": 100},
                "analysis": {
                    "sample": "matched",
                    "minMatchedPairs": 3,
                    "excludePeriods": [["2024-07-01 00:20", "2024-07-01 00:40"]],
                },
            }
        }
    )
    iv = _intervals(periods=6).drop(columns="usable")
    iv["leader_n_drops"] = [0, 150, 0, 0, 0, 0]
    iv["follower_n_drops"] = 0
    iv.loc[iv.index[5], "follower_observed"] = False
    iv = analysis.addUsableFlags(iv, config)
    # dense rain (1), excluded (2, 3), one camera only (5)
    assert iv["usable"].tolist() == [True, False, False, False, True, False]
    assert iv["dense_rain"].tolist() == [False, True] + [False] * 4
    ins = _insects(
        iv.index[[0, 0, 1, 2, 4, 5]],
        camera="both",
        n_matched_pairs=[3, 2, 3, 3, 3, 3],
    )
    assert analysis.analysisSample(ins, iv, config).tolist() == [
        True,
        False,
        False,
        False,
        True,
        False,
    ]


def test_concentration(config):
    # one insect of size 0 seen for 1 s (fps matched frames) in one usable interval
    iv = _intervals(periods=1)
    iv["daylight"] = True
    ins = _insects(
        ["2024-07-01 00:00"],
        camera=["both"],
        n_matched_pairs=[config.fps],
        Dmax_median=[0.0],
    )
    ins = analysis.addSampleFlags(ins, config)
    volume = analysis.observationVolume(ins, config).iloc[0]
    # 75 x 75 x 60 mm, slightly less with the camera alignment
    assert 0.3e-3 < volume < 0.35e-3
    conc = analysis.concentration(ins, iv, config)
    assert conc == pytest.approx(1 / volume / 600)


def test_concentration_integrals_fill_gaps(config):
    # 4 daylight intervals, 2 usable; one insect (1 s, size 0) in a usable one
    iv = _intervals(periods=4)
    iv["daylight"] = True
    iv["usable"] = [True, True, False, False]
    ins = _insects(["2024-07-01 00:00"], camera=["both"], n_matched_pairs=[config.fps])
    ins["Dmax_median"] = 0.0
    ins["biomass_mg"] = 2.0
    ins = analysis.addSampleFlags(ins, config)
    volume = analysis.observationVolume(ins, config).iloc[0]
    X = analysis.concentrationIntegrals(
        ins, iv, config, [iv.index[0]], [iv.index[-1] + pd.Timedelta("10min")]
    )
    # observed mean 0.5 / V per interval, times 4 intervals
    assert X["X_day"].iloc[0] == pytest.approx(2 / volume)
    assert X["cover_day"].iloc[0] == 0.5
    assert np.isnan(X["X_night"].iloc[0])
    Xb = analysis.concentrationIntegrals(
        ins, iv, config, [iv.index[0]], [iv.index[-1]], "biomass_mg"
    )
    assert Xb["X_day"].iloc[0] == pytest.approx(3 * 2 * 0.5 / volume)


def test_trap_rate():
    X = np.array([1.0, 2.0, 3.0, 4.0])
    r = analysis.trapRate(5 * X, X, nBoot=50)
    assert r["k"] == pytest.approx(5)
    assert r["r2"] == pytest.approx(1)
    assert r["kLo"] == pytest.approx(5) and r["kHi"] == pytest.approx(5)
    assert np.allclose(r["ratio"], 1)


def test_completeIntervals_fills_missing_days_and_trims_edges():
    index = pd.date_range("2024-07-01", periods=6, freq="10min", name="interval")
    iv = pd.DataFrame(
        {
            "leader_status": "ok",
            "follower_status": "ok",
            "leader_observed": [False, True, True, True, True, False],
            "follower_observed": [False, True, True, True, True, False],
            "n_insects": [0, 1, 2, 0, 3, 0],
        },
        index=index,
    )
    # a missing stretch (no level 3 file) between rows 2 and 3
    iv = iv.drop(index[[2, 3]])
    out = analysis.completeIntervals(iv)
    assert out.index.tolist() == index[1:5].tolist()
    assert out["leader_observed"].tolist() == [True, False, False, True]
    assert out["follower_status"].tolist() == ["ok", "missing", "missing", "ok"]
    assert out["n_insects"].tolist() == [1, 0, 0, 3]


def _focusConfig():
    return addict.Dict(
        {"insects": {"level3": {"minBlur": 100}, "analysis": {"minMatchedPairs": 3}}}
    )


def test_fewPairsShare():
    iv = _intervals(periods=1)
    iv["daylight"] = True
    t0 = iv.index[0]
    ins = _insects(
        [t0] * 4,
        camera=["both", "both", "both", "leader"],
        n_matched_pairs=[10, 6, 2, 0],
    )
    share = analysis.fewPairsShare(ins, iv, _focusConfig(), when="day")
    assert share["insects"] == pytest.approx(0.5)
    assert share["frames"] == pytest.approx(2 / 16)


def test_medianRatioInterval():
    rng = np.random.default_rng(1)
    control = rng.lognormal(0, 0.5, 200)
    values = control[:40] / 3
    ratio, lo, hi = analysis.medianRatioInterval(values, control, 2000)
    assert ratio == pytest.approx(np.median(values) / np.median(control))
    assert lo < ratio < hi
    assert hi < 1
    same = analysis.medianRatioInterval(np.ones(5), np.ones(5), 100)
    assert same == pytest.approx((1, 1, 1))
