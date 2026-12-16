"""Level 3 features with synthetic detections."""

import os

import numpy as np
import pytest
import xarray as xr

from visssinsects import level3
from visssinsects.config import REPO_ROOT, readSettings


@pytest.fixture(scope="module")
def config():
    cfg = readSettings(os.path.join(REPO_ROOT, "config", "auwald_insects.yaml"))
    # the tests below check the maximum; quantiles are tested separately
    cfg.insects.level3.lengthQuantile = 1.0
    # the tests below check the FWL of the body/wing split; leg-free FWL is tested
    # separately
    cfg.insects.level3.fwlSource = "split"
    return cfg


def detections(FWL, bodyLength, blur=150.0, Dmax=200.0, area=5000.0):
    n = len(FWL)
    return xr.Dataset(
        {
            "Dmax": (("pid",), np.full(n, Dmax)),
            "area": (("pid",), np.full(n, area)),
            "blur": (("pid",), np.full(n, blur)),
            "FWL": (("pid",), np.asarray(FWL, dtype=float)),
            "body_length": (("pid",), np.asarray(bodyLength, dtype=float)),
            "capture_time": (
                ("pid",),
                np.datetime64("2024-06-16T12:00:00", "ns")
                + np.arange(n) * np.timedelta64(7, "ms"),
            ),
        }
    )


def test_biomass_formula_and_no_default(config):
    # ln W = 1.89329 ln(5) - 2.40998
    assert level3.biomass(5.0, config) == pytest.approx(
        np.exp(1.89329 * np.log(5.0) - 2.40998)
    )
    res = level3.biomass(np.array([np.nan, 0.0, 5.0]), config)
    assert np.isnan(res[0]) and np.isnan(res[1]) and np.isfinite(res[2])


def test_features_max_over_finite_values(config):
    det = detections([np.nan, 4.0, 6.0, 30.0], [np.nan, 2.0, 3.0, np.nan])
    feat = level3.insectFeatures([det], [4], config)
    assert feat["FWL"] == 6.0  # 30 mm is above maxFWL
    assert feat["body_length"] == 3.0
    assert feat["biomass_mg"] == pytest.approx(level3.biomass(6.0, config))
    # slope in px/um: 200 px = 11.8 mm
    mmPerPx = 1e-3 / config.calibration.slope
    assert feat["Dmax_max"] == pytest.approx(200 * mmPerPx)
    assert feat["Dmax_max"] == pytest.approx(11.76, abs=0.01)
    assert feat["area_median"] == pytest.approx(5000 * mmPerPx**2)
    assert not feat["enough_frames"]
    assert feat["sharp"]


def test_features_without_fwl_has_no_biomass(config):
    det = detections([np.nan] * 8, [np.nan] * 8, blur=1.0)
    feat = level3.insectFeatures([det], [8], config)
    assert np.isnan(feat["FWL"]) and np.isnan(feat["biomass_mg"])
    assert np.isnan(feat["body_length"])
    assert feat["enough_frames"]
    assert not feat["sharp"]


def test_features_two_cameras_use_max_frames(config):
    a = detections([3.0, 3.0], [1.0, 1.0])
    b = detections([5.0] * 7, [2.0] * 7)
    feat = level3.insectFeatures([a, b], [2, 7], config)
    assert feat["n_frames"] == 7 and feat["enough_frames"]


def test_features_size_from_sharper_camera(config):
    # follower sharper: its sizes are used, the leader's blurred values are ignored
    lead = detections([6.0] * 5, [3.0] * 5, blur=40.0, Dmax=150.0)
    follow = detections([4.0] * 5, [2.0] * 5, blur=800.0, Dmax=100.0)
    feat = level3.insectFeatures([lead, follow], [5, 5], config, ["leader", "follower"])
    assert feat["FWL"] == 4.0 and feat["body_length"] == 2.0
    assert feat["Dmax_max"] == pytest.approx(100 * 1e-3 / config.calibration.slope)
    assert feat["size_camera"] == "follower"
    assert feat["blur_median"] == 800.0 and feat["sharp"]
    assert feat["blur_leader"] == 40.0 and feat["blur_follower"] == 800.0
    # a follower-only insect
    only = level3.insectFeatures([follow], [5], config, ["follower"])
    assert only["size_camera"] == "follower" and np.isnan(only["blur_leader"])


def test_features_reject_lengths_above_dmax(config):
    # Dmax 50 px = 2.9 mm: body length 5 mm and FWL 4 mm are impossible
    det = detections([2.0, 4.0], [1.5, 5.0], Dmax=50.0)
    feat = level3.insectFeatures([det], [2], config)
    assert feat["FWL"] == 2.0
    assert feat["body_length"] == 1.5


def test_lengthStatistic():
    values = np.array([1.0, 2.0, 3.0, 10.0])
    assert level3.lengthStatistic(values, 1.0) == 10.0
    assert level3.lengthStatistic(values, 0.5) == pytest.approx(2.5)
    assert np.isnan(level3.lengthStatistic(np.array([]), 0.75))


def test_features_length_quantile(config):
    import copy

    det = detections([1.0, 2.0, 3.0, 10.0], [1.0, 1.0, 1.0, 1.0])
    cfg = copy.deepcopy(config)
    cfg.insects.level3.lengthQuantile = 0.5
    feat = level3.insectFeatures([det], [4], cfg)
    assert feat["FWL"] == pytest.approx(2.5)
    assert feat["n_FWL"] == 4
    assert level3.insectFeatures([det], [4], config)["FWL"] == 10.0


@pytest.fixture
def legfreeConfig(config):
    config.insects.level3.fwlSource = "legfree"
    yield config
    config.insects.level3.fwlSource = "split"


def test_legfree_fwl_median_without_fragments_and_leg_pieces(legfreeConfig):
    cfg = legfreeConfig
    mmPerPx = 1e-3 / cfg.calibration.slope
    Dmax = np.array([60.0, 60.0, 60.0, 60.0, 20.0, 60.0])  # px; 20 px: fragment
    legFree = np.array([2.0, 2.2, 2.4, np.nan, 1.0, 0.5])  # mm; 0.5 mm: leg piece
    det = detections([np.nan] * 6, [np.nan] * 6, Dmax=60.0)
    det["Dmax"] = (("pid",), Dmax)
    det["length_legfree"] = (("pid",), legFree)
    assert 0.5 < cfg.insects.level3.legFree.legPieceFraction * 60 * mmPerPx
    feat = level3.insectFeatures([det], [6], cfg)
    assert feat["length_legfree"] == pytest.approx(2.2)
    assert feat["n_legfree"] == 3 and feat["n_FWL"] == 3
    assert feat["FWL"] == pytest.approx(2.2 / cfg.insects.level3.legFree.toFWL)
    assert feat["biomass_mg"] == pytest.approx(level3.biomass(feat["FWL"], cfg))
    assert np.isnan(feat["FWL_split"]) and feat["n_FWL_split"] == 0


def test_legfree_missing_variable_gives_nan(legfreeConfig):
    cfg = legfreeConfig
    feat = level3.insectFeatures([detections([2.0, 3.0], [1.0, 1.0])], [2], cfg)
    assert np.isnan(feat["FWL"]) and np.isnan(feat["biomass_mg"])
    assert feat["FWL_split"] == 3.0


def test_track_fill():
    t0 = np.datetime64("2024-06-16T12:00:00", "ns")
    step = np.timedelta64(round(1e9 / 140), "ns")
    # every frame, a fragment twice in one frame
    every = t0 + np.array([0, 1, 1, 2, 3]) * step
    assert level3.trackFill(every, 140) == pytest.approx(1.0)
    # 3 of 101 frames: a chain over gaps
    sparse = t0 + np.array([0, 40, 100]) * step
    assert level3.trackFill(sparse, 140) == pytest.approx(3 / 101)
    assert np.isnan(level3.trackFill(np.array([], dtype="datetime64[ns]"), 140))


def test_track_adjacency():
    t0 = np.datetime64("2024-06-16T12:00:00", "ns")
    step = np.timedelta64(round(1e9 / 140), "ns")
    # two runs of 5 frames with a gap of 100 frames: low fill, but all adjacent
    runs = t0 + np.concatenate([np.arange(5), 105 + np.arange(5)]) * step
    assert level3.trackFill(runs, 140) < 0.2
    assert level3.trackAdjacency(runs, 140) == pytest.approx(1.0)
    # isolated drops, one pair of adjacent frames, a fragment twice in one frame
    chain = t0 + np.array([0, 20, 20, 21, 60, 100]) * step
    assert level3.trackAdjacency(chain, 140) == pytest.approx(2 / 5)
    assert level3.trackAdjacency(t0 + np.array([0]) * step, 140) == 0.0
    assert np.isnan(level3.trackAdjacency(np.array([], dtype="datetime64[ns]"), 140))


def test_features_track_fill_per_part(config):
    # two parts of one camera far apart: the fill of the best part, not of the union
    det = detections([1.0] * 6, [1.0] * 6)
    times = det["capture_time"].values.copy()
    times[3:] += np.timedelta64(10, "s")
    det["capture_time"] = (("pid",), times)
    det["track_part"] = (("pid",), np.array([0, 0, 0, 1, 1, 1]))
    feat = level3.insectFeatures([det], [6], config)
    assert feat["track_fill"] == pytest.approx(1.0)
    assert feat["track_adjacency"] == pytest.approx(1.0)
    del det["track_part"]
    assert level3.insectFeatures([det], [6], config)["track_fill"] < 0.01
