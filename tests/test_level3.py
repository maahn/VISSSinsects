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
