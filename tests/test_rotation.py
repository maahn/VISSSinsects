"""Camera alignment fit with synthetic pairs."""

import copy
import os

import numpy as np
import pandas as pd
import pytest
from VISSSlib import matching as vmatching

from visssinsects import rotation
from visssinsects.config import REPO_ROOT, readSettings


@pytest.fixture(scope="module")
def config():
    return readSettings(os.path.join(REPO_ROOT, "config", "auwald_insects.yaml"))


def syntheticPairs(config, truth, n=300, noise=0.5, seed=1):
    rng = np.random.default_rng(seed)
    w, h = 20, 16
    Lx = rng.uniform(100, 1100, n)
    Fx = rng.uniform(100, 1100, n)
    Fz = rng.uniform(100, 900, n)
    Fy = config.frame_width - Fx
    Lz = vmatching.calc_L_z_withOffsets(Lx, Fy, Fz, **truth)
    Lz = Lz + rng.normal(0, noise, n)
    return pd.DataFrame(
        {
            "L_x0": Lx - w / 2,
            "L_y0": Lz - h / 2,
            "L_w": w,
            "L_h": h,
            "F_x0": Fx - w / 2,
            "F_y0": Fz - h / 2,
            "F_w": w,
            "F_h": h,
            "interval": pd.Timestamp("2024-07-14"),
            "leader_track": np.arange(n),
            "follower_track": np.arange(n),
            "score": 1.0,
        }
    )


def test_zResidual_zero_for_true_rotation(config):
    truth = {"camera_phi": 0.6, "camera_theta": 0.8, "camera_Ofz": 47.0}
    pairs = syntheticPairs(config, truth, noise=0.0)
    assert np.abs(rotation.zResidual(pairs, truth, config)).max() < 1e-6


def test_fit_recovers_shifted_alignment_and_drops_outliers(config):
    truth = {"camera_phi": 0.62, "camera_theta": 0.79, "camera_Ofz": 46.8}
    prior = {"camera_phi": 0.50, "camera_theta": 0.85, "camera_Ofz": 61.0}
    pairs = syntheticPairs(config, truth)
    # 5 % wrong pairs
    pairs.loc[:14, "L_y0"] += 80
    rotate, err, used = rotation.fitRotation(pairs, prior, config)
    assert rotate["camera_Ofz"] == pytest.approx(truth["camera_Ofz"], abs=1.0)
    assert rotate["camera_phi"] == pytest.approx(truth["camera_phi"], abs=0.05)
    assert rotate["camera_theta"] == pytest.approx(truth["camera_theta"], abs=0.05)
    assert len(used) <= len(pairs) - 15


def test_selectPairs_limits_pairs_per_track(config):
    settings = copy.deepcopy(config.insects.rotation)
    settings.maxPairsPerTrack = 2
    settings.nSamples = 100
    pairs = pd.DataFrame(
        {
            "interval": pd.Timestamp("2024-07-14"),
            "leader_track": [0] * 10 + [1] * 3,
            "follower_track": [0] * 10 + [1] * 3,
        }
    )
    sel = rotation.selectPairs(pairs, settings)
    assert sel.groupby("leader_track").size().tolist() == [2, 2]


def test_estimates_are_added_to_config(config, tmp_path):
    import yaml

    cfg = copy.deepcopy(config)
    cfg["pathOut"] = str(tmp_path / "{level}")
    est = {
        "time": "20240714-000000",
        "accepted": True,
        "transformation": {"camera_phi": 0.6, "camera_theta": 0.8, "camera_Ofz": 47.0},
        "transformation_err": {
            "camera_phi": 0.01,
            "camera_theta": 0.01,
            "camera_Ofz": 0.2,
        },
    }
    os.makedirs(rotation.rotationDir(cfg))
    with open(rotation.rotationFile(cfg, "20240714"), "w") as f:
        yaml.safe_dump(est, f)
    rejected = dict(est, time="20240715-000000", accepted=False)
    with open(rotation.rotationFile(cfg, "20240715"), "w") as f:
        yaml.safe_dump(rejected, f)
    assert list(rotation.readEstimates(cfg)) == ["20240714-000000"]
