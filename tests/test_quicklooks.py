"""Tests for the insect quicklook helpers."""

import pandas as pd
import pytest

from visssinsects.config import REPO_ROOT, readSettings
from visssinsects.quicklooks import _pickDetection, insectClass


@pytest.fixture(scope="module")
def config():
    return readSettings(f"{REPO_ROOT}/config/auwald_insects.yaml")


def test_insect_class(config):
    n = config.insects.analysis.minMatchedPairs
    insects = pd.DataFrame(
        {
            "enough_frames": [True, True, False, False],
            "camera": ["both", "both", "leader", "both"],
            "n_matched_pairs": [n, n - 1, 0, n],
        }
    )
    # the matched sample does not need the level 3 frame minimum
    assert insectClass(insects, config).tolist() == [
        "matched",
        ">= minFrames",
        "< minFrames",
        "matched",
    ]


def test_pick_sharpest_over_tracks():
    best = pd.DataFrame(
        {"pid": [1, 2], "blur": [10.0, 300.0], "Dmax": [20, 20], "archive": ["a", "b"]},
        index=pd.Index(["t1", "t2"], name="track_global"),
    )
    assert _pickDetection("t1;t2", best)["pid"] == 2
    assert _pickDetection("", best) is None
    assert _pickDetection("t3", best) is None


def test_sample_insects_balances_classes(config):
    from visssinsects.quicklooks_grouping import sampleInsects

    n = 20
    insects = pd.DataFrame(
        {
            "enough_frames": [True] * 12 + [False] * 8,
            "camera": ["both"] * 2 + ["leader"] * 18,
            "n_matched_pairs": [config.insects.analysis.minMatchedPairs] * 2 + [0] * 18,
            "start_time": pd.date_range("2024-06-16", periods=n, freq="1min")[::-1],
        }
    )
    sample = sampleInsects(insects, 9, config)
    counts = sample["class"].value_counts()
    # 2 matched insects only: their missing share goes to the other classes
    assert counts["matched"] == 2
    assert counts.sum() == 9
    assert sample["start_time"].is_monotonic_increasing


def test_track_frames_and_crop_indices():
    import numpy as np

    from visssinsects.quicklooks_grouping import cropIndices, trackFrames

    t0 = np.datetime64("2024-06-16T12:00:00", "ns")
    step = np.timedelta64(int(1e9 / 140), "ns")
    frame = np.array([0, 1, 1, 2, 30, 31])
    det = pd.DataFrame(
        {
            "capture_time": t0 + frame * step,
            "Dmax": [10, 10, 20, 10, 10, 10],
            "pid": np.arange(6),
        }
    )
    frames = trackFrames(det, 140)
    # one detection per frame, the largest
    assert frames["frame"].tolist() == [0, 1, 2, 30, 31]
    assert frames["pid"].tolist() == [0, 2, 3, 4, 5]
    assert frames["gap"].tolist() == [0, 1, 1, 28, 1]
    # 2 evenly spread rows plus the two around the largest gap
    assert cropIndices(frames["gap"].values, 2).tolist() == [0, 2, 3, 4]
