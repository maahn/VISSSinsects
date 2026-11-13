"""Tests for the insect quicklook helpers."""

import pandas as pd

from visssinsects.quicklooks import _pickDetection, insectClass


def test_insect_class():
    insects = pd.DataFrame(
        {"enough_frames": [True, True, False], "sharp": [True, False, True]}
    )
    assert insectClass(insects).tolist() == [
        "sharp, >= minFrames",
        ">= minFrames",
        "< minFrames",
    ]


def test_pick_sharpest_over_tracks():
    best = pd.DataFrame(
        {"pid": [1, 2], "blur": [10.0, 300.0], "Dmax": [20, 20], "archive": ["a", "b"]},
        index=pd.Index(["t1", "t2"], name="track_global"),
    )
    assert _pickDetection("t1;t2", best)["pid"] == 2
    assert _pickDetection("", best) is None
    assert _pickDetection("t3", best) is None
