"""Tracking with synthetic detections."""

import numpy as np
import pandas as pd
import pytest

from visssinsects import tracking

FPS = 140.0
PARAMS = dict(fps=FPS, maxFrameGap=5, maxJumpPx=200, sizeWeight=0.25, maxCost=1.0)
T0 = np.datetime64("2024-06-16T12:00:00", "ns")


def times(frames):
    """Capture times of frame numbers."""
    return T0 + (np.asarray(frames) * 1e9 / FPS).astype("timedelta64[ns]")


def track(frames, xy, area):
    return tracking.assignTracks(times(frames), xy, area, **PARAMS)


def test_single_insect_with_gap():
    # gap of 4 frames (<= 5) is bridged, even with a big jump of the centroid
    frames = [0, 1, 2, 6, 7, 8]
    xy = [[100, 100], [110, 105], [120, 110], [300, 400], [310, 400], [320, 410]]
    tid = track(frames, xy, [500.0] * 6)
    assert np.all(tid == 0)


def test_new_insect_after_long_gap():
    frames = [0, 1, 2, 3, 20, 21, 22]
    xy = [[100, 100]] * 4 + [[105, 100]] * 3
    tid = track(frames, xy, [500.0] * 7)
    assert list(tid) == [0, 0, 0, 0, 1, 1, 1]


def test_gap_of_exactly_max_and_one_more():
    xy = [[100, 100], [100, 100]]
    assert list(track([0, 5], xy, [400.0, 400.0])) == [0, 0]
    assert list(track([0, 6], xy, [400.0, 400.0])) == [0, 1]


def test_two_simultaneous_insects_crossing():
    # a small insect moves right, a large one moves left; they cross at frame 10
    frames = np.repeat(np.arange(21), 2)
    n = np.arange(21)
    small = np.column_stack([300 + 10 * (n - 10), 300 + 0 * n])
    large = np.column_stack([300 - 10 * (n - 10), 302 + 0 * n])
    xy = np.empty((42, 2))
    xy[0::2] = small
    xy[1::2] = large
    area = np.tile([200.0, 2000.0], 21)
    tid = track(frames, xy, area)
    assert len(np.unique(tid)) == 2
    # the size term keeps identities through the crossing
    assert len(np.unique(tid[0::2])) == 1
    assert len(np.unique(tid[1::2])) == 1
    assert tid[0] != tid[1]


def test_second_insect_appears_in_same_frame():
    frames = [0, 1, 2, 3, 3, 4, 4]
    xy = [
        [100, 100],
        [101, 100],
        [102, 100],
        [103, 100],
        [900, 500],
        [104, 100],
        [901, 500],
    ]
    area = [500, 500, 500, 500, 480, 500, 480]
    tid = track(frames, xy, area)
    assert list(tid) == [0, 0, 0, 0, 1, 0, 1]


def test_jump_too_large_starts_new_track_when_ambiguous():
    # two tracks open, one detection far from both
    frames = [0, 0, 1]
    xy = [[100, 100], [200, 100], [1000, 700]]
    tid = track(frames, xy, [500.0, 500.0, 500.0])
    assert len(np.unique(tid)) == 3


def test_input_order_does_not_matter():
    frames = np.array([5, 0, 1, 20, 6])
    xy = np.array([[10, 10], [10, 10], [10, 10], [10, 10], [10, 10]], dtype=float)
    tid = track(frames, xy, np.full(5, 100.0))
    assert tid[1] == tid[2] == tid[0] == tid[4] == 0
    assert tid[3] == 1


def test_empty():
    assert len(track([], np.zeros((0, 2)), [])) == 0


def test_summary():
    frames = [0, 1, 1, 20]
    tid = np.array([0, 0, 1, 2])
    summary = tracking.trackSummary(times(frames), tid)
    assert list(summary["track_n_detections"]) == [2, 1, 1]
    assert list(summary["track_n_frames"]) == [2, 1, 1]
    assert summary.loc[0, "track_end_time"] == times([1])[0]
