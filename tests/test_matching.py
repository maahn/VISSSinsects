"""Matching of tracks with synthetic detections."""

import copy
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from VISSSlib import matching as vmatching
from VISSSlib import tools

from visssinsects import matching
from visssinsects.config import REPO_ROOT, readSettings

FPS = 140.0
T0 = np.datetime64("2024-06-16T12:00:00", "ns")
OFFSET = 100  # follower capture_id minus leader capture_id


@pytest.fixture(scope="module")
def config():
    return readSettings(os.path.join(REPO_ROOT, "config", "auwald_insects.yaml"))


def test_resolve_track_pairs_one_to_one():
    # leader track 0 shares 5 pairs with follower 0 and 2 with follower 1;
    # leader track 1 shares 3 with follower 1 and 1 with follower 0
    leader = [0] * 5 + [0] * 2 + [1] * 3 + [1]
    follower = [0] * 5 + [1] * 2 + [1] * 3 + [0]
    score = np.ones(len(leader))
    res = matching.resolveTrackPairs(leader, follower, score, minMatchedFrames=1)
    assert res.to_dict("list") == {
        "leader_track": [0, 1],
        "follower_track": [0, 1],
        "n_pairs": [5, 3],
    }


def test_resolve_track_pairs_conflict_most_pairs_wins():
    # follower track 0 is claimed by both leader tracks, 4 pairs beat 2
    res = matching.resolveTrackPairs([0] * 4 + [1] * 2, [0] * 6, np.ones(6), 1)
    assert res.to_dict("list") == {
        "leader_track": [0],
        "follower_track": [0],
        "n_pairs": [4],
    }


def test_resolve_track_pairs_min_frames_and_empty():
    res = matching.resolveTrackPairs([0, 0], [0, 0], np.ones(2), minMatchedFrames=3)
    assert len(res) == 0
    assert len(matching.resolveTrackPairs([], [], [], 1)) == 0


def test_resolve_track_pairs_joins_sequential_pieces():
    # follower track 0 is seen while the leader has tracks 0 and 1 one after the other
    # (insect left the leader image and came back), and leader track 2 at the same
    # time as track 0 (another insect)
    leader = [0] * 5 + [1] * 3 + [2] * 3
    follower = [0] * 11
    spans = {
        "leader": {0: (0, 10), 1: (15, 20), 2: (5, 12)},
        "follower": {0: (0, 20)},
    }
    res = matching.resolveTrackPairs(
        leader, follower, np.ones(11), 1, spans=spans, minMatchedFramesJoin=2
    )
    assert sorted(res["leader_track"]) == [0, 1]
    assert set(res["follower_track"]) == {0}
    # one shared pair is not enough to join
    res = matching.resolveTrackPairs(
        [0] * 5 + [1], [0] * 6, np.ones(6), 1, spans=spans, minMatchedFramesJoin=2
    )
    assert res["leader_track"].tolist() == [0]
    # without spans: one to one as before
    res = matching.resolveTrackPairs(leader, follower, np.ones(11), 1)
    assert res["leader_track"].tolist() == [0]


def test_build_insects_counts_each_insect_once():
    matched = pd.DataFrame({"leader_track": [0], "follower_track": [1], "n_pairs": [4]})
    insects = matching.buildInsects([0, 2], [1, 3, 4], matched)
    assert len(insects) == 1 + 1 + 2  # pair + leader only + 2 follower only
    assert list(insects["leader_track"]) == [0, 2, -1, -1]
    assert list(insects["follower_track"]) == [1, -1, 3, 4]


def _dataset(frames, centreX, centreY, trackId, captureOffset=0):
    n = len(frames)
    size = np.full((n, 2), 20, dtype=np.int16)
    centre = np.column_stack([centreX, centreY])
    return xr.Dataset(
        {
            "capture_time": (
                ("pid",),
                T0 + (np.asarray(frames) * 1e9 / FPS).astype("timedelta64[ns]"),
            ),
            "capture_id": (("pid",), np.asarray(frames) + 1000 + captureOffset),
            "position_upperLeft": (
                ("pid", "dim2D"),
                (centre - size / 2).astype(np.int16),
            ),
            "Droi": (("pid", "dim2D"), size),
            "track_id": (("pid",), np.asarray(trackId, dtype=np.int32)),
        },
        coords={"pid": np.arange(n), "dim2D": ["x", "y"]},
    )


def test_match_detections_and_tracks(config):
    interval = pd.Timestamp("2024-06-16 12:00:00")
    rotate, _, _ = tools.getPrevRotationEstimates(interval.to_datetime64(), config)

    # insect A (track 0) is seen by both cameras in frames 0..5, insect B (leader
    # track 1) only by the leader in frames 20..22, insect C (follower track 1) only
    # by the follower in frames 40..42
    framesA = np.arange(6)
    leaderX = np.concatenate([300 + 5 * framesA, [100, 110, 120]])
    followerX = np.concatenate([500 + 3 * framesA, [800, 810, 820]])
    followerY = np.concatenate([400 - 25 * framesA, [600, 600, 600]])
    # follower: A in frames 0..5, C in frames 40..42; leader: A, then B
    fFrames = np.concatenate([framesA, [40, 41, 42]])
    fX = followerX
    fY = followerY
    fTrack = [0] * 6 + [1] * 3
    follower = _dataset(fFrames, fX, fY, fTrack, captureOffset=OFFSET)

    # leader height consistent with the follower through the camera rotation
    Fz = fY[:6]
    Fy = config.frame_width - fX[:6]
    Lz = vmatching.calc_L_z_withOffsets(leaderX[:6], Fy, Fz, **rotate)
    lFrames = np.concatenate([framesA, [20, 21, 22]])
    lY = np.concatenate([Lz, [250, 250, 250]])
    lTrack = [0] * 6 + [1] * 3
    leader = _dataset(lFrames, leaderX, lY, lTrack)

    pairs, offset, estimated = matching.matchDetections(
        leader, follower, config, interval
    )
    assert estimated
    assert offset == OFFSET
    assert len(pairs) == 6
    assert set(pairs["leader_track"]) == {0} and set(pairs["follower_track"]) == {0}

    # matching in blocks of single frames gives the same pairs
    small = copy.deepcopy(config)
    small.insects.matching.blockDetections = 1
    blockPairs, _, _ = matching.matchDetections(leader, follower, small, interval)
    pd.testing.assert_frame_equal(
        blockPairs.sort_values("leader_pid").reset_index(drop=True),
        pairs.sort_values("leader_pid").reset_index(drop=True),
        check_dtype=False,
    )

    tracks = matching.resolveTrackPairs(
        pairs["leader_track"], pairs["follower_track"], pairs["score"], 1
    )
    insects = matching.buildInsects([0, 1], [0, 1], tracks)
    # A once, B once, C once: three insects, not four
    assert len(insects) == 3
    assert insects["n_pairs"].tolist() == [6, 0, 0]


def test_frame_blocks_partition():
    # leader frames 0..9 with two detections each, follower shifted by OFFSET
    lFrames = np.repeat(np.arange(10), 2)
    fFrames = np.concatenate([np.arange(-3, 13), [5, 5]])
    leader = _dataset(lFrames, lFrames, lFrames, lFrames).swap_dims({"pid": "fpid"})
    follower = _dataset(fFrames, fFrames, fFrames, fFrames, captureOffset=OFFSET)
    follower = follower.swap_dims({"pid": "fpid"})
    blocks = list(matching._frameBlocks(leader, follower, OFFSET, 5))
    assert len(blocks) > 1
    lIds = np.concatenate([b[0]["capture_id"].values for b in blocks])
    fIds = np.concatenate([b[1]["capture_id"].values for b in blocks]) - OFFSET
    # every detection in exactly one block
    assert sorted(lIds) == sorted(leader["capture_id"].values)
    assert sorted(fIds) == sorted(follower["capture_id"].values - OFFSET)
    # follower frames are in the block of the leader frame with the same shifted id
    for lBlock, fBlock in blocks:
        lo, hi = lBlock["capture_id"].values.min(), lBlock["capture_id"].values.max()
        inside = fBlock["capture_id"].values - OFFSET
        inLeaderRange = (inside >= lo) & (inside <= hi)
        assert set(inside[inLeaderRange]) <= set(lBlock["capture_id"].values)


def test_match_file_one_camera_only(config, tmp_path):
    """Tracks of a single camera are insects too."""
    config["pathOut"] = str(tmp_path / "{level}")
    interval = pd.Timestamp("2024-06-16 12:00:00")
    dat = _dataset([0, 1, 2], [10, 11, 12], [5, 5, 5], [0, 0, 0])
    dat["track_n_frames"] = (("track",), [3])
    dat = dat.assign_coords(track=[0])
    fname = str(tmp_path / "leader.nc")
    dat.to_netcdf(fname)
    out = matching.matchFile(fname, None, interval, config)
    with xr.open_dataset(out) as ds:
        assert ds.sizes["insect"] == 1
        assert ds["insect_follower_track"].values[0] == -1
        assert ds["insect_leader_track"].values[0] == 0


def test_match_file_without_tracks_removes_old_output(config, tmp_path):
    config["pathOut"] = str(tmp_path / "{level}")
    interval = pd.Timestamp("2024-06-16 12:00:00")
    old = matching.paths.levelFile(config, "level2match", "both", interval)
    os.makedirs(os.path.dirname(old), exist_ok=True)
    open(old, "w").close()
    assert matching.matchFile(None, None, interval, config, skipExisting=False) is None
    assert not os.path.exists(old)
