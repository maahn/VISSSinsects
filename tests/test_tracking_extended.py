"""Tracking over larger gaps, fragments, parallel tracks and stitching over files."""

import os

import numpy as np
import pytest
import xarray as xr

from visssinsects import tracking
from visssinsects.config import REPO_ROOT, readSettings

FPS = 140.0
T0 = np.datetime64("2024-06-16T12:00:00", "ns")
LONG = dict(
    fps=FPS,
    maxFrameGap=140,
    maxJumpPx=200,
    sizeWeight=0.25,
    maxCost=1.0,
    maxDriftPx=150,
    gapWeight=0.3,
)


@pytest.fixture
def config():
    return readSettings(os.path.join(REPO_ROOT, "config", "auwald_insects.yaml"))


def times(frames, start=T0):
    return start + (np.asarray(frames) * 1e9 / FPS).astype("timedelta64[ns]")


def trackLong(frames, xy, area, **kw):
    return tracking.assignTracks(times(frames), xy, area, **{**LONG, **kw})


def box(x, y, w=20, h=20):
    return [x, y, w, h]


def test_bbox_distance():
    assert tracking.bboxDistance(box(0, 0), box(10, 10)) == 0  # overlap
    assert tracking.bboxDistance(box(0, 0), box(20, 0)) == 0  # touching
    assert tracking.bboxDistance(box(0, 0), box(25, 0)) == 5
    assert tracking.bboxDistance(box(0, 0), box(23, 24)) == 5  # (3, 4) apart
    assert tracking.bboxDistance(box(0, 0), box(-40, 0)) == 20


def test_long_gap_needs_compatible_position():
    def xy(d):
        return [[100, 100], [100 + d, 100]]

    # close by after 100 frames (0.7 s): one insect
    assert list(trackLong([0, 100], xy(30), [400.0] * 2)) == [0, 0]
    # 300 px away: another insect, although the limit jumpPx * gap alone would allow it
    assert list(trackLong([0, 100], xy(300), [400.0] * 2)) == [0, 1]
    # too long ago
    assert list(trackLong([0, 141], xy(0), [400.0] * 2)) == [0, 1]
    assert list(trackLong([0, 140], xy(0), [400.0] * 2)) == [0, 0]


def test_drift_cap_applies_to_short_gaps_too():
    xy = [[0, 0], [400, 0]]
    # without the cap 200 px * 4 frames would allow 800 px
    assert list(trackLong([0, 4], xy, [400.0] * 2)) == [0, 1]
    assert list(trackLong([0, 4], xy, [400.0] * 2, maxDriftPx=None)) == [0, 0]


def test_recently_seen_track_preferred_over_old_one():
    # track B was last seen at frame 0, track A at frame 99; the new object at frame 100 is
    # closer to B but the gap penalty makes it continue A
    frames = [0, 99, 100]
    xy = [[100, 100], [160, 100], [110, 100]]
    tid = trackLong(frames, xy, [400.0] * 3)
    # (frame 99 is 60 px from B: the same insect, so make B a separate track explicitly)
    assert len(np.unique(tid)) == 1
    frames = [0, 0, 99, 100]
    xy = [[100, 100], [300, 300], [300, 300], [105, 100]]
    tid = trackLong(frames, xy, [400.0] * 4)
    # frame 99 continues the track at (300, 300) (distance 0, cost 0.3 * 98 / 140)
    # frame 100 is 5 px from track 0 (gap 100) but 205 px from the recent track: track 0
    assert tid[2] == tid[1] and tid[3] == tid[0] and tid[0] != tid[1]


def test_fragments_in_one_frame_are_one_object():
    frames = [0, 0, 1, 1, 2, 2]
    xy = [[100, 100], [125, 100], [101, 100], [126, 100], [102, 100], [127, 100]]
    boxes = [box(90, 90), box(115, 90)] * 3  # 5 px apart
    area = [300.0, 100.0] * 3
    tid = trackLong(frames, xy, area, bbox=boxes, mergeDistancePx=10)
    assert len(np.unique(tid)) == 1
    # without merging the second piece is a second insect
    assert len(np.unique(trackLong(frames, xy, area))) == 2
    # pieces further apart than the merge distance stay apart
    boxes = [box(90, 90), box(140, 90)] * 3
    tid = trackLong(frames, xy, area, bbox=boxes, mergeDistancePx=10)
    assert len(np.unique(tid)) == 2


def test_merge_distance_needs_boxes():
    with pytest.raises(ValueError):
        trackLong([0], [[1, 1]], [1.0], mergeDistancePx=10)


def test_fragment_centroid_is_area_weighted():
    frames = [0, 0, 1]
    xy = [[100, 100], [140, 100], [102, 100]]
    boxes = [box(90, 90), box(130, 90), box(92, 90)]
    tid = trackLong(
        frames,
        xy,
        [900.0, 100.0, 1000.0],
        bbox=boxes,
        mergeDistancePx=25,
        maxDriftPx=10,
    )
    # weighted centroid x = 104 is 2 px from the next detection (limit 10 px)
    assert len(np.unique(tid)) == 1


def parallel(frames, trk, xy):
    return tracking.mergeParallelTracks(
        np.asarray(trk), times(frames), np.asarray(xy, dtype=float), FPS, 3, 0.5, 100
    )


def test_parallel_tracks_are_merged():
    n = 10
    frames = np.tile(np.arange(n), 2)
    trk = np.repeat([0, 1], n)
    x = 100 + 5 * np.arange(n)
    xy = np.vstack(
        [np.column_stack([x, np.full(n, 300)]), np.column_stack([x, np.full(n, 350)])]
    )
    assert list(np.unique(parallel(frames, trk, xy))) == [0]


def test_parallel_tracks_far_apart_or_short_overlap_are_kept():
    n = 10
    frames = np.tile(np.arange(n), 2)
    trk = np.repeat([0, 1], n)
    near = np.column_stack([100 + 5 * np.arange(n), np.full(n, 300)])
    # two insects 400 px apart in the same frames
    assert (
        len(np.unique(parallel(frames, trk, np.vstack([near, near + [0, 400]])))) == 2
    )
    # tracks sharing only 2 frames
    frames = np.r_[np.arange(10), np.arange(8, 18)]
    assert len(np.unique(parallel(frames, trk, np.vstack([near, near + [0, 40]])))) == 2
    # a short track inside a long one: merged if close, not if far (share 4 of 4 frames)
    frames = np.r_[np.arange(30), np.arange(4)]
    trk = np.r_[np.zeros(30, int), np.ones(4, int)]
    long = np.column_stack([np.arange(30) * 2.0, np.zeros(30)])
    assert len(np.unique(parallel(frames, trk, np.vstack([long, [[0, 40]] * 4])))) == 1
    assert len(np.unique(parallel(frames, trk, np.vstack([long, [[0, 500]] * 4])))) == 2
    # shares 3 of 20 frames only (15 %)
    frames = np.r_[np.arange(20), np.arange(17, 37)]
    trk = np.repeat([0, 1], 20)
    xy = np.vstack([np.zeros((20, 2)), np.full((20, 2), 30.0)])
    assert len(np.unique(parallel(frames, trk, xy))) == 2


def test_parallel_merge_ids_follow_start_time():
    frames = [5, 6, 7, 8, 0, 1, 2, 3, 4]
    trk = [7, 7, 7, 7, 3, 3, 3, 3, 3]
    assert list(parallel(frames, trk, [[0, 0]] * 9)) == [1, 1, 1, 1, 0, 0, 0, 0, 0]


def levelFiles(config, tmp_path, role, parts):
    """Write level2track files (via trackDataset) for consecutive files.

    parts: list of (stamp, start time, frames, xy)."""
    names = []
    for stamp, start, frames, xy in parts:
        n = len(frames)
        xy = np.asarray(xy, dtype=float)
        dat = xr.Dataset(
            {
                "capture_time": (("pid",), times(frames, np.datetime64(start, "ns"))),
                "position_centroid": (("pid", "dim2D"), xy),
                "position_upperLeft": (("pid", "dim2D"), xy - 10),
                "Droi": (("pid", "dim2D"), np.full((n, 2), 20.0)),
                "area": (("pid",), np.full(n, 300.0)),
            },
            coords={"pid": np.arange(n), "dim2D": ["x", "y"]},
        )
        out = tracking.trackDataset(dat, config, role, stamp)
        fname = str(tmp_path / f"level2track_V0_x_{role}_{stamp}.nc")
        out.to_netcdf(fname)
        names.append(fname)
    return names


def test_track_dataset_adds_global_id(config, tmp_path):
    fnames = levelFiles(
        config,
        tmp_path,
        "leader",
        [
            (
                "20240616-120000",
                "2024-06-16T12:00:00",
                [0, 1, 2, 500],
                [[10, 10]] * 3 + [[900, 500]],
            )
        ],
    )
    with xr.open_dataset(fnames[0]) as ds:
        assert ds["track_global"].values.tolist() == [
            "20240616-120000_leader_0",
            "20240616-120000_leader_1",
        ]


def test_track_dataset_merges_fragments(config, tmp_path):
    # two pieces 3 px apart in every frame: one track
    frames = np.repeat(np.arange(5), 2)
    xy = np.column_stack([np.tile([100.0, 125.0], 5), np.full(10, 100.0)])
    fnames = levelFiles(
        config,
        tmp_path,
        "leader",
        [("20240616-120000", "2024-06-16T12:00:00", frames, xy)],
    )
    with xr.open_dataset(fnames[0]) as ds:
        assert ds.sizes["track"] == 1
        assert int(ds["track_n_detections"]) == 10
        assert int(ds["track_n_frames"]) == 5


def test_stitch_files_joins_tracks_over_the_boundary(config, tmp_path):
    # file 1 ends with an insect at (500, 500) 20 frames before 12:10:00, file 2 continues 24 frames
    # later at (520, 510); a second insect appears elsewhere in file 2
    end = 600 * 140 - 20
    fnames = levelFiles(
        config,
        tmp_path,
        "leader",
        [
            (
                "20240616-120000",
                "2024-06-16T12:00:00",
                [10, 11, end - 1, end],
                [[50, 50]] * 2 + [[500, 500]] * 2,
            ),
            (
                "20240616-121000",
                "2024-06-16T12:10:00",
                [0, 1, 2, 3, 400, 401],
                [[520, 510]] * 4 + [[50, 900]] * 2,
            ),
        ],
    )
    assert tracking.stitchFiles(fnames, config, "leader") == 1
    with xr.open_dataset(fnames[0]) as a, xr.open_dataset(fnames[1]) as b:
        assert a["track_global"].values.tolist() == [
            "20240616-120000_leader_0",
            "20240616-120000_leader_1",
        ]
        assert b["track_global"].values.tolist() == [
            "20240616-120000_leader_1",
            "20240616-121000_leader_1",
        ]
    # a second run gives the same result
    assert tracking.stitchFiles(fnames, config, "leader") == 1


def test_stitch_files_chain_over_three_files(config, tmp_path):
    end = 600 * 140 - 5
    parts = [
        ("20240616-120000", "2024-06-16T12:00:00", [end], [[500, 500]]),
        (
            "20240616-121000",
            "2024-06-16T12:10:00",
            np.arange(0, 600 * 140, 100),
            [[505, 500]] * len(np.arange(0, 600 * 140, 100)),
        ),
        ("20240616-122000", "2024-06-16T12:20:00", [0, 1], [[510, 500]] * 2),
    ]
    fnames = levelFiles(config, tmp_path, "follower", parts)
    assert tracking.stitchFiles(fnames, config, "follower") == 2
    for fname in fnames[1:]:
        with xr.open_dataset(fname) as ds:
            assert ds["track_global"].values.tolist() == ["20240616-120000_follower_0"]


def test_stitch_files_rejects_far_positions_and_long_gaps(config, tmp_path):
    end = 600 * 140 - 1
    # far apart
    fnames = levelFiles(
        config,
        tmp_path,
        "follower",
        [
            (
                "20240616-120000",
                "2024-06-16T12:00:00",
                [end - 2, end],
                [[500, 500]] * 2,
            ),
            ("20240616-121000", "2024-06-16T12:10:00", [0, 1], [[900, 100]] * 2),
        ],
    )
    assert tracking.stitchFiles(fnames, config, "follower") == 0
    # same position, but 300 frames after the boundary
    fnames = levelFiles(
        config,
        tmp_path,
        "follower",
        [
            (
                "20240616-120000",
                "2024-06-16T12:00:00",
                [end - 2, end],
                [[500, 500]] * 2,
            ),
            ("20240616-121000", "2024-06-16T12:10:00", [300, 301], [[500, 500]] * 2),
        ],
    )
    assert tracking.stitchFiles(fnames, config, "follower") == 0
    # switched off
    fnames = levelFiles(
        config,
        tmp_path,
        "follower",
        [
            ("20240616-120000", "2024-06-16T12:00:00", [end], [[500, 500]]),
            ("20240616-121000", "2024-06-16T12:10:00", [1], [[500, 500]]),
        ],
    )
    assert tracking.stitchFiles(fnames, config, "follower") == 1
    config.insects.tracking.stitchFiles = False
    assert tracking.stitchFiles(fnames, config, "follower") == 0
    with xr.open_dataset(fnames[1]) as ds:
        assert ds["track_global"].values.tolist() == ["20240616-121000_follower_0"]


def test_track_file_without_detections_removes_old_output(config, tmp_path):
    """An empty new detection must not leave the track file of an earlier run."""
    from visssinsects import paths

    config["pathOut"] = str(tmp_path / "{level}")
    stamp = "20240616-120000"
    detect = tmp_path / f"level1detect_V1.2_x_leader_{stamp}.nc"
    xr.Dataset(coords={"pid": np.array([], dtype=int)}).to_netcdf(detect)
    old = paths.levelFile(config, "level2track", config["leader"], stamp)
    os.makedirs(os.path.dirname(old), exist_ok=True)
    open(old, "w").close()
    assert tracking.trackFile(str(detect), config, "leader", skipExisting=False) is None
    assert not os.path.exists(old)
