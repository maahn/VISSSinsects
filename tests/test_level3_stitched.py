"""Level 3: insects whose tracks continue over file boundaries are counted once."""

import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from visssinsects import level3
from visssinsects.config import REPO_ROOT, readSettings


@pytest.fixture(scope="module")
def config():
    return readSettings(os.path.join(REPO_ROOT, "config", "auwald_insects.yaml"))


def test_components_join_rows_with_common_keys():
    keys = [
        ["leader:a", "follower:x"],
        ["follower:y"],
        ["leader:a"],
        ["follower:y", "leader:b"],
        [],
    ]
    assert level3._components(keys) == [[0, 2], [1, 3], [4]]


def trackFile(tmp_path, name, start, tracks):
    """level2track file; tracks: list of (global id, n detections)."""
    time, trk, glob = [], [], []
    for number, (gid, n) in enumerate(tracks):
        time += list(start + np.arange(n) * np.timedelta64(7, "ms"))
        trk += [number] * n
        glob.append(gid)
    n = len(time)
    ds = xr.Dataset(
        {
            "Dmax": (("pid",), np.full(n, 100.0)),
            "area": (("pid",), np.full(n, 5000.0)),
            "blur": (("pid",), np.full(n, 150.0)),
            "FWL": (("pid",), np.full(n, 5.0)),
            "body_length": (("pid",), np.full(n, 2.0)),
            "capture_time": (("pid",), np.array(time, dtype="datetime64[ns]")),
            "track_id": (("pid",), np.array(trk)),
            "track_n_frames": (("track",), [t[1] for t in tracks]),
            "track_global": (("track",), np.array(glob, dtype=object)),
        },
        coords={"track": np.arange(len(tracks))},
    )
    fname = str(tmp_path / name)
    ds.to_netcdf(fname)
    return fname


def matchFile(tmp_path, name, rows):
    """rows: (leader track, follower track, n_pairs)."""
    ds = xr.Dataset(
        {
            "insect_leader_track": (("insect",), [r[0] for r in rows]),
            "insect_follower_track": (("insect",), [r[1] for r in rows]),
            "insect_n_pairs": (("insect",), [r[2] for r in rows]),
        }
    )
    fname = str(tmp_path / name)
    ds.to_netcdf(fname)
    return fname


def test_insect_table_joins_stitched_tracks(config, tmp_path):
    t1 = np.datetime64("2024-06-16T12:09:59.5", "ns")
    t2 = np.datetime64("2024-06-16T12:10:00.5", "ns")
    # interval 1: insect seen by both cameras (leader track 0, follower track 0)
    # interval 2: the leader track continues (not matched there), the follower has a
    # different track (new insect) and one more leader track
    l1 = trackFile(tmp_path, "l1.nc", t1, [("20240616-120000_leader_0", 4)])
    f1 = trackFile(tmp_path, "f1.nc", t1, [("20240616-120000_follower_0", 5)])
    l2 = trackFile(
        tmp_path,
        "l2.nc",
        t2,
        [("20240616-120000_leader_0", 3), ("20240616-121000_leader_1", 8)],
    )
    f2 = trackFile(tmp_path, "f2.nc", t2, [("20240616-121000_follower_0", 6)])
    m1 = matchFile(tmp_path, "m1.nc", [(0, 0, 4)])
    m2 = matchFile(tmp_path, "m2.nc", [(-1, 0, 0), (0, -1, 0), (1, -1, 0)])
    i1, i2 = pd.Timestamp("2024-06-16 12:00:00"), pd.Timestamp("2024-06-16 12:10:00")
    table = level3.insectTable({i1: (m1, l1, f1), i2: (m2, l2, f2)}, config)
    # 3 insects: the stitched leader + follower one, a follower-only, a leader-only
    assert len(table) == 3
    first = table[table.leader_track == "20240616-120000_leader_0"].iloc[0]
    assert first["camera"] == "both" and first["matched"]
    assert first["n_frames_leader"] == 7  # 4 + 3 frames in the two files
    assert first["n_frames_follower"] == 5
    assert first["n_frames"] == 7
    assert first["interval_start"] == i1
    assert first["n_matched_pairs"] == 4
    only = table[table.camera != "both"]
    assert sorted(only["camera"]) == ["follower", "leader"]
    assert (only["interval_start"] == i2).all()
    assert table["insect_id"].is_unique
    assert table["insect_id"].str.startswith("20240616-12").all()
    assert table["enough_frames"].tolist().count(True) == 2  # 7 and 8 frames
