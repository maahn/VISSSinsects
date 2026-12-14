"""Tests for listing product files by day directory or by interval."""

import os

import addict

from visssinsects import paths


def _touch(config, level, camera, stamp):
    fname = paths.levelFile(config, level, camera, stamp)
    import os

    os.makedirs(os.path.dirname(fname), exist_ok=True)
    open(fname, "w").close()
    return fname


def test_file_before_midnight_belongs_to_next_day(tmp_path):
    config = addict.Dict(pathOut=str(tmp_path / "{level}"), site="test")
    late = _touch(config, "level2track", "cam", "20240615-235959")
    early = _touch(config, "level2track", "cam", "20240615-120000")
    first = _touch(config, "level2track", "cam", "20240616-001000")

    byDir = paths.listIntervalFiles(config, "level2track", "cam", "20240615")
    assert sorted(byDir.fname) == sorted([early, late])

    day15 = paths.listIntervalFiles(
        config, "level2track", "cam", "20240615", byInterval=True
    )
    assert day15.fname.tolist() == [early]
    day16 = paths.listIntervalFiles(
        config, "level2track", "cam", "20240616", byInterval=True
    )
    assert day16.fname.tolist() == [late, first]
    assert str(day16.interval.iloc[0]) == "2024-06-16 00:00:00"


def test_stamp_and_remove_stale(tmp_path):
    config = addict.Dict(pathOut=str(tmp_path / "{level}"), site="test")
    old = _touch(config, "level2track", "cam", "20240615-120000")
    assert paths.stampOf(old) == "20240615-120000"
    assert paths.stampOf("no_stamp.txt") is None
    assert paths.removeStale([old, old + ".missing"]) == [old]
    assert not os.path.exists(old)
