import pandas as pd

from visssinsects import level3, rain


def test_dayIntervals():
    intervals = rain._dayIntervals("20240724")
    assert len(intervals) == 144
    assert intervals[0] == pd.Timestamp("2024-07-24 00:00")
    assert intervals[-1] == pd.Timestamp("2024-07-24 23:50")


def test_intervalTable_observed(monkeypatch):
    intervals = rain._dayIntervals("20240724")[:3]
    fake = pd.DataFrame(
        {
            "leader_status": ["observed", "heavy_rain", "no_video"],
            "follower_status": ["missing", "observed", "failed"],
        },
        index=pd.Index(intervals, name="interval"),
    )
    monkeypatch.setattr(rain, "intervalRain", lambda config, day: fake.copy())
    out = level3.intervalTable(None, "20240724")
    assert out["leader_observed"].tolist() == [True, False, False]
    assert out["follower_observed"].tolist() == [False, True, False]


def test_isolatedRound():
    import addict
    import numpy as np
    import xarray as xr

    config = addict.Dict(
        insects={
            "roundFilter": {
                "enabled": True,
                "minAspectRatio": 0.75,
                "maxComplexity": 1.15,
            },
            "rain": {"isolationFrames": 2, "isolationDistancePx": 60},
        }
    )
    r = 10.0
    # 0: round, alone (drop); 1: round, with a detection 30 px away 2 frames later
    # (round insect); 2: that detection, not round; 3: round, neighbour 100 px away (drop)
    # 4: the far neighbour of 3, not round
    frames = [0, 10, 12, 20, 21]
    xy = [[100, 100], [500, 500], [530, 500], [800, 100], [900, 100]]
    roundish = [True, True, False, True, False]
    ds = xr.Dataset(
        {
            "area": ("pid", np.full(5, np.pi * r**2)),
            "perimeter": (
                "pid",
                [2 * np.pi * r * (1.0 if x else 1.4) for x in roundish],
            ),
            "aspectRatio": (
                ("pid", "fitMethod"),
                [[0.95] * 3 if x else [0.4] * 3 for x in roundish],
            ),
            "capture_id": ("pid", frames),
            "position_upperLeft": (("pid", "dim2D"), np.array(xy) - 10),
            "Droi": (("pid", "dim2D"), np.full((5, 2), 20)),
        }
    )
    assert rain.isolatedRound(ds, config).tolist() == [True, False, False, True, False]


def test_rainFlag():
    import addict
    import numpy as np

    config = addict.Dict(insects={"rain": {"minDrops": 20, "minDropFraction": 0.1}})
    table = pd.DataFrame(
        {
            # dry; many drops; drops but low share (insects); heavy rain (skipped);
            # nothing; heavy rain (processed, drops not isolated)
            "leader_status": [
                "observed",
                "observed",
                "observed",
                "heavy_rain",
                "missing",
                "observed",
            ],
            "leader_n_drops": [2, 30, 30, 0, 0, 3],
            "leader_n_detections": [100, 40, 1000, 0, 0, 5000],
            "leader_l0_heavy": [False, False, False, True, False, True],
            "follower_status": [
                "observed",
                "no_video",
                "observed",
                "observed",
                "no_video",
                "observed",
            ],
            "follower_n_drops": [0, 0, 5, 0, 0, 0],
            "follower_n_detections": [50, 0, 900, 10, 0, 10],
            "follower_l0_heavy": [False] * 6,
        }
    )
    flag = rain.rainFlag(table, config)
    assert flag[:4].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert np.isnan(flag[4])
    assert flag[5] == 1.0


def test_skippedFrames(tmp_path):
    import addict
    import numpy as np
    import xarray as xr

    config = addict.Dict(level1detect={"maxMovingObjects": 5})
    fname = tmp_path / "metaDetection.nc"
    xr.Dataset(
        {"movingObjects": ("capture_time", np.array([0, 5, 6, 100, 2]))}
    ).to_netcdf(fname)
    assert rain.skippedFrames(str(fname), config) == (5, 2)
