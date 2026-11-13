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
