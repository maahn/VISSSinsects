"""Season processing through the task queue (visssinsects.reprocess), without workers."""

import os
import time

import pytest
from addict import Dict

from visssinsects import reprocess


@pytest.fixture
def config(tmp_path):
    cfg = Dict()
    cfg.pathOut = str(tmp_path / "out" / "{level}")
    cfg.site = "test"
    return cfg


def test_queue_dir(config, tmp_path):
    assert reprocess.queueDir(config) == str(tmp_path / "out" / "insects_queue")


def test_day_tasks(tmp_path):
    tasks = reprocess.dayTasks("track", "/s.yaml", ["20240611"], str(tmp_path), True)
    ((command, marker),) = tasks["20240611"]
    assert marker == reprocess.markerFile(str(tmp_path), "track", "20240611")
    assert " track /s.yaml 20240611 --jobs 1 --force && touch " + marker in command
    assert "-m visssinsects" in command and "PYTHONPATH=" in command
    tasks = reprocess.dayTasks("level3", "/s.yaml", ["20240611"], str(tmp_path), False)
    assert "--force" not in tasks["20240611"][0][0]


def test_succeeded(tmp_path):
    out = str(tmp_path / "a.nc")
    since = time.time() - 10
    assert not reprocess.succeeded(("cmd", out), since)
    open(out + ".broken.txt", "w").close()
    assert not reprocess.succeeded(("cmd", out), since)
    open(out + ".nodata", "w").close()
    assert reprocess.succeeded(("cmd", out), since)
    # written before this run
    os.utime(out + ".nodata", (since - 100, since - 100))
    assert not reprocess.succeeded(("cmd", out), since)


def test_reprocess_retry_and_failed_days(config, tmp_path, monkeypatch):
    """A task is retried once; a day whose task fails twice is left out later."""
    monkeypatch.setattr(reprocess, "readSettings", lambda f: config)
    videos = tmp_path / "l1"
    videos.mkdir()

    def detectTasks(cfg, settingsFile, days, force):
        return {
            d: [(f"detectfile {d}_{i}", str(videos / f"{d}_{i}.nc")) for i in range(2)]
            for d in days
        }

    monkeypatch.setattr(reprocess, "detectTasks", detectTasks)
    refits = []
    monkeypatch.setattr(
        reprocess, "refitRejected", lambda s, days, since: refits.append(list(days))
    )
    calls = []
    flaky = {"detectfile 20240612_1"}

    def runTasks(label, tasks, queue, workers, nWorkers, pollSeconds=30):
        calls.append((label, sorted(t[0].split(" ")[-1] for t in tasks)))
        for command, fOut in tasks:
            if command in flaky:  # fails the first time only
                flaky.remove(command)
                continue
            if " track " in command and "20240613" in command:  # always fails
                open(fOut + ".broken.txt", "w").close()
                continue
            open(fOut, "w").close()

    monkeypatch.setattr(reprocess, "runTasks", runTasks)
    days = ["20240611", "20240612", "20240613"]
    failed = reprocess.reprocess(
        "s.yaml",
        days,
        ["level3", "detect", "rotation", "track"],
        workers=None,
        nWorkers=1,
    )
    assert failed == {"20240613": "track"}
    labels = [label for label, _ in calls]
    assert labels == [
        "detect",
        "detect (retry)",
        "track",
        "track (retry)",
        "rotation",
        "level3",
    ]
    assert calls[1][1] == ["20240612_1"]
    assert calls[3][1] == [
        reprocess.markerFile(reprocess.queueDir(config), "track", "20240613")
    ]
    # the failed day is left out of the later steps
    assert len(calls[4][1]) == 2 and not any("20240613" in t for t in calls[4][1])
    assert refits == [["20240611", "20240612"]]


def test_reprocess_unknown_step():
    with pytest.raises(ValueError):
        reprocess.reprocess("s.yaml", [], ["detect", "fly"], None, 1)
