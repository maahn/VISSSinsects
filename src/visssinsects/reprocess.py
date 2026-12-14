"""
Season processing with a file task queue drained by VISSSlib workers.

The steps run one after the other for all days, as in `VISSSlib.reprocess`: the
commands of a step go into one file task queue (`queueDir`), VISSSlib workers
(``python -m VISSSlib worker``, one SLURM job per node with one task per CPU) take
the next task whenever a CPU is free, and the next step starts when the queue is
drained. Detection has one task per video, the later steps one task per day. So the
cores stay busy while a few hour-long rain videos are still being detected; with one
SLURM job per day such a day kept a whole node for hours.

The daily alignment (``rotation``) is first estimated for all days in parallel, then
the rejected days are fitted again one after the other in this process, so that each
starts from the estimate of the previous day (the settings read by the matching
include all daily estimates).

A task that fails is run once more; a day with a task that failed twice is left out
of the later steps, so that they never run on a mix of old and new files.
"""

import os
import sys
from functools import partial

import yaml
from loguru import logger as log
from VISSSlib import files as vfiles
from VISSSlib import reprocess as vreprocess
from VISSSlib import tools

from .config import readSettings

#: processing steps in their order; detect has one task per video, the others one per day
#: (bodywing redoes the body/wing split from the stored crops instead of detecting again)
STEPS = [
    "detect",
    "bodywing",
    "track",
    "rotation",
    "match",
    "level3",
    "quicklook",
    "grouping",
]

#: extensions of the files of a finished task (`VISSSlib.tools.runCommandInQueue`)
_DONE = ("", ".nodata")


def queueDir(config):
    """Directory of the task queue (``pathOut`` with level ``insects_queue``)."""
    return config["pathOut"].format(
        level="insects_queue", site=config.site, version=config.get("version", "")
    )


def markerFile(queue, step, day):
    """File touched when the step of a day has finished."""
    return os.path.join(queue, "done", f"{step}_{day}")


def commandPrefix():
    """
    Shell command that runs ``python -m visssinsects`` in a worker.

    The workers run in the queue's processing directory, so the package is found
    through PYTHONPATH (the checkout this process runs from), with one OpenCV/BLAS
    thread per task.
    """
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = f"PYTHONPATH={src} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
    return f"env {env} {sys.executable} -m visssinsects"


def detectTasks(config, settingsFile, days, force):
    """
    Detection tasks, one per video.

    Returns
    -------
    dict
        day -> list of (command, level1detect file). Without ``force`` only the videos
        without level1detect file or placeholder (`pendingDetect`).
    """
    from .__main__ import detectJobs, pendingDetect

    prefix = commandPrefix()
    out = {}
    for day in days:
        videos = detectJobs(config, day) if force else pendingDetect(config, day)
        out[day] = [
            (
                f"{prefix} detectfile {settingsFile} {video}",
                vfiles.Filenames(video, config).fname.level1detect,
            )
            for video in videos
        ]
    return out


def dayTasks(step, settingsFile, days, queue, force):
    """
    Tasks of a per-day step: the step's command for the day, then its marker file.

    Returns
    -------
    dict
        day -> [(command, marker file)]
    """
    prefix = commandPrefix()
    flag = " --force" if force else ""
    out = {}
    for day in days:
        marker = markerFile(queue, step, day)
        command = (
            f"{prefix} {step} {settingsFile} {day} --jobs 1{flag} && touch {marker}"
        )
        out[day] = [(command, marker)]
    return out


def succeeded(task, since):
    """
    Whether a task has finished since ``since`` (seconds since the epoch).

    `VISSSlib.tools.runCommandInQueue` removes the output of a failed task and writes
    ``.broken.txt`` instead, so a task has succeeded if its output (or ``.nodata``)
    was written after ``since``.
    """
    fOut = task[1]
    for ext in _DONE:
        fname = fOut + ext
        if os.path.exists(fname) and os.path.getmtime(fname) >= since:
            return True
    return False


def serverTime(queue):
    """
    Current time of the file server of the queue (seconds since the epoch).

    File times are set by the file server, whose clock differed from that of the
    host by up to 5 min (Dec 2026), so they are compared with the time of a file
    touched there, not with `time.time`.
    """
    stamp = os.path.join(queue, "now")
    with open(stamp, "a"):
        pass
    os.utime(stamp)  # set to the server's time on NFS
    return os.path.getmtime(stamp)


def runTasks(label, tasks, queue, workers, nWorkers, pollSeconds=30):
    """Put tasks into the queue, keep the workers running and wait until it is drained."""
    import taskqueue

    tq = taskqueue.TaskQueue(f"fq://{queue}")
    tq.insert([partial(tools.runCommandInQueue, list(t)) for t in tasks])
    log.info(f"{label}: sent {len(tasks)} task(s) to {queue}")
    vreprocess.ensureWorkers(workers, nWorkers)
    vreprocess.waitForDrain(label, queue, workers, nWorkers, pollSeconds=pollSeconds)


def refitRejected(settingsFile, days, since):
    """
    Fit the alignment of the rejected days again, one after the other.

    Only days whose estimate was written after ``since`` (this run) are refitted.
    The settings are read again for every day, so that each fit starts from the
    estimates written before it.
    """
    from .rotation import rotationFile, writeEstimate

    refitted = []
    for day in sorted(days):
        config = readSettings(settingsFile)
        fname = rotationFile(config, day)
        if not os.path.isfile(fname) or os.path.getmtime(fname) < since:
            continue
        with open(fname) as f:
            est = yaml.safe_load(f) or {}
        if est.get("accepted", False):
            continue
        try:
            writeEstimate(config, day, skipExisting=False)
            refitted.append(day)
        except Exception as e:  # keep the other days going
            log.error(f"FAILED rotation refit {day}: {e!r}")
    log.info(f"rotation: refitted the rejected days {refitted}")
    return refitted


def reprocess(
    settingsFile,
    days,
    steps,
    workers,
    nWorkers,
    force=False,
    pollSeconds=30,
):
    """
    Process days step after step with the task queue.

    Parameters
    ----------
    settingsFile : str
        Insect settings yaml.
    days : list of str
        Days (YYYYMMDD).
    steps : list of str
        Steps to run, in any order (they run in the order of `STEPS`).
    workers : VISSSlib.reprocess.SlurmWorkers or LocalWorkers
        Where the queue is drained.
    nWorkers : int
        Workers kept running.
    force : bool, optional
        Redo existing products. Detection always redoes the videos it is given;
        without ``force`` it is given only the videos without detection.
    pollSeconds : int, optional
        Queue polling interval.

    Returns
    -------
    dict
        Failed day -> step at which it failed.
    """
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise ValueError(f"unknown step(s) {unknown}, choose from {STEPS}")
    settingsFile = os.path.abspath(settingsFile)
    config = readSettings(settingsFile)
    queue = os.path.abspath(queueDir(config))
    os.makedirs(os.path.join(queue, "done"), exist_ok=True)
    log.info(f"steps {steps} for {len(days)} day(s), force={force}, queue {queue}")

    failed = {}
    active = list(days)
    for step in [s for s in STEPS if s in steps]:
        since = serverTime(queue)
        if step == "detect":
            tasks = detectTasks(config, settingsFile, active, force)
        else:
            tasks = dayTasks(step, settingsFile, active, queue, force)
        for attempt in ("", " (retry)"):
            todo = [t for day in active for t in tasks[day] if not succeeded(t, since)]
            if not todo:
                break
            runTasks(f"{step}{attempt}", todo, queue, workers, nWorkers, pollSeconds)
        bad = [d for d in active if not all(succeeded(t, since) for t in tasks[d])]
        for day in bad:
            failed[day] = step
            log.error(f"FAILED {step} {day}, left out of the later steps")
        active = [d for d in active if d not in bad]
        if step == "rotation":
            refitRejected(settingsFile, active, since)
        log.info(f"{step} done: {len(active)} day(s) ok, {len(bad)} failed")
    return failed


def workersFromSettings(config, executor="slurm", localJobs=None):
    """
    Workers of the queue: SLURM jobs as in ``config.insects.processing`` or local processes.

    Returns
    -------
    tuple
        (workers, number of workers to keep running)
    """
    settings = config.insects.processing
    queue = os.path.abspath(queueDir(config))
    if executor == "slurm":
        workers = vreprocess.SlurmWorkers(
            queue, partition=settings.partition, cpusPerTask=settings.cpusPerTask
        )
        return workers, settings.workers
    return vreprocess.LocalWorkers(queue, nJobs=localJobs, nice=10), 1
