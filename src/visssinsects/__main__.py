"""Command line interface: ``python -m visssinsects detect|bodywing|track|match|level3 SETTINGS CASE``.

CASE is a day (YYYYMMDD) or a range of days (YYYYMMDD-YYYYMMDD). The commands loop over
the 10-min files of the days; the work itself is done in the modules `detection`,
`tracking`, `matching` and `level3`.
"""

import argparse
import multiprocessing
import os
import time

import numpy as np
import pandas as pd
import VISSSlib
from joblib import Parallel, delayed
from loguru import logger
from VISSSlib import tools

from . import level0, matching, paths, tracking
from .config import readSettings

COMMANDS = [
    "detect",
    "listdetect",
    "track",
    "rotation",
    "match",
    "level3",
    "quicklook",
    "grouping",
    "bodywing",
]


def _cameras(config):
    return {"leader": config.leader, "follower": config.follower}


def rainSkipTable(config, day):
    """
    Level 0 screening of one day: which 10-min intervals are heavy rain.

    The statistics are computed on the fly from the standard (snow) level1detect files.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    day : str
        Day as YYYYMMDD.

    Returns
    -------
    set of tuple
        ``(interval, camera role)`` of the files flagged by `level0.isHeavyRain`.
        Intervals without standard level1detect file are not in the set (processed).
        Empty if ``config.insects.level0.skipHeavyRain`` is false.
    """
    if not config.insects.level0.get("skipHeavyRain", True):
        return set()
    previous = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    files = level0.listFiles(config, period=(previous, day))
    if len(files) == 0:
        return set()
    stats = pd.DataFrame(
        [level0.intervalStatistics(fname) for fname in files["fname"]],
        index=files.index,
    )
    interval = paths.intervalOf(files["time"])
    rain = level0.isHeavyRain(stats, config).values
    return set(zip(interval[rain], files["camera"].values[rain]))


def _detectOne(configFile, outdir, fname, force=False):
    from .detection import detectInsects

    logger.remove()
    config = _load(configFile, outdir)
    try:
        detectInsects(fname, config, writeNc=True, skipExisting=not force)
    except Exception as e:  # keep the other files going
        print("FAILED", fname, repr(e))
    return fname


def _load(configFile, outdir):
    config = readSettings(configFile)
    if outdir is not None:
        config["pathOut"] = os.path.join(outdir, "{level}")
        config["pathTmp"] = os.path.join(outdir, "{level}")
        config["pathQuicklooks"] = os.path.join(outdir, "quicklooks_{level}")
    return config


def detectJobs(config, case):
    """
    Level 0 videos of a day for the insect detection.

    The videos of a day are those whose 10-min interval (`paths.intervalOf`) is on
    that day; a video started just before midnight lies in the previous day's
    directory. So every file belongs to exactly one day in all steps, and days can be
    processed in parallel.

    Returns
    -------
    list of str, int
        Videos to detect, and the number skipped as heavy rain (`rainSkipTable`).
    """
    jobList = []
    skipped = 0
    rain = rainSkipTable(config, case)
    previous = (pd.Timestamp(case) - pd.Timedelta(days=1)).strftime("%Y%m%d")
    for role, camera in _cameras(config).items():
        fnames = []
        for day in (previous, case):
            fnames += VISSSlib.files.FindFiles(day, camera, config).listFiles("level0")
        for fname in fnames:
            stamp = os.path.basename(fname).split("_")[-2]
            interval = paths.intervalOf(pd.to_datetime(stamp, format="%Y%m%d-%H%M%S"))
            if interval.strftime("%Y%m%d") != case:
                continue
            if (interval, role) in rain:
                skipped += 1
                continue
            jobList.append(fname)
    return jobList, skipped


def pendingDetect(config, case):
    """Videos of a day (`detectJobs`) without level1detect file or placeholder yet."""
    pending = []
    for fname in detectJobs(config, case)[0]:
        out = VISSSlib.files.Filenames(fname, config).fname.level1detect
        if not any(os.path.exists(out + ext) for ext in ("", ".nodata", ".broken.txt")):
            pending.append(fname)
    return pending


def exceedsLimit(config, fname, limit):
    """
    Whether the existing detection of a video skipped frames under a frame limit.

    Parameters
    ----------
    config : addict.Dict
        Settings.
    fname : str
        Level 0 video.
    limit : int
        Frame limit (``level1detect.maxMovingObjects``) of the existing detection.

    Returns
    -------
    bool
        True if the metaDetection file is missing or has a frame with more than
        ``limit`` objects. Otherwise a detection with a higher limit gives the same
        result (the detection is reproducible, see `detection.detectInsects`).
    """
    import xarray as xr

    meta = VISSSlib.files.Filenames(fname, config).fname.metaDetection
    if not os.path.isfile(meta):
        return True
    with xr.open_dataset(meta) as ds:
        return bool((ds["movingObjects"].values > limit).any())


def runDetect(config, configFile, outdir, case, jobs, force=False, redoAbove=None):
    """
    Detect insects in all level 0 videos of a day (`detectJobs`).

    With ``redoAbove``, only the videos whose existing detection skipped frames with
    more than ``redoAbove`` objects (`exceedsLimit`) are detected again (overwritten).
    """
    jobList, skipped = detectJobs(config, case)
    if redoAbove is not None:
        n = len(jobList)
        jobList = [f for f in jobList if exceedsLimit(config, f, redoAbove)]
        force = True
        print(f"{case}: {n - len(jobList)} videos kept (no frame above {redoAbove})")
    print(f"{case}: detecting {len(jobList)} videos, {skipped} skipped (heavy rain)")
    # one fresh process per video: rain videos run for up to an hour, and loky failed to
    # restart its workers in between (semaphore lost), which stopped the whole day
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(jobs, maxtasksperchild=1) as pool:
        pool.starmap(
            _detectOne,
            [(configFile, outdir, fname, force) for fname in jobList],
            chunksize=1,
        )


def _bodyWingOne(configFile, outdir, fname, force):
    from .detection import recomputeBodyWing

    logger.remove()
    config = _load(configFile, outdir)
    try:
        return fname, recomputeBodyWing(fname, config, skipExisting=not force)
    except Exception as e:  # keep the other files going
        print("FAILED", fname, repr(e))
        return fname, -1


def runBodyWing(config, configFile, outdir, case, jobs, force):
    """Recompute the body/wing features of all level1detect files of a day."""
    jobList = []
    for role, camera in _cameras(config).items():
        tab = paths.listIntervalFiles(
            config, "level1detect", camera, case, byInterval=True
        )
        jobList += list(tab["fname"])
    out = Parallel(n_jobs=jobs)(
        delayed(_bodyWingOne)(configFile, outdir, f, force) for f in jobList
    )
    done = [m for _, m in out if m is not None and m >= 0]
    failed = sum(1 for _, m in out if m == -1)
    print(
        f"{case}: body/wing features of {len(done)} of {len(jobList)} files recomputed, "
        f"{sum(done)} detections without crop, {failed} failed"
    )
    if failed:
        raise RuntimeError(f"{failed} files failed")


def _intervalPairs(config, level, case):
    """Leader and follower files of a day as table with one row per interval."""
    tables = {}
    for role, camera in _cameras(config).items():
        tab = paths.listIntervalFiles(config, level, camera, case, byInterval=True)
        tables[role] = tab
    return tables


def _trackOne(configFile, outdir, fname, role, force):
    logger.remove()
    config = _load(configFile, outdir)
    return tracking.trackFile(fname, config, role, skipExisting=not force)


def runTrack(config, configFile, outdir, case, jobs, force):
    """Level 2: tracking of every level1detect file of a day, then stitching the files."""
    jobList = []
    for role, camera in _cameras(config).items():
        tab = paths.listIntervalFiles(
            config, "level1detect", camera, case, byInterval=True
        )
        jobList += [(fname, role) for fname in tab["fname"]]
    print(f"{case}: tracking {len(jobList)} files")
    Parallel(n_jobs=jobs)(
        delayed(_trackOne)(configFile, outdir, fname, role, force)
        for fname, role in jobList
    )
    for role, camera in _cameras(config).items():
        tab = paths.listIntervalFiles(
            config, "level2track", camera, case, byInterval=True
        )
        nLinks = tracking.stitchFiles(tab["fname"].tolist(), config, role)
        print(f"{case}: {role}: {nLinks} tracks continue over file boundaries")


def _offsetOne(configFile, outdir, lFile, fFile, interval):

    logger.remove()
    config = _load(configFile, outdir)
    return matching.fileOffset(lFile, fFile, interval, config)


def _matchOne(configFile, outdir, lFile, fFile, interval, force, fallbackOffset):

    logger.remove()
    config = _load(configFile, outdir)
    return matching.matchFile(
        lFile,
        fFile,
        interval,
        config,
        skipExisting=not force,
        fallbackOffset=fallbackOffset,
    )


def runMatch(config, configFile, outdir, case, jobs, force):
    """
    Level 2.5: match leader and follower tracks of every 10-min interval.

    First the capture id offset between the cameras is estimated for every interval with
    tracks in both cameras, then the intervals are matched; intervals without a clear
    estimate use the one of the closest interval.
    """
    tabs = _intervalPairs(config, "level2track", case)
    lTab, fTab = [
        tabs[role].drop_duplicates("interval", keep="last").set_index("interval")
        for role in ("leader", "follower")
    ]
    # intervals seen by one camera only are processed too: their tracks are insects
    intervals = lTab.index.union(fTab.index)
    both = lTab.index.intersection(fTab.index)
    print(f"{case}: matching {len(intervals)} intervals, {len(both)} with both cameras")
    estimates = Parallel(n_jobs=jobs)(
        delayed(_offsetOne)(
            configFile, outdir, lTab.loc[i, "fname"], fTab.loc[i, "fname"], i
        )
        for i in both
    )
    offsets = pd.Series([np.nan if e is None else e for e in estimates], index=both)
    fallback = matching.fallbackOffsets(offsets, config).reindex(intervals)
    Parallel(n_jobs=jobs)(
        delayed(_matchOne)(
            configFile,
            outdir,
            lTab["fname"].get(i),
            fTab["fname"].get(i),
            i,
            force,
            None if np.isnan(fallback[i]) else int(fallback[i]),
        )
        for i in intervals
    )


def runLevel3(config, case):
    """Level 3: one row per insect for a day."""
    from . import level3

    return level3.processDay(config, case)


def main(argv=None):
    """Entry point of ``python -m visssinsects``."""
    parser = argparse.ArgumentParser(prog="visssinsects", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("settings", help="insect settings yaml")
    parser.add_argument("case", help="YYYYMMDD or YYYYMMDD-YYYYMMDD")
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes")
    parser.add_argument(
        "--outdir",
        default=None,
        help="write products below this directory instead of config.pathOut (tests)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite products")
    parser.add_argument(
        "--redo-above",
        type=int,
        default=None,
        help="detect: redo only videos whose existing detection had frames with more "
        "objects than this (the old maxMovingObjects)",
    )
    args = parser.parse_args(argv)

    config = _load(args.settings, args.outdir)
    for case in tools.getCaseRange(args.case, config, endYesterday=False):
        t0 = time.time()
        if args.command == "detect":
            runDetect(
                config,
                args.settings,
                args.outdir,
                case,
                args.jobs,
                args.force,
                redoAbove=args.redo_above,
            )
        elif args.command == "listdetect":
            # one video per line, e.g. for scripts/slurm/detect_files.sh
            for fname in pendingDetect(config, case):
                print(fname)
        elif args.command == "bodywing":
            runBodyWing(config, args.settings, args.outdir, case, args.jobs, args.force)
        elif args.command == "track":
            runTrack(config, args.settings, args.outdir, case, args.jobs, args.force)
        elif args.command == "rotation":
            from .rotation import writeEstimate

            logger.remove()
            print(f"{case}: rotation {writeEstimate(config, case, not args.force)}")
        elif args.command == "match":
            runMatch(config, args.settings, args.outdir, case, args.jobs, args.force)
        elif args.command == "level3":
            runLevel3(config, case)
        elif args.command == "grouping":
            from .quicklooks_grouping import createGroupingQuicklook

            fname = createGroupingQuicklook(config, case, skipExisting=not args.force)
            print(f"{case}: grouping quicklook {fname}")
        else:
            from .quicklooks import createInsectQuicklook

            fname = createInsectQuicklook(config, case, skipExisting=not args.force)
            print(f"{case}: quicklook {fname}")
        print(f"{case} {args.command}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
