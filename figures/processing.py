"""
Numbers of the processing chain for the methods section (no figure).

Interval status, detections, raindrops, insects per level and the rain flag, plus the
processing parameters quoted in the text, all from the level 3 files and the settings.
"""

import numpy as np
import pandas as pd

import common as c
from visssinsects import analysis


def frameLimitLoss(config, insects, intervals):
    """
    Insects and skipped frames of the season run with the original frame limit.

    Compares the analysis sample in the intervals usable in both runs, by day and at
    night (``config.insects.analysis.frameLimitReference``). Empty if not configured.
    """
    ref = config.insects.analysis.get("frameLimitReference")
    if not ref:
        return {}
    insOld = analysis.addSampleFlags(pd.read_pickle(ref.insects), config)
    ivOld = pd.read_pickle(ref.intervals)
    sample = config.insects.analysis.sample
    common = intervals.index[intervals["usable"].astype(bool)].intersection(
        ivOld.index[ivOld["usable"].astype(bool)]
    )
    daylight = intervals["daylight"].astype(bool)
    m = {"procLimitOldMaxObjects": c.fmt(ref.maxMovingObjects)}
    skipped = ivOld[["leader_skipped_frames", "follower_skipped_frames"]].max(axis=1)
    for key, day in (("Day", True), ("Night", False)):
        ivs = common[daylight.reindex(common).values == day]
        n = {}
        for name, ins in (("old", insOld), ("new", insects)):
            sel = ins[analysis.selectInsects(ins, sample)]
            n[name] = pd.DatetimeIndex(sel["interval_start"]).isin(ivs).sum()
        m[f"procLimitOldLoss{key}Percent"] = c.fmt(100 * (1 - n["old"] / n["new"]))
        m[f"procLimitOldSkipped{key}Percent"] = c.fmt(100 * skipped.reindex(ivs).mean())
    return m


def main():
    args = c.parseArgs(__doc__)
    config, insects, intervals = c.loadData(args)
    ins = config.insects
    m = {}

    # parameters quoted in the methods
    det = config.level1detect
    m["procMinDmaxPx"] = c.fmt(det.minDmax)
    m["procMinDmaxMm"] = c.fmt(det.minDmax * 1e-3 / config.calibration.slope, 2)
    m["procPixelUm"] = c.fmt(1 / config.calibration.slope, 2)
    m["procBackgroundThreshold"] = c.fmt(det.backSubKW.dist2Threshold)
    m["procMinContrast"] = c.fmt(det.minContrast)
    m["procErodeKernel"] = "{}$\\times${}".format(*ins.detection.erodeKernel)
    m["procRoundAspect"] = c.fmt(ins.roundFilter.minAspectRatio, 2)
    m["procRoundComplexity"] = c.fmt(ins.roundFilter.maxComplexity, 2)
    tr = ins.tracking
    m["procMaxFrameGap"] = c.fmt(tr.maxFrameGap)
    m["procMaxFrameGapS"] = c.fmt(tr.maxFrameGap / 140, 1)
    m["procMaxJumpPx"] = c.fmt(tr.maxJumpPx)
    m["procMaxDriftPx"] = c.fmt(tr.maxDriftPx)
    m["procMergeDistancePx"] = c.fmt(tr.mergeDistancePx)
    m["procMinFrames"] = c.fmt(ins.level3.minFramesLevel3)
    m["procMinBlur"] = c.fmt(ins.level3.minBlur)
    m["procMaxFWL"] = c.fmt(ins.level3.maxFWL)
    m["procLengthQuantilePercent"] = c.fmt(100 * ins.level3.get("lengthQuantile", 1.0))
    m["procMinMatchedFramesJoin"] = c.fmt(ins.matching.minMatchedFramesJoin)
    m["procLegOpeningPx"] = c.fmt(ins.detection.legOpeningPx)
    m["procLegFreeToFWL"] = c.fmt(ins.level3.legFree.toFWL, 2)
    m["procMinTrackAdjacencyPercent"] = c.fmt(100 * ins.level3.minTrackAdjacency)

    # daily camera alignment (visssinsects.rotation)
    from visssinsects import rotation

    est = rotation.readEstimates(config)
    ofz = {t[:8]: e["transformation"]["camera_Ofz"] for t, e in est.items()}
    days = sorted(ofz)
    m["rotNDays"] = c.fmt(len(days))
    m["rotOfzJune"] = c.fmt(np.median([ofz[d] for d in days if d < "20240707"]))
    m["rotOfzJuly"] = c.fmt(
        np.median([ofz[d] for d in days if "20240710" <= d < "20240717"])
    )
    m["rotOfzSep"] = c.fmt(np.median([ofz[d] for d in days if d >= "20240901"]))
    m["procDropFrames"] = c.fmt(ins.rain.isolationFrames)
    m["procDropDistancePx"] = c.fmt(ins.rain.isolationDistancePx)
    m["procRainMinDrops"] = c.fmt(ins.rain.minDrops)
    m["procRainMinDropPercent"] = c.fmt(100 * ins.rain.minDropFraction)

    # interval status per camera
    n = len(intervals)
    m["procNIntervals"] = c.fmt(n)
    for role, key in (("leader", "Leader"), ("follower", "Follower")):
        status = intervals[f"{role}_status"].value_counts()
        for s, sk in (
            ("observed", "Observed"),
            ("no_video", "NoVideo"),
            ("missing", "Missing"),
        ):
            m[f"proc{key}{sk}"] = c.fmt(status.get(s, 0))
            m[f"proc{key}{sk}Percent"] = c.fmt(100 * status.get(s, 0) / n)
    usable = intervals["usable"].astype(bool)
    m["procUsable"] = c.fmt(usable.sum())
    m["procUsablePercent"] = c.fmt(100 * usable.mean())
    m["procUsableH"] = c.fmt(usable.sum() / 6)

    # detections and raindrops
    nDet = sum(intervals[f"{r}_n_detections"].sum() for r in ("leader", "follower"))
    nRound = sum(intervals[f"{r}_n_round"].sum() for r in ("leader", "follower"))
    nDrops = sum(intervals[f"{r}_n_drops"].sum() for r in ("leader", "follower"))
    m["procNDetections"] = c.fmt(nDet)
    m["procRoundPercent"] = c.fmt(100 * nRound / nDet, 1)
    m["procNDrops"] = c.fmt(nDrops)

    # rain flag against the rain gauge
    flag = analysis.rainFlagStatistics(intervals)
    m["procRainFlagHitPercent"] = c.fmt(100 * flag["hit_rate"])
    m["procRainFlagHitLongPercent"] = c.fmt(100 * flag["hit_rate_long"])
    m["procRainFlagFarPercent"] = c.fmt(100 * flag["false_alarm_far"], 1)
    m["procGapIntervals"] = c.fmt((~usable).sum())
    m["procGapPercent"] = c.fmt(100 * (~usable).mean(), 1)
    # frames skipped by the detection (more than maxMovingObjects objects), in heavy
    # gauge rain and in the others
    heavyMm = config.insects.analysis.figures.rainComposite.heavyCheckMinMm
    flagged = intervals["precipitation_mm"] >= heavyMm
    skipped = intervals[["leader_skipped_frames", "follower_skipped_frames"]].max(
        axis=1
    )
    m["procMaxMovingObjects"] = c.fmt(config.level1detect.maxMovingObjects)
    m["procHeavyRainIntervals"] = c.fmt((flagged & usable).sum())
    # dense rain: observed, but not usable (raindrops linked into tracks match by chance)
    dense = intervals["observed"].astype(bool) & intervals["dense_rain"].astype(bool)
    m["procDenseDrops"] = c.fmt(config.insects.rain.denseDrops)
    m["procDenseIntervals"] = c.fmt(dense.sum())
    m["procDenseHeavyIntervals"] = c.fmt((dense & flagged).sum())
    m["procHeavyObservedIntervals"] = c.fmt(
        (flagged & intervals["observed"].astype(bool)).sum()
    )
    insDense = pd.DatetimeIndex(insects["interval_start"]).isin(intervals.index[dense])
    inVol = analysis.selectInsects(insects, config.insects.analysis.sample)
    m["procDenseNFalse"] = c.fmt((inVol & insDense).sum())
    m["procDenseFalseDmaxMedian"] = c.fmt(
        insects.loc[inVol & insDense, "Dmax_median"].median(), 1
    )
    # chains of raindrops left out at level 3 (track adjacency below minTrackAdjacency)
    chains = intervals["n_chains"].fillna(0)
    m["procNChains"] = c.fmt(chains.sum())
    m["procChainsDensePercent"] = c.fmt(100 * chains[dense].sum() / chains.sum())
    m["procNChainsUsable"] = c.fmt(chains[usable].sum())
    daylight = intervals["daylight"].astype(bool)
    for key, mask in (
        ("", usable),
        ("Day", usable & daylight & ~flagged),
        ("Night", usable & ~daylight & ~flagged),
        ("Heavy", usable & flagged),
    ):
        m[f"procSkippedFrames{key}Percent"] = c.fmt(100 * skipped[mask].mean())
    share = analysis.skippedFrameShare(config, intervals)
    if np.isfinite(share):
        m["procSkippedFramesOfAllPercent"] = f"{share:.2g}"
    m.update(frameLimitLoss(config, insects, intervals))

    # rain flag
    rain = intervals["rain"]
    m["procRainIntervals"] = c.fmt((rain == 1).sum())
    m["procRainHours"] = c.fmt((rain == 1).sum() / 6)
    m["procDryIntervals"] = c.fmt((rain == 0).sum())
    m["procRainUnknown"] = c.fmt(rain.isna().sum())

    # insects per level
    level3 = insects["enough_frames"].astype(bool)
    sharp = level3 & insects["sharp"].astype(bool)
    m["procNInsects"] = c.fmt(len(insects))
    m["procNLevelThree"] = c.fmt(level3.sum())
    m["procLevelThreePercent"] = c.fmt(100 * level3.mean())
    m["procNSharp"] = c.fmt(sharp.sum())
    m["procSharpPercent"] = c.fmt(100 * sharp.sum() / level3.sum())
    matched = insects["matched"].astype(bool)
    m["procNMatched"] = c.fmt(matched.sum())
    m["procMatchedPercent"] = c.fmt(100 * matched.mean(), 1)
    m["procMatchedLevelThreePercent"] = c.fmt(100 * matched[level3].mean(), 1)
    m["procMatchedSharpPercent"] = c.fmt(100 * matched[sharp].mean(), 1)
    m["procMedianFramesLevelThree"] = c.fmt(insects.loc[level3, "n_frames"].median())

    # analysis sample: insects in the common volume (seen by both cameras in at least
    # minMatchedPairs matched frames), in the usable intervals
    usableStart = pd.DatetimeIndex(insects["interval_start"]).isin(
        intervals.index[usable]
    )
    dayStart = (
        daylight.reindex(pd.DatetimeIndex(insects["interval_start"])).fillna(False)
    ).values
    sample = analysis.selectInsects(insects, ins.analysis.sample) & usableStart
    m["procMinMatchedPairs"] = c.fmt(ins.analysis.minMatchedPairs)
    m["procNSample"] = c.fmt(sample.sum())
    m["procNSampleDay"] = c.fmt((sample & dayStart).sum())
    m["procNSampleNight"] = c.fmt((sample & ~dayStart).sum())
    m["procSampleSharpPercent"] = c.fmt(100 * insects.loc[sample, "sharp"].mean())
    # sharp insects outside the sample (one camera, or too few matched frames): could
    # be added, but their sampling volume is not defined
    extra = sharp & ~insects["in_volume"].astype(bool) & usableStart
    m["procNSharpOutsideDay"] = c.fmt((extra & dayStart).sum())
    m["procSharpOutsideDayPercent"] = c.fmt(
        100 * (extra & dayStart).sum() / (sample & dayStart).sum()
    )
    # insects matched in fewer than minMatchedPairs frames: many insects, little time
    # in the common volume
    for key in ("Day", "Night"):
        few = analysis.fewPairsShare(insects, intervals, config, when=key.lower())
        m[f"procFewPairsInsects{key}Percent"] = c.fmt(100 * few["insects"])
        m[f"procFewPairsFrames{key}Percent"] = c.fmt(100 * few["frames"], 1)
    s = insects[sample]
    m["procMedianDmaxSample"] = c.fmt(s["Dmax_max"].median(), 1)
    m["procMedianFWLSample"] = c.fmt(s["FWL"].median(), 1)
    m["procMedianBodySample"] = c.fmt(s["body_length"].median(), 1)
    m["procMedianBiomassSample"] = c.fmt(s["biomass_mg"].median(), 2)
    m["procFWLValidPercent"] = c.fmt(100 * np.isfinite(s["FWL"]).mean())
    vol = analysis.observationVolume(s, config) * 1e3  # litres
    m["procVolumeMedianL"] = c.fmt(vol.median(), 2)
    m["procVolumeMaxL"] = c.fmt(
        analysis.observationVolume(s.assign(Dmax_median=0.0), config).max() * 1e3, 2
    )
    m["procConcentrationDay"] = c.fmt(
        analysis.concentration(insects, intervals, config, when="day"), 1
    )
    m["procConcentrationNight"] = c.fmt(
        analysis.concentration(insects, intervals, config, when="night"), 1
    )

    c.writeMacros("processing", m)
    print(m)


if __name__ == "__main__":
    main()
