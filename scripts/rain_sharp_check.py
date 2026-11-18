"""
Are the sharp insects found in heavy rain insects?

Compares the sharp insects (analysis sample) of the usable intervals that the level 0
screening flags as heavy rain with those of dry intervals (no rain flag, no gauge rain
within one hour): rate per hour, number of frames, size, blur and the share matched by
both cameras. Writes grouping quicklooks (`quicklooks_grouping`) of random sharp insects
from heavy-rain intervals for a visual check.

    python scripts/rain_sharp_check.py config/auwald_insects.yaml OUTDIR [N_QUICKLOOK_DAYS]
"""

import os
import sys

import numpy as np
import pandas as pd

from visssinsects import analysis
from visssinsects.config import readSettings
from visssinsects.quicklooks_grouping import createGroupingQuicklook


def main():
    config = readSettings(sys.argv[1])
    outdir = sys.argv[2]
    nDays = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    os.makedirs(outdir, exist_ok=True)
    insects, intervals = analysis.loadSeason(config)
    sample = config.insects.analysis.sample
    usable = intervals["usable"].astype(bool)
    heavy = (
        intervals["leader_l0_heavy"].fillna(False).astype(bool)
        | intervals["follower_l0_heavy"].fillna(False).astype(bool)
    ) & usable
    far = analysis.hoursFromGaugeRain(intervals) > 1
    dry = usable & (intervals["rain"] == 0) & far & ~heavy
    sel = insects[analysis.selectInsects(insects, sample)].copy()
    sel["interval"] = pd.DatetimeIndex(sel["interval_start"])
    groups = {"heavy rain": heavy, "dry": dry}
    rows = {}
    for name, mask in groups.items():
        for when, daylight in (("day", True), ("night", False)):
            m = mask & (intervals["daylight"].astype(bool) == daylight)
            ins = sel[sel["interval"].isin(intervals.index[m])]
            rows[(name, when)] = {
                "intervals": int(m.sum()),
                "insects": len(ins),
                "rate_per_h": len(ins) / (m.sum() / 6) if m.sum() else np.nan,
                "frames_median": ins["n_frames"].median(),
                "Dmax_median_mm": ins["Dmax_max"].median(),
                "blur_median": ins["blur_median"].median(),
                "matched_percent": 100 * ins["matched"].astype(bool).mean(),
            }
    table = pd.DataFrame(rows).T
    print(table.round(2).to_string())
    table.to_csv(os.path.join(outdir, "rain_sharp_check.csv"))

    # quicklooks: random sharp insects of heavy-rain intervals on the days with the most
    rng = np.random.default_rng(0)
    rainIns = sel[sel["interval"].isin(intervals.index[heavy])]
    days = rainIns["interval"].dt.strftime("%Y%m%d").value_counts().index[:nDays]
    for day in days:
        ids = rainIns.loc[rainIns["interval"].dt.strftime("%Y%m%d") == day, "insect_id"]
        ids = rng.choice(ids.values, size=min(len(ids), 12), replace=False)
        fOut = os.path.join(outdir, f"rain_sharp_{day}.png")
        createGroupingQuicklook(
            config, day, skipExisting=False, insectIds=list(ids), fOut=fOut
        )
        print(fOut, len(ids))


if __name__ == "__main__":
    main()
