"""
Is the level 0 screening needed for the rain flag? (It was not; removed Nov 2026.)

Compares variants of the VISSS rain flag with the rain gauge, from the interval table of
`analysis.loadSeason`:

* ``current``: the flag of `visssinsects.rain.rainFlag` (level 0 or isolated drops),
* ``drops``: isolated drops only (without level 0),
* ``drops+round N/F``: isolated drops, or at least N detections of which at least a
  fraction F are round (`tracking.isRound`, counted in the insect detection itself,
  ``{role}_n_round``), as a replacement of level 0 that needs no standard
  snowfall detection.

For each variant: share of the intervals with gauge rain that are flagged (all, at least
one minute of rain, at least 0.2 mm per 10 min) and share of the dry intervals more than
one hour from gauge rain that are flagged (false alarms).

    python scripts/rain_flag_check.py config/auwald_insects.yaml [INTERVALS_PICKLE]
"""

import sys

import numpy as np
import pandas as pd

from visssinsects import analysis
from visssinsects.config import readSettings

ROLES = ("leader", "follower")


def dropsFlag(iv, settings):
    """Isolated-drop criterion of `rain.rainFlag` without level 0."""
    flag = np.zeros(len(iv), dtype=bool)
    for role in ROLES:
        observed = (iv[f"{role}_status"] == "observed").values
        drops = iv[f"{role}_n_drops"].values.astype(float)
        nDet = iv[f"{role}_n_detections"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = np.where(nDet > 0, drops / nDet, 0.0)
        flag |= (
            observed
            & (drops >= settings.minDrops)
            & (fraction >= settings.minDropFraction)
        )
    return flag


def roundFlag(iv, minDetections, minFraction):
    """Many detections, mostly round, in one camera (all round, not only isolated)."""
    flag = np.zeros(len(iv), dtype=bool)
    for role in ROLES:
        observed = (iv[f"{role}_status"] == "observed").values
        nDet = iv[f"{role}_n_detections"].values.astype(float)
        nRound = iv[f"{role}_n_round"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = np.where(nDet > 0, nRound / nDet, 0.0)
        flag |= observed & (nDet >= minDetections) & (fraction >= minFraction)
    return flag


def scores(flag, iv):
    """Detection rates against the gauge and false alarms far from rain."""
    dur = iv["precipitation_duration_s"]
    known = dur.notna() & iv["rain"].notna()
    far = known & (dur == 0) & (analysis.hoursFromGaugeRain(iv) > 1)
    flag = pd.Series(flag, index=iv.index)
    return {
        "hit_percent": 100 * flag[known & (dur > 0)].mean(),
        "hit_long_percent": 100 * flag[known & (dur >= 60)].mean(),
        "hit_heavy_percent": 100 * flag[known & (iv["precipitation_mm"] >= 0.2)].mean(),
        "false_far_percent": 100 * flag[far].mean(),
        "n_flagged": int(flag[known].sum()),
    }


def main():
    config = readSettings(sys.argv[1])
    if len(sys.argv) > 2:
        iv = pd.read_pickle(sys.argv[2])
    else:
        iv = analysis.loadSeason(config)[1]
    iv = iv[iv["usable"].astype(bool)]
    settings = config.insects.rain
    drops = dropsFlag(iv, settings)
    rows = {"current": scores(iv["rain"] == 1, iv), "drops": scores(drops, iv)}
    for n in (500, 1000, 2000, 5000):
        for f in (0.3, 0.45, 0.6):
            rows[f"drops+round {n}/{f}"] = scores(drops | roundFlag(iv, n, f), iv)
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == "__main__":
    main()
