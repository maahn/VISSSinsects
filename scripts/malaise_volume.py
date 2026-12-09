"""
Effective sampling rate of the Malaise trap from the VISSS concentration.

The VISSS gives the concentration of insects (and biomass) in its common observation
volume. Insects fly actively into a Malaise trap, so its catch rate is the
concentration times an effective sampling rate ``k`` [m³ s⁻¹] (set by the flight
activity and speed of the insects, the size of the trap and its retention; not an
air flow), and the catch of a sample is ``k * integral of the concentration over the
sample period``. Day and night are separated:

    M = k_day * X_day + k_night * X_night

with ``X`` the time integral of the VISSS (biomass) concentration in daylight and at
night [mg s m⁻³] (`analysis.concentrationIntegrals`). If the trap samples day and night
alike, ``k_day / k_night`` is the factor by which the night VISSS concentration is too
high (light attraction). The day-only rate is written as macros by
``figures/malaise.py``; this script also tests the two-rate fit.

    python scripts/malaise_volume.py config/auwald_insects.yaml [SEASON_PICKLE]
"""

import pickle
import sys

import numpy as np

from visssinsects import analysis, ancillary
from visssinsects.config import readSettings


def fit(M, X):
    """Least squares through the origin, M = X @ k."""
    k, *_ = np.linalg.lstsq(X, M, rcond=None)
    return k


def main():
    config = readSettings(sys.argv[1])
    cfg = config.insects.analysis.figures.malaise
    if len(sys.argv) > 2:
        with open(sys.argv[2], "rb") as f:
            insects, intervals = pickle.load(f)
        insects = analysis.addSampleFlags(insects, config)
    else:
        insects, intervals = analysis.loadSeason(config)
    mal = ancillary.readMalaise(config)
    weekly = mal[mal["duration_h"] >= cfg.minWeeklyH].reset_index(drop=True)
    M = weekly["biomass_g"].values * 1000  # mg
    X = analysis.concentrationIntegrals(
        insects, intervals, config, weekly["start"], weekly["end"], "biomass_mg"
    )
    ok = (X[["cover_day", "cover_night"]] >= cfg.trapMinCoverage).all(axis=1).values
    print(f"{ok.sum()} of {len(ok)} weekly samples with enough coverage")
    Xd, Xn, Mo = X["X_day"].values[ok], X["X_night"].values[ok], M[ok]
    for name, integral in (("day only", Xd), ("day + night", Xd + Xn)):
        r = analysis.trapRate(Mo, integral, cfg.trapNBoot)
        print(
            f"{name}: k = {r['k'] * 3600:.0f} m3/h "
            f"(95 %: {r['kLo'] * 3600:.0f}-{r['kHi'] * 3600:.0f}), R2 = {r['r2']:.2f}"
        )
    rng = np.random.default_rng(0)
    ratio = []
    for _ in range(cfg.trapNBoot):
        i = rng.integers(0, ok.sum(), ok.sum())
        k = fit(Mo[i], np.c_[Xd[i], Xn[i]])
        ratio.append(k[0] / k[1] if k[1] > 0 else np.nan)
    k2 = fit(Mo, np.c_[Xd, Xn])
    print(
        f"two rates: k_day = {k2[0] * 3600:.0f} m3/h, k_night = {k2[1] * 3600:.0f} m3/h,"
        f" night inflation {k2[0] / k2[1]:.0f} (68 %: "
        f"{np.nanpercentile(ratio, 16):.0f}-{np.nanpercentile(ratio, 84):.0f})"
    )
    print("correlation of X_day and X_night:", np.corrcoef(Xd, Xn)[0, 1].round(2))
    print("night share of the VISSS integral:", (Xn.sum() / (Xd + Xn).sum()).round(2))


if __name__ == "__main__":
    main()
