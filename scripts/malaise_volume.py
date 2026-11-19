"""
Effective sampling rate of the Malaise trap from the VISSS concentration.

The VISSS gives the concentration of insects (and biomass) in its common observation
volume. A Malaise trap catches the insects of a certain volume of air per time, so
the catch of a sample is ``k * integral of the concentration over the sample period``
with the sampling rate ``k`` [m³ s⁻¹]. Day and night are separated:

    M = k_day * X_day + k_night * X_night

with ``X`` the time integral of the VISSS (biomass) concentration in daylight and at
night [mg s m⁻³], gaps filled with the mean of the observed intervals of the same part
of the day within the sample. If the trap samples day and night alike, ``k_day /
k_night`` is the factor by which the night VISSS concentration is too high (light
attraction), and the VISSS volume would have to be that factor larger at night.

Fits through the origin; uncertainties from a bootstrap over the samples.

    python scripts/malaise_volume.py config/auwald_insects.yaml [SEASON_PICKLE]
"""

import pickle
import sys

import numpy as np
import pandas as pd

from visssinsects import analysis, ancillary
from visssinsects.config import readSettings


def integrals(insects, intervals, config, starts, ends, column=None):
    """Time integral of the concentration by day and night for every period."""
    sel = insects[analysis.selectInsects(insects, "matched")].copy()
    sel = sel[pd.DatetimeIndex(sel["interval_start"]).isin(intervals.index)]
    weight = 1.0 if column is None else sel[column]
    sel["c"] = (
        sel["n_matched_pairs"] / config.fps / analysis.observationVolume(sel, config)
    ) * weight  # contribution to the integral of the concentration [(mg) s m-3]
    perInterval = sel.groupby("interval_start")["c"].sum()
    usable = intervals["usable"].astype(bool)
    light = intervals["daylight"].astype(bool)
    rows = []
    for start, end in zip(starts, ends):
        inside = (intervals.index >= start) & (intervals.index < end)
        row = {}
        for name, part in (("day", light), ("night", ~light)):
            obs = intervals.index[inside & usable & part]
            n = (inside & part).sum()
            mean = perInterval.reindex(obs).fillna(0).mean() if len(obs) else np.nan
            row[f"X_{name}"] = mean * n  # gaps filled with the observed mean
            row[f"cover_{name}"] = len(obs) / n if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fit(M, X):
    """Least squares through the origin, M = X @ k."""
    k, *_ = np.linalg.lstsq(X, M, rcond=None)
    return k


def main():
    config = readSettings(sys.argv[1])
    if len(sys.argv) > 2:
        with open(sys.argv[2], "rb") as f:
            insects, intervals = pickle.load(f)
        insects = analysis.addSampleFlags(insects, config)
    else:
        insects, intervals = analysis.loadSeason(config)
    mal = ancillary.readMalaise(config)
    weekly = mal[
        mal["duration_h"] >= config.insects.analysis.figures.malaise.minWeeklyH
    ]
    weekly = weekly.reset_index(drop=True)
    starts = weekly["start"].dt.tz_localize(None)
    ends = weekly["end"].dt.tz_localize(None)
    M = weekly["biomass_g"].values * 1000  # mg
    X = integrals(insects, intervals, config, starts, ends, "biomass_mg")
    ok = (X[["cover_day", "cover_night"]] >= 0.5).all(axis=1).values
    print(
        f"{ok.sum()} of {len(ok)} weekly samples with >= 50 % coverage by day and night"
    )
    Xd, Xn = X["X_day"].values[ok], X["X_night"].values[ok]
    Mo = M[ok]
    rng = np.random.default_rng(0)
    boot = {"one": [], "two": [], "ratio": []}
    for _ in range(2000):
        i = rng.integers(0, ok.sum(), ok.sum())
        boot["one"].append(fit(Mo[i], (Xd + Xn)[i, None])[0])
        k = fit(Mo[i], np.c_[Xd[i], Xn[i]])
        boot["two"].append(k)
        boot["ratio"].append(k[0] / k[1] if k[1] > 0 else np.nan)
    kOne = fit(Mo, (Xd + Xn)[:, None])[0]
    kDay = fit(Mo, Xd[:, None])[0]
    k2 = fit(Mo, np.c_[Xd, Xn])
    q = lambda v: np.nanpercentile(v, [16, 84])  # noqa: E731
    print(
        f"day + night as measured: k = {kOne:.3g} m3/s ({kOne*3600:.0f} m3/h), 68 % {q(boot['one'])*3600}"
    )
    print(f"day only (trap all hours): k = {kDay*3600:.0f} m3/h")
    print(
        f"day and night separately: k_day = {k2[0]*3600:.0f} m3/h, k_night = {k2[1]*3600:.0f} m3/h, "
        f"night inflation k_day/k_night = {k2[0]/k2[1]:.1f}, 68 % {q(boot['ratio'])}"
    )
    print("correlation of X_day and X_night:", np.corrcoef(Xd, Xn)[0, 1].round(2))
    print(
        "share of the night in the VISSS integral:",
        (Xn.sum() / (Xd.sum() + Xn.sum())).round(2),
    )
    for name, k in (("one", [kOne, kOne]), ("two", k2)):
        pred = k[0] * Xd + k[1] * Xn
        r2 = 1 - ((Mo - pred) ** 2).sum() / ((Mo - Mo.mean()) ** 2).sum()
        print(f"R2 ({name}): {r2:.2f}")


if __name__ == "__main__":
    main()
