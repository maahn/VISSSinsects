"""
Single-camera insects with a simultaneous track in the other camera: missed matches?

For every level 3 insect seen by one camera only, the insects of the other camera that
were in the image at the same time are looked up. For such pairs the vertical centroid
positions are compared in the frames both cameras saw: the cameras look horizontally
from perpendicular directions, so one insect has (nearly) the same image row y in both.
The expected difference (offset) and its spread are taken from the matched insects of
the same day. A pair of two single-camera insects whose y agree like matched insects
do is a candidate missed match.

    python scripts/single_camera_check.py config/auwald_insects.yaml OUT.parquet DAY [DAY ...]
    python scripts/single_camera_check.py --analyse OUT.parquet
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed

from visssinsects import config as cfgModule
from visssinsects import paths
from visssinsects.quicklooks import dayDetections

ROLES = ("leader", "follower")


def _ids(value):
    value = str(value)
    return [t for t in value.split(";") if t not in ("", "nan", "None")]


def insectFrames(det, insects, role):
    """Detections of one camera with the insect id, one row per insect and frame."""
    rows = []
    for _, ins in insects.iterrows():
        for t in _ids(ins[f"{role}_track"]):
            rows.append((t, ins["insect_id"]))
    owner = pd.DataFrame(rows, columns=["track_global", "insect_id"])
    d = det.merge(owner, on="track_global")
    d = d.sort_values(["capture_time", "Dmax"], ascending=[True, False])
    d = d.drop_duplicates(["insect_id", "capture_time"])
    return d[["insect_id", "capture_time", "x", "y"]].sort_values("capture_time")


def commonFrames(a, b, tolerance):
    """Frames of insect a with the nearest frame of insect b within the tolerance."""
    m = pd.merge_asof(
        a.sort_values("capture_time"),
        b.sort_values("capture_time"),
        on="capture_time",
        direction="nearest",
        tolerance=tolerance,
        suffixes=("_a", "_b"),
    )
    return m.dropna(subset=["y_b"])


def evaluateDay(configFile, day):
    config = cfgModule.readSettings(configFile)
    fname = paths.levelFile(config, "level3insects", "both", day)
    try:
        with xr.open_dataset(fname) as ds:
            ins = ds.drop_dims("interval").to_dataframe().reset_index()
    except FileNotFoundError:
        return pd.DataFrame(), pd.DataFrame()
    tol = pd.Timedelta(seconds=0.5 / config["fps"])
    fr = {r: insectFrames(dayDetections(config, day, r), ins, r) for r in ROLES}
    byId = {r: dict(tuple(fr[r].groupby("insect_id"))) for r in ROLES}

    # offset and spread of y (leader - follower) of matched insects
    matched = ins[ins["matched"].astype(bool)]
    dy = []
    for i in matched["insect_id"]:
        if i in byId["leader"] and i in byId["follower"]:
            m = commonFrames(byId["leader"][i], byId["follower"][i], tol)
            if len(m):
                dy.append(np.median(m["y_a"] - m["y_b"]))
    dy = np.array(dy)
    offset = np.median(dy) if len(dy) else np.nan
    matchedTab = pd.DataFrame({"day": day, "dy": dy})

    # single-camera insects and the insects of the other camera at the same time
    ins = ins.set_index("insect_id")
    span = ins[["start_time", "end_time"]]
    rows = []
    for role, other in (("leader", "follower"), ("follower", "leader")):
        single = ins[(~ins["matched"].astype(bool)) & (ins["camera"] == role)]
        others = ins[ins[f"{other}_track"].map(lambda v: len(_ids(v)) > 0)]
        for i, s in single.iterrows():
            cand = others[
                (others["start_time"] <= s["end_time"])
                & (others["end_time"] >= s["start_time"])
            ]
            row = {
                "day": day,
                "insect_id": i,
                "camera": role,
                "n_frames": s["n_frames"],
                "enough_frames": bool(s["enough_frames"]),
                "sharp": bool(s["sharp"]),
                "n_other": len(cand),
                "n_other_single": int((~cand["matched"].astype(bool)).sum()),
                "best_other": None,
                "best_other_matched": np.nan,
                "best_common": 0,
                "best_dy": np.nan,
            }
            best = None
            for j, c in cand.iterrows():
                if i not in byId[role] or j not in byId[other]:
                    continue
                m = commonFrames(byId[role][i], byId[other][j], tol)
                if len(m) == 0:
                    continue
                d = m["y_a"] - m["y_b"] if role == "leader" else m["y_b"] - m["y_a"]
                dev = abs(np.median(d) - offset)
                if best is None or dev < best[0]:
                    best = (dev, j, len(m), bool(c["matched"]))
            if best is not None:
                row.update(
                    best_dy=best[0],
                    best_other=best[1],
                    best_common=best[2],
                    best_other_matched=float(best[3]),
                )
                # matched partner: time between this insect and the partner's track in
                # the same camera (negative: they overlap) -> split track?
                j = best[1]
                if best[3] and j in byId[role]:
                    a, b = byId[role][i]["capture_time"], byId[role][j]["capture_time"]
                    gap = max(a.min(), b.min()) - min(a.max(), b.max())
                    row["samecam_gap_s"] = gap / pd.Timedelta(seconds=1)
            rows.append(row)
    return pd.DataFrame(rows), matchedTab


def analyse(out):
    df = pd.read_parquet(out)
    dy = pd.read_parquet(out.replace(".parquet", "_matched.parquet"))
    dev = (dy["dy"] - dy.groupby("day")["dy"].transform("median")).abs()
    q95 = np.nanquantile(dev, 0.95)
    print(
        f"matched insects: {len(dy)}; |dy - daily offset| median {dev.median():.1f} px,"
    )
    print(
        f"  95 % {q95:.1f} px; daily offsets {dy.groupby('day')['dy'].median().describe()[['min', '50%', 'max']].round(1).tolist()} px"
    )
    print(
        "  quantiles 50/75/90/95 %:",
        np.nanquantile(dev, [0.5, 0.75, 0.9, 0.95]).round(1).tolist(),
    )
    limit = np.nanquantile(dev, 0.9)
    if "samecam_gap_s" not in df:
        df["samecam_gap_s"] = np.nan
    for name, sel in (
        ("all single-camera", np.ones(len(df), bool)),
        (">= 7 frames", df["enough_frames"]),
        ("sharp, >= 7 frames", df["enough_frames"] & df["sharp"]),
    ):
        d = df[sel]
        n = len(d)
        cons = d["best_dy"] <= limit
        single = cons & (d["best_other_matched"] == 0)
        withMatched = cons & (d["best_other_matched"] == 1)
        split = withMatched & (d["samecam_gap_s"] >= 0)
        print(
            f"{name:20s} n={n:6d}: insect in the other camera at the same time "
            f"{(d['n_other'] > 0).mean():.1%}, in a common frame "
            f"{(d['best_common'] > 0).mean():.1%}; at consistent y (<= {limit:.0f} px): "
            f"single-camera partner {single.mean():.1%} (n={single.sum()}), "
            f"matched partner {withMatched.mean():.1%} (n={withMatched.sum()}), "
            f"of these not overlapping its track in the same camera {split.sum()}"
        )
    d = df[df["best_common"] > 0]
    print(
        "\n|dy - offset| of the best partner [px], single-camera insects with a common frame:"
    )
    print(
        d["best_dy"].describe(percentiles=[0.1, 0.25, 0.5, 0.75]).round(1).to_string()
    )
    # chance level: |dy| for random pairs, y roughly uniform over 1024 px -> median ~ 300 px
    for m in (False, True):
        s = d[d["best_other_matched"] == m]
        print(
            f"partner {'matched' if m else 'single'}: n={len(s)}, "
            f"y consistent {np.mean(s['best_dy'] <= q95):.0%}, "
            f"median common frames {s['best_common'].median():.0f}"
        )


def main():
    if sys.argv[1] == "--analyse":
        analyse(sys.argv[2])
        return
    configFile, out, days = sys.argv[1], sys.argv[2], sys.argv[3:]
    parts = Parallel(n_jobs=min(len(days), 64))(
        delayed(evaluateDay)(configFile, d) for d in days
    )
    pd.concat([p[0] for p in parts], ignore_index=True).to_parquet(out)
    pd.concat([p[1] for p in parts], ignore_index=True).to_parquet(
        out.replace(".parquet", "_matched.parquet")
    )
    analyse(out)


if __name__ == "__main__":
    main()
