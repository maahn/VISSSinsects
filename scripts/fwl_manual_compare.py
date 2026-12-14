"""
Compare the manual forewing lengths with the automatic ones of every variant.

The manual measurements of the frames drawn by scripts/fwl_manual_sample.py are one
JSON file per frame (as exported from the measuring page: ``status`` "measured" with
``fwlMm`` and the clicked ``base``/``tip``, or "none" if no forewing was visible;
``unsure`` flags uncertain measurements).

    python scripts/fwl_manual_compare.py KEY.parquet JSONDIR
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from wing_opening_eval import VARIANTS


def readManual(jsonDir):
    rows = []
    for fname in sorted(glob.glob(os.path.join(jsonDir, "*.json"))):
        with open(fname) as f:
            doc = json.load(f)
        data = doc.get("data", doc)
        rows.append(
            {
                "id": doc.get("id", os.path.splitext(os.path.basename(fname))[0]),
                "status": data.get("status"),
                "manual": data.get("fwlMm", np.nan),
                "unsure": bool(data.get("unsure", False)),
            }
        )
    return pd.DataFrame(rows)


def compare(df):
    out = {}
    measured = df["status"] == "measured"
    for v in VARIANTS:
        auto = df[f"FWL_{v}"]
        both = measured & auto.notna()
        logr = np.log(auto[both] / df.loc[both, "manual"])
        out[v] = {
            "auto_given_manual": auto[measured].notna().mean(),
            "auto_given_none": auto[df["status"] == "none"].notna().mean(),
            "n_pairs": int(both.sum()),
            "median_ratio": np.exp(np.median(logr)),
            "median_abs_err": np.exp(np.median(np.abs(logr))) - 1,
            "within_20pc": np.mean(np.abs(logr) < np.log(1.2)),
            "rho": auto[both].corr(df.loc[both, "manual"], method="spearman"),
        }
    return pd.DataFrame(out).T


def main():
    key = pd.read_parquet(sys.argv[1])
    manual = readManual(sys.argv[2])
    df = key.merge(manual, on="id", how="inner")
    print(
        f"{len(df)} frames: {(df['status'] == 'measured').sum()} measured "
        f"({df['unsure'][df['status'] == 'measured'].sum()} unsure), "
        f"{(df['status'] == 'none').sum()} without a visible forewing"
    )
    pd.set_option("display.width", 200)
    print("all")
    print(compare(df).round(3).to_string())
    print("without unsure")
    print(compare(df[~df["unsure"]]).round(3).to_string())


if __name__ == "__main__":
    main()
