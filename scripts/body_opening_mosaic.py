"""
Mosaic of the body/wing split with and without opening of the body mask.

Rows: random matched sharp insects of a day (largest leader frame of each); columns:
opening sizes. Body outline magenta, body axis blue, FWL line orange.

    python scripts/body_opening_mosaic.py config/auwald_insects.yaml OUT.png DAY [N] [SEED]
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from VISSSlib import tools

from visssinsects import bodywing, config as cfgModule, paths

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from body_opening_eval import trackFrames  # noqa: E402

VARIANTS = [0, 0.4, 0.6, 0.8]


def main():
    configFile, out, day = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    config = cfgModule.readSettings(configFile)
    slope = config.calibration.slope
    with xr.open_dataset(paths.levelFile(config, "level3insects", "both", day)) as ds:
        ins = ds.drop_dims("interval").to_dataframe().reset_index()
    ins = ins[
        ins["enough_frames"].astype(bool)
        & ins["sharp"].astype(bool)
        & (ins["camera"] == "both")
    ]
    ins = ins.sample(min(n, len(ins)), random_state=seed)
    frames = trackFrames(config, "leader", day)
    fig, axes = plt.subplots(
        len(ins), len(VARIANTS), figsize=(2.2 * len(VARIANTS), 2.0 * len(ins))
    )
    archives = {}
    for r, (_, insect) in enumerate(ins.iterrows()):
        ids = str(insect["leader_track"]).split(";")
        det = frames[frames["track_global"].isin(ids)]
        d = det.loc[det["Dmax"].idxmax()]
        if d["archive"] not in archives:
            archives[d["archive"]] = tools.imageZipFile(d["archive"], mode="r")
        im = archives[d["archive"]].extractnpy("%07i" % d["pid"])
        img, mask = im[..., 0], im[..., 1]
        crop = img.copy()
        crop[mask == 0] = 255
        for c, v in enumerate(VARIANTS):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            g = bodywing.bodyWingGeometry(crop, mask, slope, bodyOpening=v or None)
            title = f"open {v:g}"
            if g is not None:
                cnt = g["bodyContour"][:, 0, :]
                ax.plot(*np.r_[cnt, cnt[:1]].T, color="m", lw=0.8)
                v1, v2 = g["body"]["vertices"][:2]
                ax.plot([v1[0], v2[0]], [v1[1], v2[1]], color="tab:blue", lw=1)
                if g["fwlLine"] is not None:
                    t, vx = g["fwlLine"]
                    ax.plot([t[0], vx[0]], [t[1], vx[1]], color="tab:orange", lw=1)
                f = g["features"]
                title += f"\nBL {f['body_length']:.1f} FWL {f['FWL']:.1f} mm"
            ax.set_title(title, fontsize=6)
            ax.axis("off")
        axes[r, 0].text(
            -0.05,
            0.5,
            insect["insect_id"][-10:],
            transform=axes[r, 0].transAxes,
            rotation=90,
            va="center",
            ha="right",
            fontsize=5,
        )
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main()
