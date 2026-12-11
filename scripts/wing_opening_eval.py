"""
Effect of the opening of the wing mask (bodywing ``wingOpening``) on matched sharp insects.

The wing mask (insect minus body) also holds legs, antennae and the blurred rim around
the body, along which the forewing line can run. Opening it with an ellipse scaled to
its thickness (`bodywing.openWings`) removes these thin structures before the line is
searched. As in scripts/body_opening_eval.py, FWL and body length are recomputed from
the stored images of every matched sharp insect, and the agreement of the two cameras
measures the quality of the split. The body opening is that of the settings
(``insects.detection.bodyOpening``).

    python scripts/wing_opening_eval.py config/auwald_insects.yaml OUT.parquet DAY [DAY ...]
"""

from body_opening_eval import main


def _wing(fraction, minPx=3, regrowPx=0):
    return {"wingOpening": {"fraction": fraction, "minPx": minPx, "regrowPx": regrowPx}}


VARIANTS = {
    "none": {},
    "min3": _wing(0),
    "w0.1": _wing(0.1),
    "w0.2": _wing(0.2),
    "w0.3": _wing(0.3),
    "w0.2r2": _wing(0.2, regrowPx=2),
    "w0.3r3": _wing(0.3, regrowPx=3),
    "w0.4": _wing(0.4),
    "w0.5": _wing(0.5),
    "w0.4r3": _wing(0.4, regrowPx=3),
}

if __name__ == "__main__":
    main(VARIANTS)
