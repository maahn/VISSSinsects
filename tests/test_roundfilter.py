"""Tests for the removal of round detections (raindrops) before tracking."""

import addict
import numpy as np
import xarray as xr

from visssinsects.tracking import isRound


def _config(enabled=True):
    return addict.Dict(
        insects={
            "roundFilter": {
                "enabled": enabled,
                "minAspectRatio": 0.75,
                "maxComplexity": 1.15,
            }
        }
    )


def _dat():
    r = 10.0
    area = np.array([np.pi * r**2] * 3)
    # circle, elongated insect-like, round but ragged outline
    perimeter = np.array([2 * np.pi * r, 2 * np.pi * r * 1.4, 2 * np.pi * r * 1.3])
    aspectRatio = np.array([[0.95, 0.95, 0.95], [0.4, 0.4, 0.4], [0.9, 0.9, 0.9]])
    return xr.Dataset(
        {
            "area": ("pid", area),
            "perimeter": ("pid", perimeter),
            "aspectRatio": (("pid", "fitMethod"), aspectRatio),
        }
    )


def test_round_flagged_only_if_round_and_smooth():
    assert isRound(_dat(), _config()).tolist() == [True, False, False]


def test_disabled():
    assert not isRound(_dat(), _config(enabled=False)).any()
