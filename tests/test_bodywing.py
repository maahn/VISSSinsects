"""Synthetic tests of the body/wing features."""

import cv2
import numpy as np
import pytest

from visssinsects import bodywing
from visssinsects.bodywing import FEATURE_NAMES, bodyWingFeatures

SLOPE = 0.017  # pixel per micrometre, i.e. 58.8 um per pixel
MM_PER_PIXEL = 0.001 / SLOPE


def _insect():
    """Dark elliptical body (~50 x 14 px) with two lighter wings in a 120 x 90 box."""
    h, w = 90, 120
    image = np.full((h, w), 200, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    # wings: lighter, drawn first and overlapped by the body
    for sign in (-1, 1):
        wing = np.array(
            [[60, 45 + sign * 5], [20, 45 + sign * 35], [95, 45 + sign * 30]]
        )
        cv2.fillPoly(image, [wing.astype(np.int32)], 150)
        cv2.fillPoly(mask, [wing.astype(np.int32)], 255)
    cv2.ellipse(image, (60, 45), (28, 7), 0, 0, 360, 40, -1)
    cv2.ellipse(mask, (60, 45), (28, 7), 0, 0, 360, 255, -1)
    cropped = image.copy()
    cropped[mask == 0] = 255
    return cropped, mask


def test_synthetic_insect():
    cropped, mask = _insect()
    cnt = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    res = bodyWingFeatures(cropped, mask, cnt, SLOPE)
    assert set(res) == set(FEATURE_NAMES)
    assert all(np.isfinite(res[k]) for k in FEATURE_NAMES)
    # body ellipse axes 56 x 14 px
    assert res["body_length"] == pytest.approx(56 * MM_PER_PIXEL, rel=0.2)
    assert res["body_width"] == pytest.approx(14 * MM_PER_PIXEL, rel=0.3)
    assert res["body_area"] == pytest.approx(np.pi * 28 * 7 * MM_PER_PIXEL**2, rel=0.2)
    # forewing: wing tips are 30-40 px from the body axis end points
    assert 5 * MM_PER_PIXEL < res["FWL"] < 80 * MM_PER_PIXEL
    assert res["area_wings"] > 0


def test_featureless_blob_has_no_wings():
    """Homogeneous blob: the whole blob is "body", no wing pixels left."""
    mask = np.zeros((60, 60), np.uint8)
    cv2.ellipse(mask, (30, 30), (20, 10), 0, 0, 360, 255, -1)
    cropped = np.where(mask > 0, 100, 255).astype(np.uint8)
    cnt = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    res = bodyWingFeatures(cropped, mask, cnt, SLOPE)
    assert res["body_length"] > 0
    assert np.isnan(res["FWL"]) and np.isnan(res["FWL_angle"])
    assert res["area_wings"] == 0
    assert res["body_area"] > 0


def test_empty_image_gives_nan():
    mask = np.zeros((30, 30), np.uint8)
    cropped = np.full((30, 30), 255, np.uint8)
    res = bodyWingFeatures(cropped, mask, np.zeros((0, 1, 2), np.int32), SLOPE)
    assert set(res) == set(FEATURE_NAMES)
    assert all(np.isnan(v) for v in res.values())


def _geometry(wingMask):
    """Body ellipse with the major axis along x, centre (50, 50), half axes 30 and 10."""
    vertices = [(80, 50), (20, 50), (50, 40), (50, 60)]
    return bodywing._WingGeometry((50.0, 50.0), 0.0, vertices, wingMask)


@pytest.mark.parametrize("tipFunc", ["A", "B"])
def test_left_sector_without_wing_line_gives_a_line(tipFunc):
    """Tip left of the body, no line in the wing mask: nearest aligned vertex is used."""
    geo = _geometry(np.zeros((100, 100), np.uint8))
    tip = (5, 48)
    dists = [bodywing._distance(tip, v) for v in geo.vertices]
    if tipFunc == "A":
        lines = bodywing._linesForTipA(geo, tip, dists, np.argsort(dists))
    else:
        lines = bodywing._linesForTipB(geo, (0, 0), tip, dists, np.argsort(dists))
    assert len(lines) == 1
    length, (start, end) = lines[0]
    assert start == tip
    assert length == pytest.approx(bodywing._distance(start, end))


@pytest.mark.parametrize("tip", [(95, 52), (45, 95), (5, 48), (55, 5), (90, 90)])
@pytest.mark.parametrize("which", ["A", "B"])
def test_line_length_belongs_to_line_end_points(tip, which):
    """Whatever branch is taken, the stored length is the length of the stored line."""
    geo = _geometry(np.zeros((100, 100), np.uint8))
    dists = [bodywing._distance(tip, v) for v in geo.vertices]
    order = np.argsort(dists)
    if which == "A":
        lines = bodywing._linesForTipA(geo, tip, dists, order)
    else:
        lines = bodywing._linesForTipB(geo, (0, 0), tip, dists, order)
    assert lines
    for length, (start, end) in lines:
        assert length == pytest.approx(bodywing._distance(start, end))
