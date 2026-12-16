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


def test_left_sector_without_preferred_line_takes_other_vertex():
    """Tip left of the body, only the line to one vertex runs through the wing."""
    mask = np.zeros((100, 100), np.uint8)
    cv2.line(mask, (5, 48), (50, 60), 255, 1)
    geo = _geometry(mask)
    tip = (5, 48)
    dists = [bodywing._distance(tip, v) for v in geo.vertices]
    ((length, (start, end)),) = bodywing._linesForTip(geo, tip, dists)
    assert start == tip and end == (50, 60)
    assert length == pytest.approx(bodywing._distance(start, end))


@pytest.mark.parametrize("tip", [(95, 52), (45, 95), (5, 48), (55, 5), (90, 90)])
def test_line_length_belongs_to_line_end_points(tip):
    """Whatever branch is taken, the stored length is the length of the stored line."""
    geo = _geometry(np.full((100, 100), 255, np.uint8))
    dists = [bodywing._distance(tip, v) for v in geo.vertices]
    lines = bodywing._linesForTip(geo, tip, dists)
    assert lines
    for length, (start, end) in lines:
        assert length == pytest.approx(bodywing._distance(start, end))


def test_second_tip_uses_its_own_mask_tests_and_start_point():
    """Evaluating tip 2 gives lines that start at tip 2 and are tested for tip 2."""
    mask = np.zeros((100, 100), np.uint8)
    # horizontal strip of wing from the left tip to the left end of the major axis
    mask[45:55, 0:25] = 255
    geo = _geometry(mask)
    tip = (3, 50)
    dists = [bodywing._distance(tip, v) for v in geo.vertices]
    ((length, (start, end)),) = bodywing._linesForTip(geo, tip, dists)
    assert start == tip and end == (20, 50)
    assert length == pytest.approx(17.0)


def test_same_axis_branch_stops_at_first_valid_line():
    """Two nearest vertices on one axis: only the closest valid vertex is returned."""
    mask = np.full((100, 100), 255, np.uint8)
    geo = _geometry(mask)
    tip = (50, 20)  # above the body, nearest are the minor axis vertices
    dists = [bodywing._distance(tip, v) for v in geo.vertices]
    assert len(bodywing._linesForTip(geo, tip, dists)) == 1


@pytest.mark.parametrize("axisAngle", np.deg2rad([0, 60, 91, 150, 179, 200, 269]))
def test_sectors_cover_the_full_circle(axisAngle):
    """Every tip angle gives one of four sectors, centred on the axis directions."""
    for k in range(4):
        for offset in (-0.7, 0.0, 0.7):
            tipAngle = np.angle(np.exp(1j * (axisAngle + k * np.pi / 2 + offset)))
            assert bodywing._sector(tipAngle, axisAngle) == k


@pytest.mark.parametrize("angle", range(0, 180, 15))
def test_major_axis_vertices_lie_on_the_long_axis(angle):
    """The first two vertices are the end points of the longer ellipse axis."""
    img = np.zeros((120, 120), np.uint8)
    cv2.ellipse(img, (60, 60), (40, 10), angle, 0, 360, 255, -1)
    cnt = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    body = bodywing._fitBodyEllipse(cnt, SLOPE)
    v1, v2, v1m, v2m = body["vertices"]
    assert bodywing._distance(v1, v2) == pytest.approx(80, abs=4)
    assert bodywing._distance(v1m, v2m) == pytest.approx(20, abs=4)
    direction = np.array(v2) - np.array(v1)
    expected = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    assert abs(np.dot(direction, expected)) / np.linalg.norm(direction) > 0.99


def test_no_histogram_peak_gives_nan_without_stale_state():
    """A flat grey value histogram has no peak: NaN, also after a valid particle."""
    cropped, mask, cnt = _insect_with_contour()
    assert np.isfinite(bodyWingFeatures(cropped, mask, cnt, SLOPE)["body_length"])
    flat = np.arange(1, 255, dtype=np.uint8)
    flat = np.tile(np.arange(1, 255, dtype=np.uint8), (4, 1))
    res = bodyWingFeatures(flat, np.full(flat.shape, 255, np.uint8), cnt, SLOPE)
    assert all(np.isnan(v) for v in res.values())
    # and the valid one is unaffected afterwards
    assert np.isfinite(bodyWingFeatures(cropped, mask, cnt, SLOPE)["body_length"])


def _insect_with_contour():
    cropped, mask = _insect()
    cnt = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    return cropped, mask, cnt


def test_angle_between_parallel_lines_is_not_nan():
    """Rounding of the cosine slightly above 1 must not give NaN."""
    angle = bodywing._angleBetweenLines((0, 0), (3, 3), (0, 0), (7, 7))
    assert angle == pytest.approx(0, abs=1e-6)
    angle = bodywing._angleBetweenLines((0, 0), (1, 1), (5, 5), (-4, -4))
    assert angle == pytest.approx(np.pi, abs=1e-6)


def test_line_outside_of_the_image_is_not_in_mask():
    mask = np.full((20, 20), 255, np.uint8)
    assert not bodywing._isLineInMask((100, 100), (120, 130), mask)


def test_bugs_are_not_hidden(monkeypatch):
    """Exceptions other than OpenCV errors are raised, not turned into NaN."""

    def broken(*args, **kwargs):
        raise NameError("boom")

    monkeypatch.setattr(bodywing, "_forewingLine", broken)
    cropped, mask, cnt = _insect_with_contour()
    with pytest.raises(NameError):
        bodyWingFeatures(cropped, mask, cnt, SLOPE)


def _check():
    return {
        "minFractionInInsect": 0.9,
        "maxBaseDistancePx": 2,
        "minTipWidthPx": 3,
        "minTipRatio": 0.5,
    }


def _masks():
    """Body (disc at 30, 30), a broad wing to the right, a thin leg to the left."""
    body = np.zeros((60, 100), np.uint8)
    cv2.circle(body, (30, 30), 8, 255, -1)
    wing = np.zeros_like(body)
    cv2.rectangle(wing, (38, 24), (80, 36), 255, -1)
    cv2.line(wing, (22, 30), (2, 30), 255, 1)  # leg
    particle = cv2.bitwise_or(body, wing)
    return particle, body, wing


def test_check_accepts_wing():
    particle, body, wing = _masks()
    assert bodywing.checkFWLLine((80, 30), (38, 30), particle, body, wing, _check())


def test_check_rejects_leg():
    particle, body, wing = _masks()
    m = bodywing.lineMetrics((2, 30), (22, 30), particle, body, wing)
    assert m["tipWidth"] < 3
    assert not bodywing.checkFWLLine((2, 30), (22, 30), particle, body, wing, _check())


def test_check_rejects_line_outside_image():
    particle, body, wing = _masks()
    # tip far outside the image: only the part inside is on the insect
    assert not bodywing.checkFWLLine(
        (160, 30), (38, 30), particle, body, wing, _check()
    )


def test_check_rejects_margin_line():
    particle, body, wing = _masks()
    # a line along the body margin: base and tip both close to the body
    margin = np.zeros_like(body)
    cv2.circle(margin, (30, 30), 11, 255, 3)
    particle = cv2.bitwise_or(particle, margin)
    wing = cv2.bitwise_or(wing, margin)
    m = bodywing.lineMetrics((30, 41), (38, 32), particle, body, wing)
    assert m["tipRatio"] < 0.5
    assert not bodywing.checkFWLLine((30, 41), (38, 32), particle, body, wing, _check())


def test_body_opening_removes_thin_dark_structures():
    """A thin dark line attached to the body is part of the body unless opened."""
    img = np.full((80, 120), 200, np.uint8)
    cv2.ellipse(img, (40, 40), (15, 8), 0, 0, 360, 20, -1)  # body, 30 px long
    cv2.line(img, (55, 40), (115, 40), 20, 2)  # dark vein, 2 px wide
    mask = (img < 150).astype(np.uint8) * 255
    crop = img.copy()
    crop[mask == 0] = 255
    slope = 1 / 58.82
    plain = bodywing.bodyWingGeometry(crop, mask, slope)
    opened = bodywing.bodyWingGeometry(crop, mask, slope, bodyOpening=0.6)
    assert plain["features"]["body_length"] > 1.5 * opened["features"]["body_length"]
    # the opened body is the ellipse: about 30 px long
    assert abs(opened["features"]["body_length"] / (58.82e-3) - 30) < 5


def test_open_body_keeps_small_masks():
    mask = np.zeros((10, 10), np.uint8)
    mask[4:6, 2:8] = 255  # 2 px thick: kernel below 2 px, unchanged
    assert np.array_equal(bodywing.openBody(mask, 0.6), mask)


def test_open_body_mask_filling_crop():
    # a dark region filling the whole crop has no background pixel; the crop edge
    # counts as background (was an infinite distance and an OverflowError)
    mask = np.full((17, 12), 255, np.uint8)
    out = bodywing.openBody(mask, 0.6)
    assert out.shape == mask.shape
    assert out.any()


def test_openWings_removes_legs_keeps_wing():
    mask = np.zeros((60, 60), np.uint8)
    mask[10:40, 10:40] = 255  # wing, 30 px wide
    mask[45:47, 5:55] = 255  # leg, 2 px wide
    opened = bodywing.openWings(mask, 0.2, minPx=3)
    assert opened[45:47].max() == 0
    assert opened[15:35, 15:35].min() == 255
    # regrowth restores corners within the original mask only
    rounded = bodywing.openWings(mask, 0.3, minPx=3)
    regrown = bodywing.openWings(mask, 0.3, minPx=3, regrowPx=3)
    assert rounded[10, 10] == 0 and regrown[10, 10] == 255
    assert not np.any((regrown > 0) & (mask == 0))
    # a thin rim alone disappears with minPx, stays without
    rim = np.zeros((40, 40), np.uint8)
    rim[10:30, 10:12] = 255
    assert bodywing.openWings(rim, 0.2, minPx=3).max() == 0
    assert np.array_equal(bodywing.openWings(rim, 0.2), rim)


def test_feret_length_of_a_bar():
    mask = np.zeros((20, 40), np.uint8)
    mask[8:12, 5:35] = 255
    assert bodywing.feretLength(mask) == pytest.approx(np.hypot(29, 3) + 1)
    assert np.isnan(bodywing.feretLength(np.zeros((5, 5), np.uint8)))
    # end points: opposite corners of the bar
    p1, p2, length = bodywing.feretLine(mask)
    assert length == pytest.approx(np.hypot(*(p1 - p2)) + 1)
    assert sorted([p1[0], p2[0]]) == [5, 34]
    assert bodywing.feretLine(np.zeros((5, 5), np.uint8)) is None


def test_leg_free_length_ignores_legs():
    # body + spread wings 30 px long, thin legs reaching 60 px
    mask = np.zeros((80, 80), np.uint8)
    cv2.ellipse(mask, (40, 40), (15, 5), 0, 0, 360, 255, -1)
    cv2.line(mask, (40, 40), (40, 79), 255, 2)
    cv2.line(mask, (40, 40), (5, 75), 255, 2)
    withLegs = bodywing.feretLength(mask)
    legFree = bodywing.legFreeLength(mask, 5, SLOPE) / MM_PER_PIXEL
    assert withLegs > 50
    assert 28 <= legFree <= 33


def test_legfree_all_pieces():
    import cv2

    from visssinsects.bodywing import legFreeLength

    mask = np.zeros((40, 80), np.uint8)
    cv2.rectangle(mask, (5, 10), (30, 25), 255, -1)
    cv2.rectangle(mask, (40, 10), (70, 25), 255, -1)  # separate piece (wing)
    largest = legFreeLength(mask, 5, 1e-3)
    both = legFreeLength(mask, 5, 1e-3, allPieces=True)
    assert both > largest
    assert both == pytest.approx(np.hypot(65, 15) + 1, abs=1.5)
