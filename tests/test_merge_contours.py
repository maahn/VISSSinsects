"""Tests of the merging of close contours."""

import numpy as np

from visssinsects.detection import _mergeCloseContours


def _square(x, y, size=10):
    pts = [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]
    return np.array(pts, np.int32).reshape(-1, 1, 2)


def test_far_contours_stay_separate():
    cnts = [_square(0, 0), _square(100, 0)]
    out = _mergeCloseContours(list(cnts), 10)
    assert len(out) == 2


def test_chain_is_merged_transitively_and_losslessly():
    # A-B and B-C are 5 px apart, A-C 25 px; B is listed last
    a, c, b = _square(0, 0), _square(30, 0), _square(15, 0)
    out = _mergeCloseContours([a, c, b], 10)
    assert len(out) == 1
    assert len(out[0]) == 12
    points = {tuple(p) for p in out[0].reshape(-1, 2)}
    assert points == {tuple(p) for cnt in (a, b, c) for p in cnt.reshape(-1, 2)}


def test_one_contour_absorbing_several_keeps_all_points():
    # B and C both close to A (but not to each other)
    a = _square(20, 20)
    b = _square(0, 20)
    c = _square(40, 20)
    d = _square(200, 200)
    out = _mergeCloseContours([a, b, c, d], 12)
    assert sorted(len(o) for o in out) == [4, 12]


def test_empty_list():
    assert _mergeCloseContours([], 10) == []


def test_final_opening_keeps_extent_erosion_shrinks():
    import cv2
    from addict import Dict

    from visssinsects.detection import _finalMorphology

    mask = np.zeros((40, 60), np.uint8)
    cv2.ellipse(mask, (30, 20), (20, 8), 0, 0, 360, 255, -1)
    cv2.line(mask, (30, 20), (30, 39), 255, 1)  # leg, 1-2 px wide
    extent = {}
    for op in ("erode", "open"):
        cfg = Dict(
            {"insects": {"detection": {"erodeKernel": [3, 3], "finalOperation": op}}}
        )
        res = cv2.morphologyEx(mask, *_finalMorphology(cfg))
        cols = np.flatnonzero(res.any(0))
        extent[op] = cols[-1] - cols[0] + 1
        assert not res[35:, 30].any()  # leg removed
    full = np.flatnonzero(mask.any(0))
    assert extent["open"] == full[-1] - full[0] + 1
    assert extent["erode"] == extent["open"] - 2
