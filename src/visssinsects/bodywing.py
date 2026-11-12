"""
Body and wing features of a single insect image.

Faithful port of the body/wing split of the original insect processing
(``legacy/code/detectionNewBodyPart.py``, inside the main loop of ``detectParticles``).
The input is the grey scale image of one particle (``particleBoxCropped``, pixels outside
of the particle mask set to 255) and its mask. The algorithm assumes that

1. the body is the darkest part of the insect and the wings are lighter (the dark mode of
   the grey value histogram is the body),
2. an ellipse fitted to the body outline gives body length (major axis), body width (minor
   axis), body angle and body area,
3. the mask minus the body is the wing, and the forewing length (FWL) is the longest line
   from the farthest wing tip to one of the four ellipse axis end points that runs mostly
   through the wing mask.

Where the legacy logic is questionable it is reproduced anyway and marked with
``# LEGACY:``. All lengths are in mm, areas in mm2 and angles in degrees.

Fallbacks (as in the legacy code)

* no histogram peak, no body contour, fewer than 5 contour points, or any exception during
  the evaluation: all features are NaN,
* body found, no wing pixels: ``FWL`` and ``FWL_angle`` are NaN, ``area_wings`` is 0,
* body found, wing found, but no wing line lies in the wing mask: ``FWL`` and
  ``FWL_angle`` are NaN, ``area_wings`` is the wing area.
"""

import math

import cv2
import numpy as np
from scipy.signal import find_peaks

FEATURE_NAMES = (
    "angle_body",
    "FWL",
    "FWL_angle",
    "area_wings",
    "body_length",
    "body_width",
    "body_area",
)

# index pairs of the (vertex1, vertex2, vertex1min, vertex2min) list that lie on the same
# ellipse axis
_SAME_AXIS_PAIRS = ([0, 1], [1, 0], [2, 3], [3, 2])
_RIGHT_ANGLES = (0, np.pi / 2, np.pi, 3 * np.pi / 2)


class _WingGeometry:
    """Ellipse vertices and wing mask shared by the wing tip evaluation."""

    def __init__(self, center, angleRad, vertices, wingMask):
        self.center = center
        # vertex1, vertex2 (major axis), vertex1min, vertex2min (minor axis)
        self.vertices = vertices
        self.wingMask = wingMask
        self.sectors = [
            (-math.pi / 4 + angleRad, math.pi / 4 + angleRad),
            (math.pi / 4 + angleRad, 3 * math.pi / 4 + angleRad),
            (3 * math.pi / 4 + angleRad, 5 * math.pi / 4 + angleRad),
            (5 * math.pi / 4 + angleRad, 7 * math.pi / 4 + angleRad),
        ]


def bodyWingFeatures(particleBoxCropped, particleBoxMask, cnt, slope):
    """
    Estimate body and wing properties of an insect.

    Parameters
    ----------
    particleBoxCropped : numpy.ndarray
        Grey scale (uint8) image of the particle, pixels outside of the mask are 255.
    particleBoxMask : numpy.ndarray
        Particle mask (uint8, 255 inside) of the same shape.
    cnt : numpy.ndarray
        Contour of the particle. Not used (the legacy code only used it to draw a mask
        that was never evaluated). Kept for API compatibility.
    slope : float
        Calibration slope of the camera in pixel per micrometre
        (``config.calibration.slope``).

    Returns
    -------
    dict
        ``angle_body`` (deg, OpenCV ellipse angle), ``FWL`` (mm), ``FWL_angle`` (deg),
        ``area_wings`` (mm2), ``body_length`` (mm), ``body_width`` (mm), ``body_area``
        (mm2). See the module docstring for the fallbacks.
    """
    # LEGACY: the original wraps only the ellipse and wing part in a try/except that appends
    # NaNs. Here everything is wrapped, which only matters for failures that crashed the
    # original run (e.g. a particle without histogram peak).
    try:
        return _bodyWingFeatures(particleBoxCropped, particleBoxMask, slope)
    except Exception:
        return _nanFeatures()


def _nanFeatures():
    return {name: np.nan for name in FEATURE_NAMES}


def _bodyWingFeatures(particleBoxCropped, particleBoxMask, slope):
    threshold = _bodyThreshold(particleBoxCropped)
    if threshold is None:
        # LEGACY: without a histogram peak the original used the thresholded image of the
        # previous particle (stale variable) or crashed with a NameError.
        return _nanFeatures()
    # pixels at or below the threshold are the dark body
    _, thresholded = cv2.threshold(
        particleBoxCropped, float(threshold), 255, cv2.THRESH_BINARY_INV
    )
    contours, _ = cv2.findContours(
        thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        # LEGACY: the original appended nothing in this case, which makes the output
        # lists shorter than the number of particles.
        return _nanFeatures()
    # the largest contour is assumed to be the body
    bodyContour = max(contours, key=cv2.contourArea)
    if len(bodyContour) < 5:  # fitEllipse needs at least 5 points
        return _nanFeatures()

    body = _fitBodyEllipse(bodyContour, slope)
    if body is None:
        return _nanFeatures()

    # wings = particle mask minus filled body contour
    bodyMask = np.zeros_like(particleBoxCropped)
    cv2.drawContours(bodyMask, [bodyContour], -1, 255, thickness=cv2.FILLED)
    wingMask = cv2.subtract(particleBoxMask, bodyMask)
    wingContours, _ = cv2.findContours(
        wingMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    geometry = _WingGeometry(
        body["center"], body["angleRad"], body["vertices"], wingMask
    )
    if len(wingContours) > 0:
        FWL, FWL_angle = _forewing(wingContours, geometry, slope)
    else:
        FWL = FWL_angle = np.nan
    # LEGACY: np.sum(generator) is deprecated; it evaluates to the builtin sum, so 0 for an
    # empty list of wing contours.
    areaWings = (sum(cv2.contourArea(c) for c in wingContours) / slope**2) * 1e-6  # mm2

    return {
        "angle_body": body["angle"],
        "FWL": FWL,
        "FWL_angle": FWL_angle,
        "area_wings": areaWings,
        "body_length": body["length"],
        "body_width": body["width"],
        "body_area": (cv2.contourArea(bodyContour) / slope**2) * 1e-6,  # mm2
    }


def _bodyThreshold(image):
    """
    Grey value threshold separating the dark body from the lighter wings.

    The histogram of the particle pixels (value 0 excluded, values 255 outside the mask
    are never a peak) is searched for peaks at least 20 grey levels apart. With one peak
    the threshold is 1.5 times the peak position, with several peaks it is halfway
    between two peaks around the middle of the list.

    Returns
    -------
    float or None
        Threshold or None if the histogram has no peak.
    """
    pixelValues = image[image > 0]
    hist, _ = np.histogram(pixelValues, bins=256, range=(0, 256))
    peaks, _ = find_peaks(hist, distance=20)
    if len(peaks) == 1:
        # LEGACY: 1.5 x peak position is not related to the histogram width and can exceed
        # the wing grey values for a bright body.
        return peaks[0] + 0.5 * peaks[0]
    if len(peaks) > 1:
        # LEGACY: for 2 or 3 peaks this is the gap between the first two peaks, for 4 or
        # 5 peaks the gap between the second and third peak, i.e. not necessarily the
        # gap that separates body from wings.
        mp = int(len(peaks) / 2) - 1
        return peaks[mp] + (peaks[mp + 1] - peaks[mp]) / 2
    return None


def _fitBodyEllipse(bodyContour, slope):
    """Fit an ellipse to the body and derive the end points of both axes."""
    ellipse = cv2.fitEllipse(bodyContour)
    (centerX, centerY), (minorAxis, majorAxis), angle = ellipse
    majorAxis, minorAxis = sorted([majorAxis, minorAxis], reverse=True)
    if np.isnan(majorAxis) or np.isnan(minorAxis):
        # LEGACY: the original executed ``return`` here, ending the whole detection run.
        return None

    # LEGACY: OpenCV's angle belongs to the first returned axis (width). The code assumes
    # that the major axis is perpendicular to it (angle + 90 deg) although the axes were
    # sorted by length afterwards. For ellipses with width > height the "major" vertices
    # lie on the minor axis.
    angleRadMinor = np.deg2rad(angle)
    angleRad = np.deg2rad(angle) + np.pi / 2
    halfMinor = minorAxis / 2
    halfMajor = majorAxis / 2
    v1minX = centerX + halfMinor * np.cos(angleRadMinor)
    v1minY = centerY + halfMinor * np.sin(angleRadMinor)
    v2minX = centerX - halfMinor * np.cos(angleRadMinor)
    v2minY = centerY - halfMinor * np.sin(angleRadMinor)
    v1X = centerX + halfMajor * np.cos(angleRad)
    v1Y = centerY + halfMajor * np.sin(angleRad)
    v2X = centerX - halfMajor * np.cos(angleRad)
    v2Y = centerY - halfMajor * np.sin(angleRad)

    # LEGACY: truncation to int pixels, no rounding
    vertices = [
        (int(v1X), int(v1Y)),
        (int(v2X), int(v2Y)),
        (int(v1minX), int(v1minY)),
        (int(v2minX), int(v2minY)),
    ]
    return {
        "center": (centerX, centerY),
        "angle": angle,
        "angleRad": angleRad,
        "vertices": vertices,
        "length": (np.sqrt((v2X - v1X) ** 2 + (v2Y - v1Y) ** 2) / slope) * 0.001,
        "width": (np.sqrt((v2minX - v1minX) ** 2 + (v2minY - v1minY) ** 2) / slope)
        * 0.001,
    }


def _forewing(wingContours, geometry, slope):
    """
    Forewing length and its angle from the wing contours.

    Parameters
    ----------
    wingContours : list
        Contours of the wing mask.
    geometry : _WingGeometry
        Body ellipse vertices and wing mask.
    slope : float
        Calibration slope in pixel per micrometre.

    Returns
    -------
    tuple of float
        FWL in mm and FWL_angle in degrees, NaN if no line lies in the wing mask.
    """
    vertices = geometry.vertices
    lines = []  # (length in px, (tip, vertex))
    for wingContour in wingContours:
        tips = _farthestPair(cv2.convexHull(wingContour).reshape(-1, 2))
        if tips is None:
            continue
        tip1, tip2 = tips
        distsA = [_distance(tip1, v) for v in vertices]
        distsB = [_distance(tip2, v) for v in vertices]
        orderA = np.argsort(distsA)
        # the tip with the larger summed distance to the four vertices (the one farther
        # from the body) is evaluated
        if sum(distsA) > sum(distsB):
            lines.extend(_linesForTipA(geometry, tip1, distsA, orderA))
        else:
            lines.extend(_linesForTipB(geometry, tip1, tip2, distsB, orderA))

    # keep only lines that are (again) mostly inside the wing mask
    validLines = [
        (length, tipVertex)
        for length, tipVertex in lines
        if _isLineInMask(tipVertex[0], tipVertex[1], geometry.wingMask)
    ]
    if not validLines:
        return np.nan, np.nan
    length, (tip, vertex) = max(validLines, key=lambda x: x[0])
    FWL = (length / slope) * 0.001  # mm
    FWL_angle = np.rad2deg(np.arctan2(tip[1] - vertex[1], tip[0] - vertex[0]))
    return FWL, FWL_angle


def _farthestPair(hullPoints):
    """Two convex hull points with the largest distance (first one found in case of ties)."""
    if len(hullPoints) < 2:
        return None
    diff = hullPoints[:, None, :].astype(np.int64) - hullPoints[None, :, :]
    dist2 = (diff**2).sum(axis=-1)
    dist2 = np.triu(dist2, k=1)  # i < j only
    if dist2.max() <= 0:
        return None
    i, j = np.unravel_index(np.argmax(dist2), dist2.shape)  # first maximum, row major
    return tuple(int(x) for x in hullPoints[i]), tuple(int(x) for x in hullPoints[j])


def _linesForTipA(geo, tip1, dists, orderA):
    """
    Candidate wing lines (length, (tip, vertex)) if the first tip is the evaluated one.

    The four vertices are indexed 0 to 3 (major axis end 1, 2, minor axis end 1, 2).
    If the two closest vertices lie on the same axis, the closest vertex whose line runs
    through the wing is taken. Otherwise the sector of the tip around the body decides
    between two vertices.
    """
    c, d, e, f = dists
    v1, v2, v1m, v2m = geo.vertices
    order = np.argsort(dists)

    if list(order[:2]) in _SAME_AXIS_PAIRS:
        for idx in order:
            if _isLineInMask(tip1, geo.vertices[idx], geo.wingMask):
                return [(dists[idx], (tip1, geo.vertices[idx]))]
        return []

    sector = _closestSector(_tipAngle(tip1, geo.center), geo.sectors)
    if sector == 0:
        a = _rightAngleDiff(_angleBetweenLines(tip1, v1, v1, v2))
        b = _rightAngleDiff(_angleBetweenLines(tip1, v1m, v1m, v2m))
        if a < b and _isLineInMask(tip1, v1, geo.wingMask):
            return [(c, (tip1, v1))]
        if a > b and _isLineInMask(tip1, v1m, geo.wingMask):
            return [(e, (tip1, v1m))]
        if a < b:
            return [(c, (tip1, v1))]
        if a > b:
            return [(e, (tip1, v1m))]
        return []
    if sector == 1:
        a = _rightAngleDiff(_angleBetweenLines(tip1, v1m, v1m, v2m))
        b = _rightAngleDiff(_angleBetweenLines(tip1, v2, v2, v1))
        if a < b and _isLineInMask(tip1, v1m, geo.wingMask):
            return [(e, (tip1, v1m))]
        if a > b and _isLineInMask(tip1, v2, geo.wingMask):
            return [(d, (tip1, v2))]
        # LEGACY: distance and vertex do not belong together in the two fall backs below
        # (dist to vertex2 with vertex1min, and the other way round)
        if a < b:
            return [(d, (tip1, v1m))]
        if a > b:
            return [(e, (tip1, v2))]
        return []
    if sector == 2:
        a = _rightAngleDiff(_angleBetweenLines(tip1, v2, v2, v1))
        b = _rightAngleDiff(_angleBetweenLines(tip1, v2m, v2m, v1m))
        if a < b and _isLineInMask(tip1, v2, geo.wingMask):
            # LEGACY: distance to vertex2 but vertex1min stored as end point
            return [(d, (tip1, v1m))]
        if a > b and _isLineInMask(tip1, v2m, geo.wingMask):
            return [(f, (tip1, v2m))]
        # neither line runs through the wing: take the better aligned vertex anyway
        # (as in the other sectors; the original raised a NameError here)
        if a < b:
            return [(d, (tip1, v2))]
        if a > b:
            return [(f, (tip1, v2m))]
        return []
    if sector == 3:
        a = _rightAngleDiff(_angleBetweenLines(tip1, v2m, v2m, v1m))
        b = _rightAngleDiff(_angleBetweenLines(tip1, v1, v1, v2))
        if a < b and _isLineInMask(tip1, v2m, geo.wingMask):
            return [(f, (tip1, v2m))]
        if a > b and _isLineInMask(tip1, v1, geo.wingMask):
            return [(c, (tip1, v1))]
        if a < b:
            return [(f, (tip1, v2m))]
        if a > b:
            return [(c, (tip1, v1))]
        return []

    # LEGACY: the sector bounds are not wrapped to +-pi, so the tip angle can fall outside
    # of all sectors (sector None)
    for idx in orderA:
        if _isLineInMask(tip1, geo.vertices[idx], geo.wingMask):
            return [(dists[idx], (tip1, geo.vertices[idx]))]
    idx = np.argmin(dists)
    return [(dists[idx], (tip1, geo.vertices[idx]))]


def _linesForTipB(geo, tip1, tip2, dists, orderA):
    """
    Candidate wing lines if the second tip is the evaluated one.

    Same logic as `_linesForTipA`, but the legacy code is a copy with several copy and
    paste differences, which are reproduced.
    """
    c, d, e, f = dists
    v1, v2, v1m, v2m = geo.vertices
    order = np.argsort(dists)

    if list(order[:2]) in _SAME_AXIS_PAIRS:
        # LEGACY: no ``break`` (unlike tip 1), so every vertex with a line in the wing
        # mask is added, up to four lines per tip. Lines outside the mask are dropped.
        return [
            (dists[idx], (tip2, geo.vertices[idx]))
            for idx in order
            if _isLineInMask(tip2, geo.vertices[idx], geo.wingMask)
        ]

    sector = _closestSector(_tipAngle(tip2, geo.center), geo.sectors)
    if sector == 0:
        a = _rightAngleDiff(_angleBetweenLines(tip2, v1, v1, v2))
        b = _rightAngleDiff(_angleBetweenLines(tip2, v1m, v1m, v2m))
        # LEGACY: mask tests use tip1 instead of tip2 in several places below, and the
        # first branch stores tip1 as the line start
        if a < b and _isLineInMask(tip2, v1, geo.wingMask):
            return [(c, (tip1, v1))]
        if a > b and _isLineInMask(tip1, v1m, geo.wingMask):
            return [(e, (tip2, v1m))]
        if a < b:
            return [(c, (tip2, v1))]
        if a > b:
            return [(e, (tip2, v1m))]
        return []
    if sector == 1:
        a = _rightAngleDiff(_angleBetweenLines(tip2, v1m, v1m, v2m))
        b = _rightAngleDiff(_angleBetweenLines(tip2, v2, v2, v1))
        if a < b and _isLineInMask(tip1, v1m, geo.wingMask):
            return [(e, (tip2, v1m))]
        if a > b and _isLineInMask(tip1, v2, geo.wingMask):
            return [(d, (tip2, v2))]
        # LEGACY: distance and vertex do not belong together (see tip 1)
        if a < b:
            return [(d, (tip2, v1m))]
        if a > b:
            return [(e, (tip2, v2))]
        return []
    if sector == 2:
        a = _rightAngleDiff(_angleBetweenLines(tip2, v2, v2, v1))
        b = _rightAngleDiff(_angleBetweenLines(tip2, v2m, v2m, v1m))
        if a < b and _isLineInMask(tip2, v2, geo.wingMask):
            return [(d, (tip2, v1m))]  # LEGACY: see tip 1
        if a > b and _isLineInMask(tip2, v2m, geo.wingMask):
            return [(f, (tip2, v2m))]
        if a < b:
            return [(d, (tip2, v2))]
        if a > b:
            return [(f, (tip2, v2m))]
        return []
    if sector == 3:
        a = _rightAngleDiff(_angleBetweenLines(tip2, v2m, v2m, v1m))
        b = _rightAngleDiff(_angleBetweenLines(tip2, v1, v1, v2))
        if a < b and _isLineInMask(tip2, v2m, geo.wingMask):
            return [(f, (tip2, v2m))]
        if a > b and _isLineInMask(tip1, v1, geo.wingMask):
            return [(c, (tip2, v1))]
        if a < b:
            return [(f, (tip2, v2m))]
        if a > b:
            return [(c, (tip2, v1))]
        return []

    # LEGACY: sector None. The loop runs over the vertex order of tip 1 (sorted_a_indices)
    # although distances and line start belong to tip 2.
    for idx in orderA:
        if _isLineInMask(tip2, geo.vertices[idx], geo.wingMask):
            return [(dists[idx], (tip2, geo.vertices[idx]))]
    idx = np.argmin(dists)
    return [(dists[idx], (tip2, geo.vertices[idx]))]


def _distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _tipAngle(point, center):
    """Angle (rad, -pi to pi) of a point as seen from the ellipse center."""
    return math.atan2(point[1] - center[1], point[0] - center[0])


def _closestSector(angle, sectorBoundaries):
    for i, (start, end) in enumerate(sectorBoundaries):
        if start <= angle <= end:
            return i
    return None


def _angleBetweenLines(p1, p2, p3, p4):
    """Angle (rad) between line p1-p2 and line p3-p4, pi/2 if one has zero length."""
    vector1 = np.array(p2) - np.array(p1)
    vector2 = np.array(p4) - np.array(p3)
    normProduct = np.linalg.norm(vector1) * np.linalg.norm(vector2)
    if normProduct == 0:
        return np.pi / 2
    return np.abs(np.arccos(np.dot(vector1, vector2) / normProduct))


def _rightAngleDiff(angle):
    """Smallest distance of an angle to 0, 90, 180 or 270 degrees."""
    # LEGACY: angles between lines are in [0, pi], so 3 pi / 2 is never the closest
    return min(np.abs(angle - target) for target in _RIGHT_ANGLES)


def _isLineInMask(tip, vertex, mask, threshold=0.7):
    """True if at least ``threshold`` of the pixels of the line tip-vertex are in the mask."""
    lineImg = np.zeros_like(mask)
    cv2.line(lineImg, tuple(tip), tuple(vertex), 1, 1)
    linePixels = np.count_nonzero(lineImg)
    lineInMask = np.count_nonzero(np.bitwise_and(lineImg, mask))
    # LEGACY: a line completely outside of the image has no pixels, ZeroDivisionError
    return (lineInMask / linePixels) >= threshold
