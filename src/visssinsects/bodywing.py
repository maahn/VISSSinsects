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

Optional geometric check of the FWL line (``lineCheck``, `checkFWLLine`): the legacy
rule accepts any line that runs mostly through the wing mask, but the wing mask (insect
mask minus body) also holds legs, antennae and the blurred margin of the body, and the
test only covered the part of the line inside the image. With the check, a line is only
accepted if it lies inside the insect, starts at the body, is wide at the tip (not a leg)
and ends away from the body (not the margin).

Fallbacks (as in the legacy code)

* no histogram peak, no body contour, fewer than 5 contour points, or an OpenCV error on
  a degenerate shape: all features are NaN (other exceptions are not caught),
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
        self.angleRad = angleRad


def bodyWingFeatures(
    particleBoxCropped,
    particleBoxMask,
    cnt,
    slope,
    lineCheck=None,
    bodyOpening=None,
    wingOpening=None,
):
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
    lineCheck : dict, optional
        Geometric check of the FWL line, see `checkFWLLine`; None: legacy rule only.
    bodyOpening : float, optional
        Morphological opening of the dark body mask with an ellipse whose diameter is
        this fraction of the thickness of the mask (diameter of its largest inscribed
        circle). It removes structures that are much thinner than the body (wing veins,
        legs, antennae) and cuts dark wings from the body. None: no opening.
    wingOpening : dict, optional
        Opening of the wing mask (insect minus body) before the forewing line is
        searched, see `openWings` (keys ``fraction``, ``minPx``, ``regrowPx``). None:
        the wing mask is used as it is.

    Returns
    -------
    dict
        ``angle_body`` (deg, OpenCV ellipse angle), ``FWL`` (mm), ``FWL_angle`` (deg),
        ``area_wings`` (mm2), ``body_length`` (mm), ``body_width`` (mm), ``body_area``
        (mm2). See the module docstring for the fallbacks.
    """
    # Only OpenCV errors on degenerate shapes (e.g. a body contour on which an ellipse
    # cannot be fitted) give NaN. Anything else is a bug and is raised.
    try:
        return _bodyWingFeatures(
            particleBoxCropped,
            particleBoxMask,
            slope,
            lineCheck,
            bodyOpening,
            wingOpening,
        )
    except cv2.error:
        return _nanFeatures()


def _nanFeatures():
    return {name: np.nan for name in FEATURE_NAMES}


def bodyWingGeometry(
    particleBoxCropped,
    particleBoxMask,
    slope,
    lineCheck=None,
    bodyOpening=None,
    wingOpening=None,
):
    """
    Body/wing split of one detection with the shapes needed to draw it.

    Same computation as `bodyWingFeatures`, used for figures.

    Parameters
    ----------
    particleBoxCropped, particleBoxMask : numpy.ndarray
        See `bodyWingFeatures`.
    slope : float
        Calibration slope in pixel per micrometre.
    lineCheck : dict, optional
        See `checkFWLLine`.
    bodyOpening : float, optional
        See `bodyWingFeatures`.
    wingOpening : dict, optional
        See `bodyWingFeatures`.

    Returns
    -------
    dict or None
        None if no body could be found. Otherwise ``features`` (as
        `bodyWingFeatures`), ``bodyContour``, ``body`` (ellipse: ``center``,
        ``angle``, ``vertices`` = major axis ends, minor axis ends), ``wingMask`` and
        ``fwlLine`` ((tip, vertex) in pixels or None).
    """
    threshold = _bodyThreshold(particleBoxCropped)
    if threshold is None:
        # no histogram peak: no body/wing separation possible (the original reused the
        # thresholded image of the previous particle or crashed with a NameError)
        return None
    # pixels at or below the threshold are the dark body
    _, thresholded = cv2.threshold(
        particleBoxCropped, float(threshold), 255, cv2.THRESH_BINARY_INV
    )
    if bodyOpening:
        thresholded = openBody(thresholded, bodyOpening)
    contours, _ = cv2.findContours(
        thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        # LEGACY: the original appended nothing in this case, which makes the output
        # lists shorter than the number of particles.
        return None
    # the largest contour is assumed to be the body
    bodyContour = max(contours, key=cv2.contourArea)
    if len(bodyContour) < 5:  # fitEllipse needs at least 5 points
        return None
    body = _fitBodyEllipse(bodyContour, slope)
    if body is None:
        return None
    # wings = particle mask minus filled body contour
    bodyMask = np.zeros_like(particleBoxCropped)
    cv2.drawContours(bodyMask, [bodyContour], -1, 255, thickness=cv2.FILLED)
    wingMask = cv2.subtract(particleBoxMask, bodyMask)
    if wingOpening:
        wingMask = openWings(wingMask, **wingOpening)
    wingContours, _ = cv2.findContours(
        wingMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    geometry = _WingGeometry(
        body["center"], body["angleRad"], body["vertices"], wingMask
    )
    accept = None
    if lineCheck is not None:

        def accept(tip, vertex):
            return checkFWLLine(
                tip, vertex, particleBoxMask, bodyMask, wingMask, lineCheck
            )

    fwlLine = None
    if len(wingContours) > 0:
        FWL, FWL_angle, fwlLine = _forewingLine(wingContours, geometry, slope, accept)
    else:
        FWL = FWL_angle = np.nan
    # LEGACY: np.sum(generator) is deprecated; it evaluates to the builtin sum, so 0 for an
    # empty list of wing contours.
    areaWings = (sum(cv2.contourArea(c) for c in wingContours) / slope**2) * 1e-6  # mm2
    features = {
        "angle_body": body["angle"],
        "FWL": FWL,
        "FWL_angle": FWL_angle,
        "area_wings": areaWings,
        "body_length": body["length"],
        "body_width": body["width"],
        "body_area": (cv2.contourArea(bodyContour) / slope**2) * 1e-6,
    }
    return {
        "features": features,
        "bodyContour": bodyContour,
        "body": body,
        "wingMask": wingMask,
        "fwlLine": fwlLine,
    }


def openBody(bodyMask, fraction):
    """
    Opening of the dark mask with an ellipse scaled by the thickness of the mask.

    Parameters
    ----------
    bodyMask : numpy.ndarray
        Dark pixels (uint8, 255 inside).
    fraction : float
        Diameter of the ellipse as fraction of the diameter of the largest circle
        inscribed in the mask.

    Returns
    -------
    numpy.ndarray
        Opened mask; unchanged if the ellipse would be smaller than 2 pixels.
    """
    # background border: outside the crop is background (a mask filling the whole
    # crop has no zero pixel, and the distance transform would be infinite)
    inside = np.pad((bodyMask > 0).astype(np.uint8), 1)
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    size = int(round(fraction * 2 * dist.max()))
    if size < 2:
        return bodyMask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(bodyMask, cv2.MORPH_OPEN, kernel)


def _bodyWingFeatures(
    particleBoxCropped,
    particleBoxMask,
    slope,
    lineCheck=None,
    bodyOpening=None,
    wingOpening=None,
):
    geometry = bodyWingGeometry(
        particleBoxCropped,
        particleBoxMask,
        slope,
        lineCheck,
        bodyOpening,
        wingOpening,
    )
    return _nanFeatures() if geometry is None else geometry["features"]


def openWings(wingMask, fraction, minPx=0, regrowPx=0):
    """
    Remove legs, antennae and the rim around the body from the wing mask.

    The wing mask (insect minus body) is opened with an ellipse whose diameter is
    ``fraction`` of its thickness (diameter of its largest inscribed circle), but at
    least ``minPx``: structures thinner than the ellipse disappear, wide wings stay.
    Without ``minPx`` a mask that is only the thin rim around the body would give a
    tiny ellipse and stay unchanged. Opening rounds off the wing tips, to which the
    forewing line is measured; ``regrowPx`` dilates the opened mask by that many
    pixels within the original wing mask to restore them.

    Parameters
    ----------
    wingMask : numpy.ndarray
        Insect mask minus body (uint8, 255 inside).
    fraction : float
        Diameter of the ellipse as fraction of the thickness of the mask.
    minPx : int, optional
        Smallest diameter of the ellipse [px].
    regrowPx : int, optional
        Dilation of the opened mask within ``wingMask`` [px]; 0: none.

    Returns
    -------
    numpy.ndarray
        Opened wing mask; unchanged if the ellipse would be smaller than 2 pixels.
    """
    inside = np.pad((wingMask > 0).astype(np.uint8), 1)
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    size = max(int(round(fraction * 2 * dist.max())), int(minPx))
    if size < 2:
        return wingMask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(wingMask, cv2.MORPH_OPEN, kernel)
    if regrowPx > 0:
        grow = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * int(regrowPx) + 1, 2 * int(regrowPx) + 1)
        )
        opened = cv2.bitwise_and(cv2.dilate(opened, grow), wingMask)
    return opened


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
    (centerX, centerY), (width, height), angle = ellipse
    if np.isnan(width) or np.isnan(height):
        # LEGACY: the original executed ``return`` here, ending the whole detection run.
        return None

    # OpenCV's angle is the direction of the first axis (width); the second axis (height)
    # is perpendicular to it. Either of them can be the longer one.
    if width >= height:
        majorAxis, minorAxis, angleRadMajor = width, height, np.deg2rad(angle)
    else:
        majorAxis, minorAxis = height, width
        angleRadMajor = np.deg2rad(angle) + np.pi / 2
    angleRad = angleRadMajor
    angleRadMinor = angleRadMajor + np.pi / 2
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


def _linePoints(start, end, step=0.5):
    """Points along a line every ``step`` pixels, including both ends."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    n = max(int(np.hypot(*(end - start)) / step), 1) + 1
    t = np.linspace(0, 1, n)
    return start[None] + t[:, None] * (end - start)[None]


def _inMask(points, mask):
    """True for points on a non-zero mask pixel; points outside the image are False."""
    x = np.round(points[:, 0]).astype(int)
    y = np.round(points[:, 1]).astype(int)
    inside = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    out = np.zeros(len(points), dtype=bool)
    out[inside] = mask[y[inside], x[inside]] > 0
    return out


def lineMetrics(tip, vertex, particleMask, bodyMask, wingMask):
    """
    Geometry of an FWL line from an ellipse vertex (base) to a wing tip.

    Returns
    -------
    dict
        ``fractionInInsect`` (share of the whole line, also outside the image, on the
        particle mask), ``baseDistance`` (distance of the base to the body [px], inf
        outside the image), ``tipWidth`` (twice the median distance to the wing mask
        border along the outer half of the line [px]) and ``tipRatio`` (distance of
        the tip to the body divided by the line length).
    """
    points = _linePoints(vertex, tip)
    length = float(np.hypot(tip[0] - vertex[0], tip[1] - vertex[1]))
    notBody = (bodyMask == 0).astype(np.uint8)
    distBody = cv2.distanceTransform(notBody, cv2.DIST_L2, 3)
    distWing = cv2.distanceTransform((wingMask > 0).astype(np.uint8), cv2.DIST_L2, 3)

    def at(dist, point):
        x, y = int(round(point[0])), int(round(point[1]))
        if 0 <= x < dist.shape[1] and 0 <= y < dist.shape[0]:
            return float(dist[y, x])
        return np.inf

    outer = points[len(points) // 2 :]
    widths = [at(distWing, p) for p in outer]
    widths = [w for w in widths if np.isfinite(w)]
    return {
        "fractionInInsect": float(_inMask(points, particleMask).mean()),
        "baseDistance": at(distBody, vertex),
        "tipWidth": 2 * float(np.median(widths)) if widths else 0.0,
        "tipRatio": at(distBody, tip) / length if length > 0 else 0.0,
    }


def checkFWLLine(tip, vertex, particleMask, bodyMask, wingMask, check):
    """
    Geometric plausibility of an FWL line.

    Parameters
    ----------
    tip, vertex : tuple
        Wing tip and ellipse vertex (base of the line) [px].
    particleMask, bodyMask, wingMask : numpy.ndarray
        Masks of the insect, the body and the wings.
    check : dict
        ``minFractionInInsect``, ``maxBaseDistancePx``, ``minTipWidthPx`` and
        ``minTipRatio`` (see `lineMetrics`).

    Returns
    -------
    bool
        True if the line lies inside the insect, starts at the body, is wide at the
        tip (a wing, not a leg or antenna) and ends away from the body (not the blurred
        margin of the body).
    """
    m = lineMetrics(tip, vertex, particleMask, bodyMask, wingMask)
    return (
        m["fractionInInsect"] >= check["minFractionInInsect"]
        and m["baseDistance"] <= check["maxBaseDistancePx"]
        and m["tipWidth"] >= check["minTipWidthPx"]
        and m["tipRatio"] >= check["minTipRatio"]
    )


def _forewingLine(wingContours, geometry, slope, accept=None):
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
    accept : callable, optional
        ``accept(tip, vertex)``; lines for which it is False are dropped (geometric
        check, see `checkFWLLine`).

    Returns
    -------
    tuple
        FWL in mm, FWL_angle in degrees and the line (tip, vertex) in pixels; NaN, NaN,
        None if no line lies in the wing mask.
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
        # the tip with the larger summed distance to the four vertices (the one farther
        # from the body) is evaluated
        if sum(distsA) > sum(distsB):
            lines.extend(_linesForTip(geometry, tip1, distsA))
        else:
            lines.extend(_linesForTip(geometry, tip2, distsB))

    # keep only lines that are (again) mostly inside the wing mask
    validLines = [
        (length, tipVertex)
        for length, tipVertex in lines
        if _isLineInMask(tipVertex[0], tipVertex[1], geometry.wingMask)
    ]
    if accept is not None:
        validLines = [
            (length, tipVertex)
            for length, tipVertex in validLines
            if accept(tipVertex[0], tipVertex[1])
        ]
    if not validLines:
        return np.nan, np.nan, None
    length, (tip, vertex) = max(validLines, key=lambda x: x[0])
    FWL = (length / slope) * 0.001  # mm
    FWL_angle = np.rad2deg(np.arctan2(tip[1] - vertex[1], tip[0] - vertex[0]))
    return FWL, FWL_angle, (tip, vertex)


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


# for each sector the two vertices (indices into the vertex list) that are candidates
_SECTOR_CANDIDATES = ((0, 2), (2, 1), (1, 3), (3, 0))


def _linesForTip(geo, tip, dists):
    """
    Candidate wing lines (length, (tip, vertex)) for the wing tip that is evaluated.

    The four vertices are indexed 0 to 3 (major axis end 1, 2, minor axis end 1, 2).
    If the two closest vertices lie on the same axis, the closest vertex whose line runs
    through the wing is taken. Otherwise the sector of the tip around the body selects
    two candidate vertices (the ends of the axes the tip points to). Of these, the one
    whose line is closer to perpendicular or parallel to its axis wins if its line runs
    through the wing mask. If it does not, the closest vertex with a line through the
    wing mask is taken, as for the same-axis case (a line outside of the wing would be
    dropped later anyway).
    """
    order = np.argsort(dists)
    if list(order[:2]) not in _SAME_AXIS_PAIRS:
        first, second = _SECTOR_CANDIDATES[
            _sector(_tipAngle(tip, geo.center), geo.angleRad)
        ]
        a = _rightAngleDiff(_axisAngle(tip, geo.vertices, first))
        b = _rightAngleDiff(_axisAngle(tip, geo.vertices, second))
        for better, idx in ((a < b, first), (a > b, second)):
            if better and _isLineInMask(tip, geo.vertices[idx], geo.wingMask):
                return [(dists[idx], (tip, geo.vertices[idx]))]
    for idx in order:
        if _isLineInMask(tip, geo.vertices[idx], geo.wingMask):
            return [(dists[idx], (tip, geo.vertices[idx]))]
    return []


def _axisAngle(tip, vertices, idx):
    """Angle between the line tip-vertex and the ellipse axis the vertex belongs to."""
    other = {0: 1, 1: 0, 2: 3, 3: 2}[idx]
    return _angleBetweenLines(tip, vertices[idx], vertices[idx], vertices[other])


def _distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _tipAngle(point, center):
    """Angle (rad, -pi to pi) of a point as seen from the ellipse center."""
    return math.atan2(point[1] - center[1], point[0] - center[0])


def _sector(tipAngle, axisAngle):
    """
    Sector (0 to 3) of a tip around the body.

    The sectors are the four quarters centred on the directions axisAngle + k 90 deg
    (k = 0 to 3), i.e. around the end points of the two ellipse axes. The angle
    difference is wrapped to +-pi, so every tip falls into exactly one sector.
    """
    delta = (tipAngle - axisAngle + math.pi) % (2 * math.pi) - math.pi
    if -math.pi / 4 <= delta <= math.pi / 4:
        return 0
    if math.pi / 4 < delta <= 3 * math.pi / 4:
        return 1
    if -3 * math.pi / 4 <= delta < -math.pi / 4:
        return 3
    return 2


def _angleBetweenLines(p1, p2, p3, p4):
    """Angle (rad) between line p1-p2 and line p3-p4, pi/2 if one has zero length."""
    vector1 = np.array(p2) - np.array(p1)
    vector2 = np.array(p4) - np.array(p3)
    normProduct = np.linalg.norm(vector1) * np.linalg.norm(vector2)
    if normProduct == 0:
        return np.pi / 2
    # rounding can give values slightly outside of [-1, 1], arccos would be NaN
    cosine = np.clip(np.dot(vector1, vector2) / normProduct, -1.0, 1.0)
    return np.arccos(cosine)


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
    if linePixels == 0:  # line completely outside of the image
        return False
    return (lineInMask / linePixels) >= threshold


def feretLine(mask, largestOnly=True):
    """
    End points and length of the longest extent (maximum Feret diameter) of a mask.

    Parameters
    ----------
    mask : numpy.ndarray
        Mask, non-zero inside.
    largestOnly : bool, optional
        Only the largest component (default); otherwise all components.

    Returns
    -------
    tuple or None
        ``(p1, p2, length)``: end points (x, y) [px] and the largest distance between
        two pixels (of the largest component) plus one pixel [px]; None for an empty
        mask.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    if n < 2:
        return None
    if largestOnly:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        points = np.argwhere(labels == largest)[:, ::-1].astype(np.float32)
    else:
        points = np.argwhere(labels > 0)[:, ::-1].astype(np.float32)
    hull = cv2.convexHull(points).reshape(-1, 2)
    if len(hull) < 2:
        return hull[0], hull[0], 1.0
    dist = np.sqrt(((hull[:, None] - hull[None]) ** 2).sum(-1))
    i, j = np.unravel_index(int(dist.argmax()), dist.shape)
    return hull[i], hull[j], float(dist[i, j] + 1)


def feretLength(mask, largestOnly=True):
    """
    Longest extent (maximum Feret diameter) of a mask.

    Parameters
    ----------
    mask : numpy.ndarray
        Mask, non-zero inside.
    largestOnly : bool, optional
        Only the largest component (default); otherwise all components.

    Returns
    -------
    float
        Largest distance between two pixels (of the largest component) plus one pixel
        [px]; NaN for an empty mask. See `feretLine`.
    """
    line = feretLine(mask, largestOnly)
    return np.nan if line is None else line[2]


def legFreeMask(particleBoxMask, openingPx):
    """
    Mask without legs and antennae: opened with an ellipse of ``openingPx`` diameter.

    Parameters
    ----------
    particleBoxMask : numpy.ndarray
        Particle mask (non-zero inside).
    openingPx : int
        Diameter of the opening ellipse [px]; None or <= 1: no opening.

    Returns
    -------
    numpy.ndarray
        Opened mask (uint8, 0/1).
    """
    mask = (particleBoxMask > 0).astype(np.uint8)
    if openingPx and openingPx > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(openingPx), int(openingPx))
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def legFreeLength(particleBoxMask, openingPx, slope, allPieces=False):
    """
    Longest extent of an insect without legs and antennae.

    The mask is opened with an ellipse of ``openingPx`` diameter, which removes legs and
    antennae (2-3 px wide) but keeps body and wings, and the maximum Feret diameter of the
    largest remaining component (``allPieces``: of all remaining pieces) is measured
    (`feretLength`). Over the frames of a track
    the wings are seen spread and folded; the median of this length is a measure of the
    size of the insect that does not depend on the body/wing split (see
    ``config.insects.level3.legFree.toFWL``).

    Parameters
    ----------
    particleBoxMask : numpy.ndarray
        Particle mask (non-zero inside).
    openingPx : int
        Diameter of the opening ellipse [px].
    slope : float
        Calibration slope in pixel per micrometre.
    allPieces : bool, optional
        Measure over all pieces left after the opening, e.g. for an insect detected as
        a group of pieces (``insects.detection.contourJoin: group``), whose wings may
        be a separate piece.

    Returns
    -------
    float
        Length [mm]; NaN if nothing is left after the opening.
    """
    mask = legFreeMask(particleBoxMask, openingPx)
    return feretLength(mask, largestOnly=not allPieces) / slope * 1e-3
