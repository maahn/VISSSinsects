"""
Insect detection (level 1) on top of ``VISSSlib.detection``.

The original insect processing (``legacy/code/detectionNewBodyPart.py``) was a modified
copy of an old ``VISSSlib.detection``. Here the standard VISSSlib detection is used with
three small extensions through the hooks of ``VISSSlib.detection``:

* `InsectParticles.findContours` follows the contour step of the original (morphology,
  merging of nearby contours to join wings and body, erosion),
* `InsectParticle` computes body and wing features
  (`visssinsects.bodywing.bodyWingFeatures`) for every accepted particle,
* `InsectParticles.collectResults` adds these features to the level1detect dataset.

The detection thresholds are not set here but in ``config/auwald_insects.yaml``
(``override.level1detect``). To reproduce the original, that file must set
``minContrast: 50``, ``maxMovingObjects: 5`` and ``applyCanny2Particle: false``
(the original skipped the Canny filter of the particle box in practice).

Deliberate deviations from the original

* The original paired a list of "raw" contours (used for the border test with a 1 pixel
  margin) with the list of processed contours via ``zip``. The two lists can differ in
  length and order, so contours could be paired with the wrong border test and
  particles were dropped. Here the processed contour is used for the border test
  (exact touch, as in VISSSlib, controlled by ``level1detect.rejectBorderParticles``)
  and the number of objects per frame is counted on the processed contours.
* The body/wing features are computed when the images are dropped (``dropImages``, which
  VISSSlib calls only for accepted particles) instead of in the constructor, so that
  candidates that are rejected later (size, contrast, blur) do not cost computing time.
  Results are identical.
* Results are a single level1detect file with the insect variables as float32 (the
  original wrote a separate level2detect file with float64 and misaligned lists on
  failures).
* Everything that depends on the VISSSlib version (background subtraction, Canny
  defaults, filters in ``add``) is now the current VISSSlib behaviour.
"""

import cv2
import numpy as np
import VISSSlib.detection
from scipy.spatial.distance import cdist
from VISSSlib.detection import detectedParticles, singleParticle

from .bodywing import FEATURE_NAMES, bodyWingFeatures, legFreeLength

# features of every detection: body/wing split and leg-free length
DETECTION_FEATURES = FEATURE_NAMES + ("length_legfree",)

# structuring elements of the contour step
_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
_KERNEL_ERODE_DEFAULT = (8, 12)
_FINAL_OPERATIONS = {"erode": cv2.MORPH_ERODE, "open": cv2.MORPH_OPEN}


def _finalMorphology(config):
    """
    Final morphological step of the contour step.

    ``insects.detection.erodeKernel`` [width, height] (None: no final step) and
    ``insects.detection.finalOperation``: ``erode`` (the original, which shrinks every
    particle by the kernel radius, so that the crop ends inside the insect) or ``open``
    (erosion followed by dilation: thin structures such as legs are removed in the same
    way, but the remaining parts keep their full extent).

    Returns
    -------
    tuple or None
        (OpenCV operation, kernel), None without final step.
    """
    settings = config.get("insects", {}).get("detection", {})
    size = settings.get("erodeKernel", _KERNEL_ERODE_DEFAULT)
    if size is None or min(size) <= 1:
        return None
    operation = _FINAL_OPERATIONS[settings.get("finalOperation", "erode")]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(int(v) for v in size))
    return operation, kernel


def _contourJoin(config):
    """
    How close contours become one insect (``insects.detection.contourJoin``).

    ``polygon`` (the original): the points of the contours are concatenated and filled
    as one polygon, so straight edges from the end of one piece to the start of the
    next enclose background. ``group``: the pieces stay separate and are passed to
    VISSSlib as one particle (a group of contours, see
    ``VISSSlib.detection.contourPieces``).
    """
    join = config.get("insects", {}).get("detection", {}).get("contourJoin", "polygon")
    if join not in ("polygon", "group"):
        raise ValueError(f"insects.detection.contourJoin: unknown value {join!r}")
    return join


def legOpeningPx(config):
    """Opening for the leg-free length (``insects.detection.legOpeningPx``, None: off)."""
    return config.get("insects", {}).get("detection", {}).get("legOpeningPx") or None


# contours closer than this (pixel) are joined (wings and body)
_MERGE_DISTANCE = 10

_ATTRS = {
    "angle_body": {"long_name": "angle of the fitted body ellipse", "units": "degree"},
    "FWL": {"long_name": "forewing length", "units": "mm"},
    "FWL_angle": {"long_name": "angle of the forewing line", "units": "degree"},
    "area_wings": {"long_name": "area of the wings", "units": "mm2"},
    "body_length": {"long_name": "body length (major axis of ellipse)", "units": "mm"},
    "body_width": {"long_name": "body width (minor axis of ellipse)", "units": "mm"},
    "body_area": {"long_name": "area of the body", "units": "mm2"},
    "length_legfree": {
        "long_name": "longest extent without legs and antennae (mask opened with "
        "insects.detection.legOpeningPx)",
        "units": "mm",
    },
}


def bodyOpening(config):
    """Opening of the body mask (``insects.detection.bodyOpening``, None: off)."""
    return config.get("insects", {}).get("detection", {}).get("bodyOpening") or None


class InsectParticle(singleParticle):
    """
    Particle with body and wing features.

    Attributes ``angle_body``, ``FWL``, ``FWL_angle``, ``area_wings``, ``body_length``,
    ``body_width``, ``body_area`` and ``length_legfree`` (`bodywing.legFreeLength`) are
    NaN until `dropImages` is called, which VISSSlib does for every accepted particle.
    """

    def __init__(self, parent, config, *args, **kwargs):
        for name in DETECTION_FEATURES:
            setattr(self, name, np.nan)
        self._slope = config.calibration.slope
        check = config.get("insects", {}).get("detection", {}).get("fwlLineCheck")
        if check and check.get("enabled", True):
            self._lineCheck = {k: v for k, v in dict(check).items() if k != "enabled"}
        else:
            self._lineCheck = None
        self._bodyOpening = bodyOpening(config)
        self._legOpeningPx = legOpeningPx(config)
        self._allPieces = _contourJoin(config) == "group"
        self._featuresDone = False
        super().__init__(parent, config, *args, **kwargs)

    def computeBodyWing(self):
        """Compute the body and wing features from the particle images."""
        if self._featuresDone or not getattr(self, "success", False):
            return
        features = bodyWingFeatures(
            self.particleBoxCropped,
            self.particleBoxMask,
            self.cnt,
            self._slope,
            self._lineCheck,
            self._bodyOpening,
        )
        for name, value in features.items():
            setattr(self, name, value)
        if self._legOpeningPx:
            self.length_legfree = legFreeLength(
                self.particleBoxMask,
                self._legOpeningPx,
                self._slope,
                allPieces=self._allPieces,
            )
        self._featuresDone = True

    def dropImages(self):
        """Compute the body/wing features while the images are still there."""
        self.computeBodyWing()
        super().dropImages()


class InsectParticles(detectedParticles):
    """Particle detection with the contour step and the output variables for insects."""

    singleParticleClass = InsectParticle

    def findContours(self, fgMask):
        """
        Find contours of insects, joining wings and body.

        Steps (as in the original, whose first two morphology calls were dead code
        because each of them started again from the foreground mask; only the effective
        steps are reproduced)

        1. morphological opening of the foreground mask with a 2x2 ellipse,
        2. contours (``CHAIN_APPROX_SIMPLE``),
        3. with ``contourJoin: polygon`` (the original): merging of contours that have
           points closer than 10 pixels into one point list and filling of it (the
           original had an optional Canny filter of the whole frame here, which was
           never switched on and is not ported); with ``group``: filling of each
           contour,
        4. erosion (the original, with an 8x12 ellipse) or opening with the ellipse of
           ``insects.detection.erodeKernel`` (see `_finalMorphology`) and contours of
           the result,
        5. with ``group``: contours closer than 10 pixels form one insect (a list of
           contours; VISSSlib fills the pieces separately and sums area and
           perimeter, see `_contourJoin`).

        Parameters
        ----------
        fgMask : numpy.ndarray
            Foreground mask from background subtraction.

        Returns
        -------
        list
            Contours with at least 3 points (``polygon``) or, for ``group``, contours
            and lists of contours (one insect each).
        """
        join = _contourJoin(self.config)
        threshed = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, _KERNEL_OPEN)
        cnts, _ = cv2.findContours(threshed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if join == "polygon":
            cnts = _mergeCloseContours(list(cnts), _MERGE_DISTANCE)

        result = np.zeros_like(threshed)
        cv2.drawContours(result, cnts, -1, 255, thickness=cv2.FILLED)
        final = _finalMorphology(self.config)
        if final is not None:
            result = cv2.morphologyEx(result, *final)
        threshed = result
        cnts, _ = cv2.findContours(threshed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [cnt for cnt in cnts if cnt.shape[0] > 2]
        if join == "polygon":
            return cnts
        return [
            group[0] if len(group) == 1 else group
            for group in _groupCloseContours(cnts, _MERGE_DISTANCE)
        ]

    def collectResults(self, includeCnts=False):
        """
        Standard level1detect variables plus the body/wing features.

        Parameters
        ----------
        includeCnts : bool, optional
            Passed to the VISSSlib method.

        Returns
        -------
        xarray.Dataset
            Particle properties with the additional float32 variables ``angle_body``,
            ``FWL``, ``FWL_angle``, ``area_wings``, ``body_length``, ``body_width`` and
            ``body_area`` (dimension ``pid``).
        """
        particleProps = super().collectResults(includeCnts=includeCnts)
        for name in DETECTION_FEATURES:
            values = [getattr(part, name) for part in self.all.values()]
            particleProps[name] = (("pid",), np.array(values, dtype=np.float32))
            particleProps[name].attrs.update(_ATTRS[name])
        return particleProps


def _mergeCloseContours(cnts, minDistance):
    """
    Join contours that have points closer than ``minDistance`` pixels into one.

    The points of the members of a group (`_groupCloseContours`) are concatenated in
    the order of the input list; the joined contour takes the position of its first
    member. Filled as a polygon, the concatenated points give straight edges from the
    end of one member to the start of the next (``contourJoin: polygon``).

    Parameters
    ----------
    cnts : list of numpy.ndarray
        OpenCV contours.
    minDistance : float
        Contours with a point distance below this value (pixel) are joined.

    Returns
    -------
    list of numpy.ndarray
        Joined contours.
    """
    return [
        group[0] if len(group) == 1 else np.vstack(group)
        for group in _groupCloseContours(cnts, minDistance)
    ]


def _groupCloseContours(cnts, minDistance):
    """
    Groups of contours that have points closer than ``minDistance`` pixels.

    Contours are grouped transitively: if A is close to B and B is close to C, all three
    form one group, whatever the order (union-find on the "closer than" relation).
    Groups are ordered by their first member, members by the input order.

    Parameters
    ----------
    cnts : list of numpy.ndarray
        OpenCV contours.
    minDistance : float
        Contours with a point distance below this value (pixel) are grouped.

    Returns
    -------
    list of list of numpy.ndarray
        Groups of contours (a single contour is a group of one).
    """
    n = len(cnts)
    # Bounding boxes (xmin, ymin, xmax, ymax) allow skipping the point distances of
    # contours that are far apart.
    boxes = np.array([_box(cnt) for cnt in cnts]).reshape(n, 4)
    parent = list(range(n))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i in range(n - 1):
        if len(cnts[i]) == 0:
            continue
        rest = boxes[i + 1 :]
        dx = np.maximum(
            np.maximum(boxes[i, 0] - rest[:, 2], rest[:, 0] - boxes[i, 2]), 0
        )
        dy = np.maximum(
            np.maximum(boxes[i, 1] - rest[:, 3], rest[:, 1] - boxes[i, 3]), 0
        )
        for j in i + 1 + np.flatnonzero(np.hypot(dx, dy) < minDistance):
            if len(cnts[j]) == 0 or find(i) == find(j):
                continue
            distance = cdist(cnts[i].reshape(-1, 2), cnts[j].reshape(-1, 2)).min()
            if distance < minDistance:
                parent[find(j)] = find(i)

    groups = {}
    for k in range(n):
        if len(cnts[k]) > 0:
            groups.setdefault(find(k), []).append(k)
    return [
        [cnts[k] for k in members]
        for members in sorted(groups.values(), key=lambda m: m[0])
    ]


def _box(cnt):
    """Bounding box (xmin, ymin, xmax, ymax) of a contour, infinitely far for empty ones."""
    if len(cnt) == 0:
        return (np.inf, np.inf, -np.inf, -np.inf)
    xy = cnt.reshape(-1, 2)
    return (*xy.min(axis=0), *xy.max(axis=0))


def detectInsects(
    fname,
    config,
    writeNc=True,
    skipExisting=True,
    stopAfter=None,
    verbosity=0,
    testing=[],
):
    """
    Detect insects in a level 0 video file and estimate body and wing properties.

    Wrapper around ``VISSSlib.detection.detectParticles`` with `InsectParticles`.
    The result is the level1detect file of VISSSlib (in ``config.pathOut``) with the
    additional insect variables.

    Parameters
    ----------
    fname : str
        Level 0 video file name.
    config : addict.Dict
        Settings, see `visssinsects.config.readSettings`.
    writeNc : bool, optional
        Write the netCDF files, default True.
    skipExisting : bool, optional
        Skip if the level1detect file exists, default True.
    stopAfter : int or tuple, optional
        Stop after this frame (testing).
    verbosity : int, optional
        Verbosity, default 0.
    testing : list, optional
        VISSSlib testing flags.

    Returns
    -------
    xarray.Dataset or None
        Particle properties, None if there is no data (or the file is skipped).

    Notes
    -----
    The KNN background subtraction of OpenCV samples randomly, so repeated runs give
    slightly different particles. The OpenCV random generator is therefore seeded with
    ``config.insects.randomSeed`` (default 0) for every file, which makes the result
    reproducible.
    """
    cv2.setRNGSeed(int(config.get("insects", {}).get("randomSeed", 0)))
    return VISSSlib.detection.detectParticles(
        fname,
        config,
        testing=testing,
        writeNc=writeNc,
        stopAfter=stopAfter,
        skipExisting=skipExisting,
        verbosity=verbosity,
        particlesClass=InsectParticles,
    )


def recomputeBodyWing(fname, config, skipExisting=True):
    """
    Recompute the body/wing features of a level1detect file from its stored crops.

    The crops and masks of all accepted detections are in the imagesL1detect archive
    of the video (``level1detect.minBlur4picturewrite`` and ``minSize4picturewrite``
    are 0), so that a change of the body/wing split (`bodywing`) does not require a
    new detection. The file is rewritten with the new features (``length_legfree`` is
    added if missing) and the attribute ``bodyOpening``, which records the settings.

    Parameters
    ----------
    fname : str
        level1detect file.
    config : addict.Dict
        Settings (``insects.detection.bodyOpening``, ``fwlLineCheck``,
        ``legOpeningPx``).
    skipExisting : bool, optional
        Do nothing if the file was already computed with the current settings.

    Returns
    -------
    int or None
        Number of detections without stored crop (features NaN), None if skipped.
    """
    import os

    import xarray as xr
    from VISSSlib import tools

    from .quicklooks import _imageArchive

    opening = bodyOpening(config)
    legPx = legOpeningPx(config)
    # the stamp records the settings of the recomputed features
    allPieces = _contourJoin(config) == "group"
    stamp = f"{opening}; legOpeningPx {legPx}" + ("; all pieces" if allPieces else "")
    with xr.open_dataset(fname) as ds:
        if skipExisting and ds.attrs.get("bodyOpening") == stamp:
            return None
        dat = ds.load()
    nPid = dat.sizes.get("pid", 0)
    check = config.get("insects", {}).get("detection", {}).get("fwlLineCheck")
    lineCheck = (
        {k: v for k, v in dict(check).items() if k != "enabled"}
        if check and check.get("enabled", True)
        else None
    )
    values = {
        name: np.full(nPid, np.nan, dtype=np.float32) for name in DETECTION_FEATURES
    }
    missing = 0
    archive = _imageArchive(fname, config) if nPid else None
    if nPid and archive is None:
        missing = nPid
    elif nPid:
        images = tools.imageZipFile(archive, mode="r")
        for i, pid in enumerate(dat["pid"].values):
            try:
                im = images.extractnpy("%07i" % pid)
            except KeyError:
                missing += 1
                continue
            img, mask = im[..., 0], im[..., 1]
            crop = img.copy()
            crop[mask == 0] = 255
            features = bodyWingFeatures(
                crop, mask, None, config.calibration.slope, lineCheck, opening
            )
            for name in FEATURE_NAMES:
                values[name][i] = features[name]
            if legPx:
                values["length_legfree"][i] = legFreeLength(
                    mask, legPx, config.calibration.slope, allPieces=allPieces
                )
    for name in DETECTION_FEATURES:
        if name in dat:
            dat[name].values[:] = values[name]
        elif nPid or "pid" in dat.dims:
            dat[name] = (("pid",), values[name])
            dat[name].attrs.update(_ATTRS[name])
    dat.attrs["bodyOpening"] = stamp
    dat.to_netcdf(fname + ".tmp")
    os.replace(fname + ".tmp", fname)
    return missing
