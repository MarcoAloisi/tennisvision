"""Fit the image-to-court homography from the court keypoints the model predicts."""

from __future__ import annotations

import math

import cv2
import numpy as np

from tennisvision.court import KEYPOINTS_M
from tennisvision.domain import CourtCalibration, FloatArray

# RANSAC inlier distance in image pixels. The keypoint model regresses at 224x224 and
# is scaled up to the frame, so honest keypoints still miss by a few pixels, while a
# badly predicted one is off by tens. Tune against real frames.
RANSAC_THRESHOLD_PX = 5.0

MIN_POINTS = 4  # a homography has 8 degrees of freedom, each point gives 2
# Four inliers always fit exactly, so on its own that proves nothing: noise (or a blurred
# frame) can leave a consensus of four coincidental points. Demand that at least this
# share of the keypoints that were found agree on one court view.
MIN_INLIER_FRACTION = 0.5

# A broadcast view has a condition number around 1e4. Past this the matrix is numerically singular.
_MAX_CONDITION = 1e9

# Doubles corners in KEYPOINTS_M order: far left, far right, near right, near left.
# Seen from behind the near baseline that is clockwise on screen.
_CORNERS = [0, 1, 3, 2]
_FAR_CORNERS = [0, 1]
_NEAR_CORNERS = [2, 3]


class CalibrationError(ValueError):
    """The keypoints do not give a usable view of the court."""


def fit_calibration(keypoints_px: FloatArray) -> CourtCalibration:
    """Fit the image-to-court homography from (14, 2) pixel keypoints.

    Keypoints are in `court.KEYPOINTS_M` order. NaN rows (not found, off screen) are
    skipped, and RANSAC discards the few that were predicted far from where they are.
    Raises CalibrationError when no trustworthy view of the court comes out.
    """
    keypoints = np.asarray(keypoints_px, dtype=np.float64)
    if keypoints.shape != KEYPOINTS_M.shape:
        raise ValueError(
            f"expected keypoints of shape {KEYPOINTS_M.shape}, got {keypoints.shape}"
        )

    found = np.isfinite(keypoints).all(axis=1)
    n_found = int(found.sum())
    if n_found < MIN_POINTS:
        raise CalibrationError(
            f"only {n_found} court keypoints found, need at least {MIN_POINTS}"
        )

    # Fit court -> image and invert afterwards: RANSAC measures its threshold in the
    # destination space, so this way it is in pixels and not in meters.
    court_to_image, mask = cv2.findHomography(
        KEYPOINTS_M[found], keypoints[found], cv2.RANSAC, RANSAC_THRESHOLD_PX
    )
    if court_to_image is None:
        raise CalibrationError(
            "no homography fits the keypoints (found points collinear or inconsistent)"
        )

    inliers = mask.ravel().astype(bool)
    n_inliers = int(inliers.sum())
    required = max(MIN_POINTS, math.ceil(MIN_INLIER_FRACTION * n_found))
    if n_inliers < required:
        raise CalibrationError(
            f"only {n_inliers} of {n_found} keypoints agree on one court view, need {required}"
        )

    projected = _project(KEYPOINTS_M, court_to_image)
    _require_plausible_view(court_to_image, projected)

    residuals = projected[found][inliers] - keypoints[found][inliers]
    rms = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))

    return CourtCalibration(
        image_to_court=np.linalg.inv(court_to_image),
        keypoints_px=projected,
        reprojection_error_px=rms,
    )


def _project(points: FloatArray, homography: FloatArray) -> FloatArray:
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), homography).reshape(-1, 2)


def _require_plausible_view(court_to_image: FloatArray, projected: FloatArray) -> None:
    """Reject fits that are valid homographies but cannot be a camera looking at the court."""
    if (
        not np.isfinite(court_to_image).all()
        or not np.isfinite(projected).all()
        or np.linalg.cond(court_to_image) > _MAX_CONDITION
    ):
        raise CalibrationError("the fitted homography is singular")

    far_y = projected[_FAR_CORNERS, 1].mean()
    near_y = projected[_NEAR_CORNERS, 1].mean()
    if far_y >= near_y:
        raise CalibrationError(
            "the far baseline is not above the near baseline: the court is upside down"
        )

    # Every turn of the corner quadrilateral must go the same way. A mirrored court
    # turns the other way, and a court that crosses the horizon line (points behind the
    # camera) twists into a bow tie.
    corners = projected[_CORNERS]
    edges = np.roll(corners, -1, axis=0) - corners
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not (turns > 0).all():
        raise CalibrationError("the court is mirrored or twisted in the image")
