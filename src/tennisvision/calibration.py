"""Fit the image-to-court homography from the court keypoints the model predicts."""

from __future__ import annotations

import math

import cv2
import numpy as np

from tennisvision.court import KEYPOINTS_M
from tennisvision.domain import CourtCalibration, FloatArray

# The keypoint model regresses on a 224x224 grid and its output is scaled up to the
# frame, so its error grows with the resolution: one grid pixel is 5.7 px of a 1280-wide
# frame and 17 px of a 3840-wide one. The RANSAC inlier distance is therefore set in
# grid pixels and scaled to the frame. A fixed pixel threshold rejected most 1080p fits.
MODEL_GRID_SIZE = 224
# Measured on a synthetic broadcast court with Gaussian keypoint noise (200 trials per
# width): at 2.0 a court with sigma = 1 grid px is fitted 200/200 times at 1280, 1920 and
# 3840 wide, where a fixed 5 px accepted 171, 66 and 12. 1.5 already drops the 3840 case
# to 199 and sigma 2 to ~65%. Random keypoints were never accepted (0/300) at any of them.
RANSAC_THRESHOLD_GRID_PX = 2.0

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


def ransac_threshold_px(image_size: tuple[int, int]) -> float:
    """The RANSAC inlier distance in pixels of a (width, height) frame."""
    return RANSAC_THRESHOLD_GRID_PX * max(image_size) / MODEL_GRID_SIZE


def fit_calibration(
    keypoints_px: FloatArray, image_size: tuple[int, int]
) -> CourtCalibration:
    """Fit the image-to-court homography from (14, 2) pixel keypoints.

    `image_size` is the (width, height) of the frame the keypoints are in; the inlier
    distance scales with it. Keypoints are in `court.KEYPOINTS_M` order. NaN rows (not found, off screen) are
    skipped, and RANSAC discards the few that were predicted far from where they are.
    Raises CalibrationError when no trustworthy view of the court comes out.
    """
    keypoints = np.asarray(keypoints_px, dtype=np.float64)
    if keypoints.shape != KEYPOINTS_M.shape:
        raise ValueError(
            f"expected keypoints of shape {KEYPOINTS_M.shape}, got {keypoints.shape}"
        )

    if min(image_size) <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")

    found = np.isfinite(keypoints).all(axis=1)
    n_found = int(found.sum())
    if n_found < MIN_POINTS:
        raise CalibrationError(
            f"only {n_found} court keypoints found, need at least {MIN_POINTS}"
        )

    # Fit court -> image and invert afterwards: RANSAC measures its threshold in the
    # destination space, so this way it is in pixels and not in meters.
    found_homography, mask = cv2.findHomography(
        KEYPOINTS_M[found],
        keypoints[found],
        cv2.RANSAC,
        ransac_threshold_px(image_size),
    )
    if found_homography is None:
        raise CalibrationError(
            "no homography fits the keypoints (found points collinear or inconsistent)"
        )
    court_to_image = np.asarray(found_homography, dtype=np.float64)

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
    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2), homography)
    return np.asarray(projected, dtype=np.float64).reshape(-1, 2)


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
