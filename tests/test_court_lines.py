"""Snapping court keypoints to the painted lines, on synthetic broadcast frames."""

import cv2
import numpy as np

from tennisvision.court import KEYPOINTS_M, LINES
from tennisvision.court_lines import drop_off_plane, snap_to_lines
from tennisvision.detection import snapped

W, H = 1920, 1080
# A broadcast view: the court's doubles corners where our 1080p clips have them.
CAMERA, _ = cv2.findHomography(
    KEYPOINTS_M[:4], np.array([[600.5, 277.7], [1311, 278.6], [317, 786], [1605, 788]])
)
TRUE_PX = cv2.perspectiveTransform(KEYPOINTS_M[None], CAMERA)[0]
MODEL_BIAS = np.array([-4.0, -7.0])  # how far up and left the 2024 model sits


def court_frame() -> np.ndarray:
    frame = np.full((H, W, 3), (170, 110, 60), np.uint8)  # blue hard court, BGR
    for a, b in LINES:
        # Sub-pixel endpoints (shift=4: coordinates in 1/16 px), anti-aliased like video.
        p, q = (tuple(int(v) for v in np.round(TRUE_PX[i] * 16)) for i in (a, b))
        cv2.line(frame, p, q, (245, 245, 245), 5, cv2.LINE_AA, shift=4)
    return frame


def test_biased_keypoints_move_onto_the_line_crossings():
    snapped_px = snap_to_lines(court_frame(), TRUE_PX + MODEL_BIAS)

    np.testing.assert_allclose(snapped_px, TRUE_PX, atol=0.5)


def test_a_frame_without_lines_keeps_the_model_guess():
    guess = TRUE_PX + MODEL_BIAS
    no_lines = np.full((H, W, 3), (170, 110, 60), np.uint8)

    assert np.isnan(snap_to_lines(no_lines, guess)).all()
    np.testing.assert_array_equal(snapped(lambda frame: guess)(no_lines), guess)


def test_a_keypoint_off_the_flat_court_is_dropped():
    keypoints = TRUE_PX.copy()
    keypoints[7] += [15.0, 0.0]  # snapped to a player's leg, not to the paint

    kept = drop_off_plane(keypoints)

    assert np.isnan(kept[7]).all()
    np.testing.assert_array_equal(
        np.delete(kept, 7, axis=0), np.delete(TRUE_PX, 7, axis=0)
    )
