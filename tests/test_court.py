"""The court reference geometry, pinned to hard-coded meters.

The calibration matches predicted keypoints to these coordinates by index, and the
model was trained on one fixed order. Other tests project KEYPOINTS_M and recover it,
which a swapped pair of rows would survive, so the expected values are written out here.
"""

import numpy as np

from tennisvision.court import KEYPOINTS_M, LINES

# y is positive towards the far baseline, x to the right of the camera.
EXPECTED_KEYPOINTS_M = {
    # doubles corners: far left, far right, near left, near right
    0: (-5.485, 11.885),
    1: (5.485, 11.885),
    2: (-5.485, -11.885),
    3: (5.485, -11.885),
    # singles sideline ends: far left, near left, far right, near right
    4: (-4.115, 11.885),
    5: (-4.115, -11.885),
    6: (4.115, 11.885),
    7: (4.115, -11.885),
    # service line corners: far left, far right, near left, near right
    8: (-4.115, 6.40),
    9: (4.115, 6.40),
    10: (-4.115, -6.40),
    11: (4.115, -6.40),
    # service line T: far, near
    12: (0.0, 6.40),
    13: (0.0, -6.40),
}

# Painted lines by the two keypoints they join.
EXPECTED_LINES = {
    "far baseline": {0, 1},
    "near baseline": {2, 3},
    "left doubles sideline": {0, 2},
    "right doubles sideline": {1, 3},
    "left singles sideline": {4, 5},
    "right singles sideline": {6, 7},
    "far service line": {8, 9},
    "near service line": {10, 11},
    "centre service line": {12, 13},
}


def test_every_keypoint_is_where_the_model_was_trained_to_put_it():
    expected = np.array([EXPECTED_KEYPOINTS_M[index] for index in range(14)])

    np.testing.assert_allclose(KEYPOINTS_M, expected, atol=1e-9)


def test_lines_join_the_keypoints_that_lie_on_them():
    assert len(LINES) == len(EXPECTED_LINES)
    assert {frozenset(line) for line in LINES} == {
        frozenset(line) for line in EXPECTED_LINES.values()
    }
