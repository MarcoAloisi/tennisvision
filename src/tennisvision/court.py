"""Tennis court reference geometry in meters (ITF dimensions).

Origin at the centre of the net, x to the right as seen from the camera, y towards
the far baseline. The 14 keypoints follow the order the court keypoint model was
trained on (the TennisCourtDetector dataset): the model predicts them in this order,
and the calibration matches them to these coordinates by index.
"""

import numpy as np

LENGTH = 23.77
DOUBLES_WIDTH = 10.97
SINGLES_WIDTH = 8.23
SERVICE_LINE_FROM_NET = 6.40

_B = LENGTH / 2  # baseline
_D = DOUBLES_WIDTH / 2  # doubles sideline
_S = SINGLES_WIDTH / 2  # singles sideline
_SL = SERVICE_LINE_FROM_NET

KEYPOINTS_M = np.array(
    [
        [-_D, _B],  # 0 far baseline, left doubles corner
        [_D, _B],  # 1 far baseline, right doubles corner
        [-_D, -_B],  # 2 near baseline, left doubles corner
        [_D, -_B],  # 3 near baseline, right doubles corner
        [-_S, _B],  # 4 far baseline, left singles
        [-_S, -_B],  # 5 near baseline, left singles
        [_S, _B],  # 6 far baseline, right singles
        [_S, -_B],  # 7 near baseline, right singles
        [-_S, _SL],  # 8 far service line, left
        [_S, _SL],  # 9 far service line, right
        [-_S, -_SL],  # 10 near service line, left
        [_S, -_SL],  # 11 near service line, right
        [0.0, _SL],  # 12 far service T
        [0.0, -_SL],  # 13 near service T
    ],
    dtype=np.float64,
)

# Painted lines as pairs of keypoint indices, for drawing the court.
LINES = (
    (0, 1),  # far baseline
    (2, 3),  # near baseline
    (0, 2),  # left doubles sideline
    (1, 3),  # right doubles sideline
    (4, 5),  # left singles sideline
    (6, 7),  # right singles sideline
    (8, 9),  # far service line
    (10, 11),  # near service line
    (12, 13),  # centre service line
)

# The net is not a keypoint: it runs along y = 0 between the doubles sidelines.
NET_M = np.array([[-_D, 0.0], [_D, 0.0]])
