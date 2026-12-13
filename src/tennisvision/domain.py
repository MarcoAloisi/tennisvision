"""Core data types shared by every stage of the pipeline.

Time series are stored as columns: one numpy row per video frame, with NaN where
a value is unknown (player not seen, ball not found). Every analysis step works on
whole trajectories, so columns keep it vectorized and keep frames aligned by index.

Coordinates:
- Image: pixels, origin top-left, x right, y down.
- Court: meters, origin at the centre of the net, x to the right as seen from the
  camera, y towards the far baseline. The near baseline is y = -11.885.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class Side(StrEnum):
    """Which half of the court a player is on, seen from the camera."""

    NEAR = "near"
    FAR = "far"


@dataclass(frozen=True, slots=True)
class VideoMeta:
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps


@dataclass(frozen=True, slots=True, eq=False)
class PersonDetection:
    """One person found by the player detector in one frame."""

    box_px: FloatArray  # (4,) x1, y1, x2, y2
    confidence: float
    track_id: int | None

    @property
    def foot_px(self) -> FloatArray:
        """Bottom-centre of the box: the point that touches the ground."""
        x1, _, x2, y2 = self.box_px
        return np.array([(x1 + x2) / 2, y2])


@dataclass(frozen=True, slots=True, eq=False)
class BallDetection:
    """The ball as seen by the ball detector in one frame."""

    center_px: FloatArray  # (2,)
    confidence: float


@dataclass(frozen=True, slots=True, eq=False)
class CourtCalibration:
    """Plane-to-plane mapping between the image and the court ground plane.

    Valid only for points on the ground: player feet, ball bounces. A ball in the
    air projects to where its camera ray meets the ground, not to where it is.
    """

    image_to_court: FloatArray  # (3, 3) homography, pixels -> meters
    keypoints_px: FloatArray  # (14, 2) court keypoints in the image after fitting
    reprojection_error_px: float

    def to_court(self, points_px: FloatArray) -> FloatArray:
        """Map (N, 2) image points to court meters. NaN rows stay NaN."""
        return _transform(points_px, self.image_to_court)

    def to_image(self, points_m: FloatArray) -> FloatArray:
        """Map (N, 2) court points in meters to image pixels. NaN rows stay NaN."""
        return _transform(points_m, np.linalg.inv(self.image_to_court))

    def side_of(self, point_px: FloatArray) -> Side:
        """Court half of a ground point given in image pixels."""
        y_m = self.to_court(np.asarray(point_px, dtype=float).reshape(1, 2))[0, 1]
        return Side.FAR if y_m > 0 else Side.NEAR


def _transform(points: FloatArray, homography: FloatArray) -> FloatArray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.full_like(points, np.nan)
    known = ~np.isnan(points).any(axis=1)
    if known.any():
        mapped = cv2.perspectiveTransform(points[known].reshape(-1, 1, 2), homography)
        out[known] = mapped.reshape(-1, 2)
    return out


@dataclass(frozen=True, eq=False)
class Detections:
    """Raw output of the detection pass: one entry per frame, nothing interpreted yet."""

    meta: VideoMeta
    calibration: CourtCalibration
    people: list[list[PersonDetection]]
    ball: list[BallDetection | None]


@dataclass(frozen=True, eq=False)
class PlayerTrack:
    side: Side
    boxes_px: FloatArray  # (N, 4), NaN where the player was not seen
    feet_m: FloatArray  # (N, 2) court meters, smoothed; short gaps filled, NaN over long ones


@dataclass(frozen=True, eq=False)
class BallTrack:
    centers_px: FloatArray  # (N, 2) after cleaning and gap filling, NaN where unknown
    detected: BoolArray  # (N,) True where the detector saw the ball, False if filled in


@dataclass(frozen=True, slots=True)
class Hit:
    frame: int
    hitter: Side


@dataclass(frozen=True, slots=True)
class Shot:
    """The ball travelling from one hit to the next.

    Distance is measured between the two players' feet, which are on the ground and
    therefore exact under the homography. Speed is the average over the whole flight.
    """

    hitter: Side
    start_frame: int
    end_frame: int
    distance_m: float
    speed_kmh: float


@dataclass(frozen=True, slots=True)
class PlayerStats:
    side: Side
    distance_m: float
    max_speed_kmh: float
    avg_speed_kmh: float
    shots: int
    avg_shot_speed_kmh: float | None


@dataclass(frozen=True, eq=False)
class Analysis:
    """Everything the pipeline knows about one point, ready to render or serialize."""

    meta: VideoMeta
    calibration: CourtCalibration
    players: dict[Side, PlayerTrack]
    ball: BallTrack
    hits: list[Hit]
    shots: list[Shot]
    stats: dict[Side, PlayerStats]
