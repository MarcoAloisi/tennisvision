"""Snap court keypoints to the painted lines they sit on.

The keypoint model sees the frame at 224x224, so one of its pixels is 8.6 px of a 1080p
frame, and on our broadcast clips its predictions sit a steady 6-7 px above the lines.
The lines themselves are in the image, sharp and white. So the model's keypoints are
used only as a starting point: each one moves to where its two painted lines cross,
both fitted to the white ridge in the image to a fraction of a pixel.
"""

from __future__ import annotations

import cv2
import numpy as np

from tennisvision.court import KEYPOINTS_M, LINES
from tennisvision.domain import FloatArray

# The two painted lines (indices into court.LINES) that cross at each keypoint.
CROSSING = [(0, 2), (0, 3), (1, 2), (1, 3), (0, 4), (1, 4), (0, 5), (1, 5),
            (6, 4), (6, 5), (7, 4), (7, 5), (6, 8), (7, 8)]  # fmt: skip
SEARCH_PX = 15.0  # how far from its start a line is looked for: twice the model's bias
REACH_PX = 120  # length of each line, either side of the crossing, used for its fit
SKIP_PX = 12  # around the crossing itself, where the other line hides the ridge
MIN_SAMPLES = 8  # ridge points a line needs before it is trusted
MIN_CONTRAST = 30  # grey levels a line must stand above the court around it
MAX_WIDTH_PX = 12  # wider bright bands are not a line: the net tape, a player's shirt
# A keypoint that the flat court through the other keypoints misses by more than this
# is not on the paint: a player stands on it. Lens distortion alone misses the near
# corners of our clips by 5-7 px on every frame; occluded points missed by 15 or more.
OFF_PLANE_PX = 10.0


def snap_to_lines(frame: np.ndarray, keypoints_px: FloatArray) -> FloatArray:
    """Move each keypoint to the crossing of its two painted lines.

    Keypoints whose lines are not found near them, or whose crossing does not agree
    with the flat court through the others, are NaN.
    """
    white = _whiteness(frame)
    seeds = np.asarray(keypoints_px, dtype=np.float64)
    out = np.full_like(seeds, np.nan)
    for k, pair in enumerate(CROSSING):
        point = seeds[k]
        # Find both lines, then fit them again around the crossing just found. The
        # window stays wider than the widest line: its median must be the court.
        for half_width in (SEARCH_PX, MAX_WIDTH_PX):
            first, second = (
                _fit_line(white, point, seeds, line, half_width) for line in pair
            )
            if first is None or second is None:
                point = np.full(2, np.nan)
                break
            point = _intersect(*first, *second)
        out[k] = point
    return drop_off_plane(out)


def drop_off_plane(keypoints_px: FloatArray) -> FloatArray:
    """Drop, one at a time, the keypoint that the flat court through all the others
    misses by more than OFF_PLANE_PX."""
    points = np.array(keypoints_px, dtype=np.float64)
    while (found := np.isfinite(points).all(axis=1)).sum() > 5:
        miss = np.zeros(len(points))
        for k in np.flatnonzero(found):
            rest = found.copy()
            rest[k] = False
            homography, _ = cv2.findHomography(KEYPOINTS_M[rest], points[rest], 0)
            seen = cv2.perspectiveTransform(KEYPOINTS_M[k][None, None], homography)
            miss[k] = np.linalg.norm(seen[0, 0] - points[k])
        if miss.max() <= OFF_PLANE_PX:
            break
        points[np.argmax(miss)] = np.nan
    return points


def _whiteness(frame: np.ndarray) -> np.ndarray:
    # Paint is bright in all three channels; the court, its logos and shadows are not.
    return cv2.GaussianBlur(frame.min(axis=2).astype(np.float32), (3, 3), 0)


def _fit_line(
    white: np.ndarray,
    origin: FloatArray,
    seeds: FloatArray,
    line: int,
    half_width: float,
) -> tuple[FloatArray, FloatArray] | None:
    """A point and a direction of the painted line near `origin`, or None if too
    little of it is visible there."""
    a, b = seeds[LINES[line][0]], seeds[LINES[line][1]]
    direction = (b - a) / np.linalg.norm(b - a)
    ridge = _ridge_points(white, origin, direction, (a, b), half_width)
    if len(ridge) < MIN_SAMPLES:
        return None
    vx, vy, x0, y0 = cv2.fitLine(
        ridge.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
    ).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def _ridge_points(
    white: np.ndarray,
    origin: FloatArray,
    direction: FloatArray,
    ends: tuple[FloatArray, FloatArray],
    half_width: float,
) -> FloatArray:
    """Sub-pixel centres of the bright line, sampled across it every 2 px along it,
    only on the painted segment between `ends`."""
    normal = np.array([-direction[1], direction[0]])
    span = np.arange(-half_width, half_width + 0.5, 0.5)
    lo, hi = sorted(float((end - origin) @ direction) for end in ends)
    points = []
    for s in np.arange(-REACH_PX, REACH_PX + 1, 2.0):
        if abs(s) < SKIP_PX or not lo <= s <= hi:
            continue
        across = origin + s * direction + span[:, None] * normal
        profile = cv2.remap(
            white,
            across[:, 0].astype(np.float32)[None],
            across[:, 1].astype(np.float32)[None],
            cv2.INTER_LINEAR,
        )[0]
        peak = int(np.argmax(profile))
        floor = float(np.median(profile))
        # The line is the run of samples above half its height around the peak.
        above = profile > (profile[peak] + floor) / 2
        first, last = peak, peak
        while first > 0 and above[first - 1]:
            first -= 1
        while last < len(span) - 1 and above[last + 1]:
            last += 1
        if (
            profile[peak] - floor < MIN_CONTRAST
            or 0.5 * (last - first + 1) > MAX_WIDTH_PX
            or first == 0
            or last == len(span) - 1
        ):
            continue  # no line here, or not all of it inside the window
        # Its centre is the brightness-weighted centroid of that run: symmetric, so a
        # wide flat-topped line is not pulled to the side argmax happens to land on.
        weight = profile[first : last + 1] - floor
        centre = float(weight @ span[first : last + 1] / weight.sum())
        points.append(origin + s * direction + centre * normal)
    return np.array(points)


def _intersect(
    p: FloatArray, d: FloatArray, q: FloatArray, e: FloatArray
) -> FloatArray:
    t = np.linalg.solve(np.column_stack([d, -e]), q - p)[0]
    return p + t * d
