"""Draw an Analysis onto the video frames it was computed from.

The overlay has court lines projected into the image, a box per player labelled by
side (the analysis cannot know who the players are), the ball with a short trail, a
top-down mini-court in the top-right corner and running stats in the top-left.

Geometry (court lines, boxes, ball) is in the pixel space of `analysis.meta`, so the
frames must match it. The panels scale with the frame size.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

from tennisvision.court import DOUBLES_WIDTH, KEYPOINTS_M, LENGTH, LINES, NET_M
from tennisvision.domain import Analysis, BoolArray, FloatArray, Side

IntArray = NDArray[np.int_]
Point = tuple[int, int]

_SIDES = (Side.NEAR, Side.FAR)
_LABEL = {Side.NEAR: "Near player", Side.FAR: "Far player"}
_COLOR = {Side.NEAR: (0, 140, 255), Side.FAR: (220, 70, 200)}  # BGR
_COURT_LINE = (255, 255, 0)
_BALL = (0, 255, 255)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_FONT = cv2.FONT_HERSHEY_SIMPLEX

_TRAIL_S = 0.4  # how much ball history to draw
_HIT_MARK_S = 0.8  # how long a hit stays marked on the mini-court
_RUNOFF_M = 1.5  # space around the doubles court in the mini-court
_MINI_COURT_FRACTION = 0.38  # mini-court height relative to the frame height
_MAX_PX = 100_000  # cv2 drawing needs int32; a near-singular homography can exceed it


class _HitSpot(NamedTuple):
    """Where on the ground the ball was when a player hit it."""

    frame: int
    hitter: Side
    court_m: FloatArray


@dataclass(frozen=True, eq=False)
class _Scene:
    """Everything the overlay reads, derived once so each frame is a lookup."""

    n: int
    trail_frames: int
    hit_frames: int
    court_segments: list[tuple[Point, Point]]
    boxes_px: dict[Side, FloatArray]
    feet_m: dict[Side, FloatArray]
    ball_px: FloatArray
    ball_detected: BoolArray
    distance_m: dict[Side, FloatArray]  # walked up to and including each frame
    shots: dict[Side, IntArray]  # played up to and including each frame
    last_speed_kmh: dict[Side, FloatArray]  # NaN before the first shot
    hit_spots: list[_HitSpot]


@dataclass(frozen=True, eq=False)
class _MiniCourt:
    x0: int
    y0: int
    base: NDArray[np.uint8]  # the static court drawing
    px_per_m: float

    def at(self, court_m: FloatArray) -> Point:
        """Frame pixel for a court point, kept inside the panel."""
        h, w = self.base.shape[:2]
        x, y = _panel_px(court_m, self.px_per_m)
        return self.x0 + min(max(x, 0), w - 1), self.y0 + min(max(y, 0), h - 1)


@dataclass(frozen=True, eq=False)
class _Layout:
    """Sizes and positions that depend only on the frame size."""

    size: tuple[int, int]  # (height, width)
    line_w: int
    ball_r: int
    font: float
    font_w: int
    court: _MiniCourt
    stats_box: tuple[int, int, int, int]
    stats_x: dict[str, int]  # left edge of the label column and of each side's column
    stats_rows: list[int]  # text baselines: header, distance, shots, last shot


def render(frames: Iterable[np.ndarray], analysis: Analysis) -> Iterator[np.ndarray]:
    """Yield each input frame with the analysis drawn on a copy of it.

    Frames are matched to the analysis by index. A frame past the end of the analysis
    gets the court and panels with the final totals but no per-frame detections.
    """
    scene = _build_scene(analysis)
    layout: _Layout | None = None
    for i, frame in enumerate(frames):
        if layout is None or layout.size != frame.shape[:2]:
            layout = _build_layout(*frame.shape[:2])
        out = frame.copy()
        _draw_court_lines(out, scene, layout)
        if i < scene.n:
            _draw_players(out, scene, layout, i)
            _draw_ball(out, scene, layout, i)
        t = min(i, scene.n - 1)
        _draw_mini_court(out, scene, layout, i, t)
        _draw_stats(out, scene, layout, t)
        yield out


def _build_scene(analysis: Analysis) -> _Scene:
    n = len(analysis.ball.centers_px)
    fps = analysis.meta.fps
    cal = analysis.calibration

    corners = cal.to_image(KEYPOINTS_M)
    net = cal.to_image(NET_M)
    pairs = [(corners[a], corners[b]) for a, b in LINES] + [(net[0], net[1])]
    segments = [
        (p, q)
        for p, q in ((_pt(a), _pt(b)) for a, b in pairs)
        if p is not None and q is not None
    ]

    hits = [h for h in analysis.hits if 0 <= h.frame < n]
    ground = cal.to_court(analysis.ball.centers_px[[h.frame for h in hits]])
    spots = [
        _HitSpot(h.frame, h.hitter, g)
        for h, g in zip(hits, ground, strict=True)
        if not np.isnan(g).any()
    ]

    counts, speeds = {}, {}
    for side in _SIDES:
        counts[side], speeds[side] = _running_shots(analysis, side, n)

    return _Scene(
        n=n,
        trail_frames=max(2, round(_TRAIL_S * fps)),
        hit_frames=max(2, round(_HIT_MARK_S * fps)),
        court_segments=segments,
        boxes_px={s: t.boxes_px for s, t in analysis.players.items()},
        feet_m={s: t.feet_m for s, t in analysis.players.items()},
        ball_px=analysis.ball.centers_px,
        ball_detected=analysis.ball.detected,
        distance_m={
            s: _running_distance(t.feet_m) for s, t in analysis.players.items()
        },
        shots=counts,
        last_speed_kmh=speeds,
        hit_spots=spots,
    )


def _running_distance(feet_m: FloatArray) -> FloatArray:
    """Meters walked up to each frame, bridging frames where the player was unseen."""
    n = len(feet_m)
    seen = np.flatnonzero(~np.isnan(feet_m).any(axis=1))
    if len(seen) == 0:
        return np.zeros(n)
    steps = np.linalg.norm(np.diff(feet_m[seen], axis=0), axis=1)
    walked_at_seen = np.concatenate([[0.0], np.cumsum(steps)])
    latest_seen = np.searchsorted(seen, np.arange(n), side="right") - 1
    return np.where(latest_seen >= 0, walked_at_seen[np.maximum(latest_seen, 0)], 0.0)


def _running_shots(
    analysis: Analysis, side: Side, n: int
) -> tuple[IntArray, FloatArray]:
    """Shots played by `side` and the speed of the latest one, per frame.

    A shot counts from the frame the ball was hit, which is when a viewer wants its speed.
    """
    count = np.zeros(n, dtype=int)
    speed = np.full(n, np.nan)
    played = sorted(
        (s for s in analysis.shots if s.hitter == side), key=lambda s: s.start_frame
    )
    for shot in played:
        start = min(max(shot.start_frame, 0), n)
        count[start:] += 1
        speed[start:] = shot.speed_kmh
    return count, speed


def _build_layout(h: int, w: int) -> _Layout:
    s = h / 720
    font = max(0.6 * s, 0.3)
    font_w = 1 if s < 1.4 else 2
    pad = max(4, round(0.012 * h))

    court = _build_mini_court(h, w, pad)

    (_, text_h), _ = cv2.getTextSize("Ag", _FONT, font, font_w)
    label_w = cv2.getTextSize("Last shot", _FONT, font, font_w)[0][0]
    value_w = cv2.getTextSize("8888.8 m", _FONT, font, font_w)[0][0]
    gap = text_h
    row_h = round(text_h * 1.9)
    label_x = pad + gap
    near_x = label_x + label_w + gap
    far_x = near_x + value_w + gap
    rows = [pad + gap + text_h + k * row_h for k in range(4)]
    box = (pad, pad, far_x + value_w + gap, rows[-1] + gap)

    return _Layout(
        size=(h, w),
        line_w=max(1, round(2 * s)),
        ball_r=max(3, round(0.008 * h)),
        font=font,
        font_w=font_w,
        court=court,
        stats_box=box,
        stats_x={"label": label_x, Side.NEAR: near_x, Side.FAR: far_x},
        stats_rows=rows,
    )


def _build_mini_court(h: int, w: int, pad: int) -> _MiniCourt:
    span_x = DOUBLES_WIDTH + 2 * _RUNOFF_M
    span_y = LENGTH + 2 * _RUNOFF_M
    panel_h = min(_MINI_COURT_FRACTION * h, 0.4 * w * span_y / span_x)
    px_per_m = max(panel_h / span_y, 1.0)
    base = np.full(
        (round(span_y * px_per_m), round(span_x * px_per_m), 3), 35, np.uint8
    )

    def px(court_m: FloatArray) -> Point:
        return _panel_px(court_m, px_per_m)

    width = max(1, round(px_per_m / 8))
    corners = (-DOUBLES_WIDTH / 2, LENGTH / 2), (DOUBLES_WIDTH / 2, -LENGTH / 2)
    cv2.rectangle(base, px(corners[0]), px(corners[1]), (120, 80, 30), -1)
    for a, b in LINES:
        cv2.line(
            base, px(KEYPOINTS_M[a]), px(KEYPOINTS_M[b]), _WHITE, width, cv2.LINE_AA
        )
    cv2.line(base, px(NET_M[0]), px(NET_M[1]), (190, 190, 190), width + 1, cv2.LINE_AA)
    return _MiniCourt(max(w - base.shape[1] - pad, 0), pad, base, px_per_m)


def _panel_px(court_m: FloatArray, px_per_m: float) -> Point:
    """Panel-local pixel of a court point: far baseline at the top, x to the right."""
    x = round((court_m[0] + DOUBLES_WIDTH / 2 + _RUNOFF_M) * px_per_m)
    y = round((LENGTH / 2 + _RUNOFF_M - court_m[1]) * px_per_m)
    return x, y


def _draw_court_lines(img: np.ndarray, scene: _Scene, layout: _Layout) -> None:
    for p, q in scene.court_segments:
        cv2.line(img, p, q, _COURT_LINE, layout.line_w, cv2.LINE_AA)


def _draw_players(img: np.ndarray, scene: _Scene, layout: _Layout, i: int) -> None:
    for side, boxes in scene.boxes_px.items():
        corners = _box(boxes[i])
        if corners is None:
            continue
        x1, y1, x2, y2 = corners
        color = _COLOR[side]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, layout.line_w)
        (tw, th), base = cv2.getTextSize(
            _LABEL[side], _FONT, layout.font, layout.font_w
        )
        top = y1 - th - base - 2
        if top < 0:  # box touches the top edge: put the label inside it
            top = y1 + 1
        cv2.rectangle(img, (x1, top), (x1 + tw + 4, top + th + base + 2), color, -1)
        cv2.putText(
            img,
            _LABEL[side],
            (x1 + 2, top + th + 1),
            _FONT,
            layout.font,
            _BLACK,
            layout.font_w,
            cv2.LINE_AA,
        )


def _draw_ball(img: np.ndarray, scene: _Scene, layout: _Layout, i: int) -> None:
    lo = max(i - scene.trail_frames, 0)
    seen = scene.ball_detected[lo:i] & ~np.isnan(scene.ball_px[lo:i]).any(axis=1)
    path = [_pt(scene.ball_px[lo + k]) for k in np.flatnonzero(seen)]
    head = _pt(scene.ball_px[i])
    if head is not None:
        path.append(head)
    for k in range(1, len(path)):
        _blend_segment(
            img, path[k - 1], path[k], 0.2 + 0.6 * k / len(path), layout.line_w
        )
    if head is None:
        return
    if scene.ball_detected[i]:
        cv2.circle(img, head, layout.ball_r + 1, _BLACK, -1, cv2.LINE_AA)
        cv2.circle(img, head, layout.ball_r, _BALL, -1, cv2.LINE_AA)
    else:  # filled in by interpolation: hollow, so it reads as a guess
        cv2.circle(img, head, layout.ball_r, _BALL, layout.line_w, cv2.LINE_AA)


def _draw_mini_court(
    img: np.ndarray, scene: _Scene, layout: _Layout, i: int, t: int
) -> None:
    court = layout.court
    h, w = court.base.shape[:2]
    _blend_patch(img, court.base, court.x0, court.y0, 0.85)

    r = max(2, round(0.45 * court.px_per_m))
    for spot in scene.hit_spots:
        if 0 <= i - spot.frame < scene.hit_frames:
            p = court.at(spot.court_m)
            cv2.circle(img, p, r + 2, _COLOR[spot.hitter], 1, cv2.LINE_AA)
            cv2.circle(img, p, max(1, r // 2), _BALL, -1, cv2.LINE_AA)
    if i >= scene.n:
        return
    for side, feet in scene.feet_m.items():
        if not np.isnan(feet[t]).any():
            p = court.at(feet[t])
            cv2.circle(img, p, r, _BLACK, -1, cv2.LINE_AA)
            cv2.circle(img, p, max(1, r - 1), _COLOR[side], -1, cv2.LINE_AA)


def _draw_stats(img: np.ndarray, scene: _Scene, layout: _Layout, t: int) -> None:
    x0, y0, x1, y1 = layout.stats_box
    roi = img[y0:y1, x0:x1]
    roi[:] = cv2.convertScaleAbs(roi, alpha=0.3)

    def text(s: str, x: int, y: int, color=_WHITE) -> None:
        cv2.putText(
            img, s, (x, y), _FONT, layout.font, color, layout.font_w, cv2.LINE_AA
        )

    header, distance, shots, last = layout.stats_rows
    label_x = layout.stats_x["label"]
    text("Distance", label_x, distance)
    text("Shots", label_x, shots)
    text("Last shot", label_x, last)
    for side in scene.distance_m:
        x = layout.stats_x[side]
        speed = scene.last_speed_kmh[side][t]
        text(side.value.capitalize(), x, header, _COLOR[side])
        text(f"{scene.distance_m[side][t]:.1f} m", x, distance)
        text(str(scene.shots[side][t]), x, shots)
        text("-" if math.isnan(speed) else f"{speed:.0f} km/h", x, last)


def _blend_segment(
    img: np.ndarray, p: Point, q: Point, alpha: float, thickness: int
) -> None:
    """Draw a ball-coloured segment at partial opacity, touching only its bounding box."""
    pad = thickness + 1
    x0, y0 = max(min(p[0], q[0]) - pad, 0), max(min(p[1], q[1]) - pad, 0)
    x1 = min(max(p[0], q[0]) + pad + 1, img.shape[1])
    y1 = min(max(p[1], q[1]) + pad + 1, img.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    roi = img[y0:y1, x0:x1]
    layer = roi.copy()
    cv2.line(
        layer,
        (p[0] - x0, p[1] - y0),
        (q[0] - x0, q[1] - y0),
        _BALL,
        thickness,
        cv2.LINE_AA,
    )
    roi[:] = cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0)


def _blend_patch(
    img: np.ndarray, patch: np.ndarray, x: int, y: int, alpha: float
) -> None:
    roi = img[y : y + patch.shape[0], x : x + patch.shape[1]]
    rows, cols = roi.shape[:2]
    roi[:] = cv2.addWeighted(patch[:rows, :cols], alpha, roi, 1 - alpha, 0)


def _pt(xy: FloatArray) -> Point | None:
    """Integer pixel for cv2, or None when the point is unknown."""
    if not (math.isfinite(xy[0]) and math.isfinite(xy[1])):
        return None
    x, y = np.clip(xy, -_MAX_PX, _MAX_PX)
    return round(x), round(y)


def _box(box_px: FloatArray) -> tuple[int, int, int, int] | None:
    if np.isnan(box_px).any():
        return None
    x1, y1, x2, y2 = (round(v) for v in np.clip(box_px, -_MAX_PX, _MAX_PX))
    return x1, y1, x2, y2
