"""From raw detections to hits, shots and player statistics.

Every function here is pure: arrays in, arrays out, nothing read from disk and no
exception swallowed. Every duration is expressed in seconds and converted with the
video's own fps, so a clip at 25, 30 or 60 fps gives the same answer.

Image or court coordinates are chosen by what is on the ground:
- Feet touch the ground, so distances and speeds are measured in court meters.
- The ball is mostly in the air, where the homography does not apply: a ball above
  the ground maps to the point where its camera ray meets the ground, several meters
  from where it is. The ball is therefore reasoned about in image space, relative to
  the players' boxes, and only the players' feet are taken to court meters.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d, label, median_filter
from scipy.signal import find_peaks

from tennisvision.court import DOUBLES_WIDTH, LENGTH
from tennisvision.domain import (
    Analysis,
    BallTrack,
    BoolArray,
    Detections,
    FloatArray,
    Hit,
    PlayerStats,
    PlayerTrack,
    Shot,
    Side,
    VideoMeta,
)

IntArray = NDArray[np.intp]

# Players. The play area is the half court plus a margin: players return serves well
# behind the baseline and run wide of the doubles alley. Past the sidelines is where
# line judges, ball kids and the umpire stand, so time spent there counts for less.
PLAYER_SIDE_MARGIN_M = 3.0
PLAYER_BASELINE_MARGIN_M = 4.0
PLAYER_CORE_SIDE_M = 1.0  # beyond the doubles sideline, still part of rallying
WIDE_ZONE_WEIGHT = 0.25
MIN_PLAYER_PRESENCE_S = 0.5  # a track seen for less than this is not a player
# A line judge or umpire is as present as a player but never moves; a track whose
# feet cover less than this is scored down in proportion. Detector jitter alone
# spreads a static far-court person over about a meter, hence the generous figure.
FULL_MOBILITY_M = 3.0
MOBILITY_FLOOR = 0.1  # a motionless player is still better than nobody

# Feet. Detector boxes jitter by a few pixels around the true position.
FEET_MAX_GAP_S = 0.3  # longer gaps are left as gaps, not interpolated
FEET_MEDIAN_S = 0.2  # removes single-frame spikes before smoothing
FEET_SIGMA_S = 0.15
# Below this speed, over STANDING_CHORD_S, the player is standing and what the feet
# trace is detector jitter that smoothing could not remove (far court: 1 px = 10 cm).
STANDING_SPEED_MS = 0.5
STANDING_CHORD_S = 0.4
MAX_HUMAN_SPEED_MS = 12.0  # faster than any sprinter on a court: a glitch, not a step

# Id switches. When the tracker loses a person (at the net, crossing, behind someone)
# it gives them a new id on finding them again, so one player becomes several tracks.
# A track continues the player's if the two are never seen in the same frame and the
# player could have walked from where one ends to where the other begins.
STITCH_MAX_GAP_S = 1.0  # unseen for longer than this, whoever shows up is a stranger
STITCH_SLACK_M = 1.0  # detector jitter on the raw feet at either end of the gap

# Ball.
BALL_MAX_SPEED_WIDTHS_PER_S = 3.0  # ~2.5x the fastest serve seen from a broadcast view
BALL_JITTER_SLACK_WIDTHS = 0.01
# A cluster of detections shorter than this between two jumps is a false positive.
BALL_MIN_RUN_S = 0.12
BALL_MAX_GAP_S = 0.2  # the detector loses the ball at hits and in the blur of a serve

# Hits. Lengths of image motion are fractions of the hitter's box height, which makes
# them independent of resolution and of how far the player is from the camera.
HIT_WINDOW_S = (
    0.5  # the new direction must hold this long: longer than a bounce rebound
)
HIT_SMOOTH_S = 0.05  # ball detector jitter
HIT_KINK_S = 0.15  # lag over which a change of velocity is measured
HIT_LAG_S = 0.3  # the reversal confirms the hit up to this long after the contact
HIT_MIN_GAP_S = 0.4  # the quickest exchange at the net
HIT_NEAR_BOX_HEIGHTS = 0.75  # racket and raised arm, above or beside the box
HIT_MIN_TURN_BOX_HEIGHTS = 0.15  # displacement either side of a hit
HIT_MIN_KINK = 0.05  # a change of velocity that is a racket and not detector noise
HIT_JITTER_WIDTHS = 0.0025  # ball and box jitter, in image widths (3 px at 1280)
HIT_MIN_APPROACH = 0.3  # box heights a ball that came to the hitter closes in by


def analyze(detections: Detections) -> Analysis:
    """Turn raw detections into the full analysis of one point.

    Raises ValueError if the video's fps is not a positive number: without it no
    speed can be computed, and guessing one is what the first version got wrong.
    """
    meta = detections.meta
    if not (math.isfinite(meta.fps) and meta.fps > 0):
        raise ValueError(f"fps must be positive, got {meta.fps}")

    chosen = choose_players(detections)
    players = {
        side: PlayerTrack(side, track.boxes_px, smooth_path(track.feet_m, meta.fps))
        for side, track in chosen.items()
    }
    ball = clean_ball(detections)
    hits = detect_hits(ball, players, meta)
    shots = build_shots(hits, players, meta.fps)
    stats = {
        side: player_stats(side, players[side], hits, shots, meta.fps) for side in Side
    }
    return Analysis(meta, detections.calibration, players, ball, hits, shots, stats)


# --- Players ---------------------------------------------------------------------


def choose_players(detections: Detections) -> dict[Side, PlayerTrack]:
    """Pick the one person per half court who is the player, from everyone detected.

    Identity comes from the tracker's ids, and the choice from where each track
    stands: the track with the most frames inside a half's play area wins that half.
    Frames out wide, past the sidelines, count for less, and a track whose feet hardly
    move is scored down in proportion: that is what line judges, the umpire and ball
    kids at the edge look like. Detections without a track id cannot be followed from
    frame to frame, so they are never chosen. A player the tracker split into several
    ids is joined back (see _stitch); a person on screen in the same frames as the
    player, as a line judge always is, is never joined. Feet are returned as detected
    (court meters), not yet smoothed.
    """
    n = _frame_count(detections)
    fps = detections.meta.fps
    frames, tracks, conf, boxes, feet_m = _flatten_people(detections)

    scores: dict[tuple[Side, int], float] = {}
    min_frames = _frames(MIN_PLAYER_PRESENCE_S, fps)
    core_width = DOUBLES_WIDTH / 2 + PLAYER_CORE_SIDE_M
    for side in Side:
        inside = _in_half(feet_m, side)
        in_core = np.abs(feet_m[:, 0]) <= core_width
        for track in np.unique(tracks[inside]):
            mine = inside & (tracks == track)
            present = int(mine.sum())
            if present < min_frames:
                continue
            core = int((mine & in_core).sum())
            low, high = np.percentile(feet_m[mine], [5, 95], axis=0)
            mobility = min(1.0, float(np.hypot(*(high - low))) / FULL_MOBILITY_M)
            scores[(side, int(track))] = (
                core + WIDE_ZONE_WEIGHT * (present - core)
            ) * (MOBILITY_FLOOR + (1 - MOBILITY_FLOOR) * mobility)

    ranked = sorted(scores, key=lambda key: -scores[key])
    best: dict[Side, int] = {}
    for side, track in ranked:
        if side not in best and track not in best.values():
            best[side] = track
    chosen = _stitch(best, ranked, frames, tracks, feet_m, fps)

    result = {}
    for side in Side:
        boxes_px = np.full((n, 4), np.nan)
        feet = np.full((n, 2), np.nan)
        if side in chosen:
            mine = np.flatnonzero(np.isin(tracks, chosen[side]))
            # Sorted by confidence so that, if the tracker doubled a track in one
            # frame, the most confident box is the one written last and kept.
            mine = mine[np.argsort(conf[mine], kind="stable")]
            boxes_px[frames[mine]] = boxes[mine]
            feet[frames[mine]] = feet_m[mine]
        result[side] = PlayerTrack(side, boxes_px, feet)
    return result


def smooth_path(xy: FloatArray, fps: float) -> FloatArray:
    """Smooth a (N, 2) trajectory with NaN gaps, without bridging long gaps.

    Gaps up to FEET_MAX_GAP_S are interpolated; longer ones stay NaN and split the
    path into segments that are smoothed independently, so no position is ever
    invented across a stretch where the player was out of sight.
    """
    filled = _fill_short_gaps(xy, _frames(FEET_MAX_GAP_S, fps))
    out = np.full_like(filled, np.nan)
    kernel = _frames(FEET_MEDIAN_S, fps) | 1  # median needs an odd window
    for start, stop in _runs(~np.isnan(filled).any(axis=1)):
        segment = median_filter(filled[start:stop], size=(kernel, 1), mode="nearest")
        out[start:stop] = gaussian_filter1d(
            segment, FEET_SIGMA_S * fps, axis=0, mode="nearest"
        )
    return out


# --- Ball ------------------------------------------------------------------------


def clean_ball(detections: Detections) -> BallTrack:
    """Drop false positives and bridge short detector misses.

    A false positive is a short cluster of detections that the ball could not have
    reached from, or gone on to, its neighbours: it sits between two jumps faster
    than any real ball. Gaps are filled only when short; a long gap stays unknown
    because a ball can change direction (hit, bounce) unseen inside it.
    `detected` is True only where a detection survived, never where it was filled.
    """
    meta = detections.meta
    n = _frame_count(detections)
    centers = np.full((n, 2), np.nan)
    for i, detection in enumerate(detections.ball):
        if detection is not None:
            centers[i] = detection.center_px
    centers[~np.isfinite(centers).all(axis=1)] = np.nan

    kept = _drop_false_positives(centers, meta)
    filled = _fill_short_gaps(kept, _frames(BALL_MAX_GAP_S, meta.fps))
    return BallTrack(filled, ~np.isnan(kept).any(axis=1))


def _drop_false_positives(centers: FloatArray, meta: VideoMeta) -> FloatArray:
    seen = np.flatnonzero(~np.isnan(centers).any(axis=1))
    if seen.size < 2:
        return centers
    step = np.linalg.norm(np.diff(centers[seen], axis=0), axis=1)
    reach = (
        BALL_MAX_SPEED_WIDTHS_PER_S * (np.diff(seen) / meta.fps)
        + BALL_JITTER_SLACK_WIDTHS
    ) * meta.width
    run = np.concatenate([[0], np.cumsum(step > reach)])
    if run[-1] == 0:
        return centers  # no jump at all: nothing to compare the track against
    first = np.full(run[-1] + 1, centers.shape[0])
    last = np.zeros(run[-1] + 1, dtype=int)
    np.minimum.at(first, run, seen)
    np.maximum.at(last, run, seen)
    too_short = (last - first + 1) < _frames(BALL_MIN_RUN_S, meta.fps)
    out = centers.copy()
    out[seen[too_short[run]]] = np.nan
    return out


# --- Hits and shots --------------------------------------------------------------


def detect_hits(
    ball: BallTrack, players: dict[Side, PlayerTrack], meta: VideoMeta
) -> list[Hit]:
    """Find the frames where a player sends the ball back the way it came.

    The camera is behind the near baseline, so a ball travelling towards the far
    player climbs the image (y decreases) and one coming back descends. Whether and
    by whom a hit happened is read from the ball's vertical motion in the image, and
    needs two things.

    1. A confirmed reversal: the ball approached the player in one direction and
       leaves in the other for HIT_WINDOW_S on each side of the frame, while within
       reach of that player's box. A bounce bends the trajectory too, but its
       rebound is shorter than the window and happens away from the player.
    2. A sharp kink pushing the ball away from the player, within HIT_LAG_S of that
       stretch: gravity bends the image trajectory smoothly, only a racket or the
       ground makes a sharp change of velocity.

    Neither says when. The reversal and the kink come after the contact for a far
    player: the court is compressed there, so a ball hit towards the camera keeps
    climbing the image for a moment, and a kink is smeared where the ball went unseen.
    The contact is where the ball meets the hitter, the first frame at which it is as
    close as it gets to the centre of his box; a serve, which starts in his hand, is
    struck where the toss ends (see _contact).

    There is one hit per confirmed stretch, and hits closer than HIT_MIN_GAP_S are
    collapsed to the strongest. The ball is never taken through the homography.
    """
    centers = ball.centers_px
    n = len(centers)
    fps = meta.fps
    known = ~np.isnan(centers).any(axis=1)
    if n < 3 or known.sum() < 2:
        return []

    frame = np.arange(n)
    # Straight lines across unknown stretches, only to read the motion before and
    # after a frame and the ball's distance to a player. A hit still needs the ball
    # itself to be known where it is confirmed.
    path = np.stack(
        [np.interp(frame, frame[known], centers[known, c]) for c in (0, 1)], axis=1
    )
    y = gaussian_filter1d(path[:, 1], HIT_SMOOTH_S * fps, mode="nearest")
    lag = _frames(HIT_WINDOW_S, fps)
    before = y - y[np.maximum(frame - lag, 0)]
    after = y[np.minimum(frame + lag, n - 1)] - y
    short = _frames(HIT_KINK_S, fps)
    kink = y[np.minimum(frame + short, n - 1)] - 2 * y + y[np.maximum(frame - short, 0)]
    confirm_lag = _frames(HIT_LAG_S, fps)

    strength = np.zeros(n)
    hitter = np.zeros(n, dtype=int)
    # Image y grows downwards: the near player hits the ball up the image. The kink
    # must push the ball the same way: a bounce in front of the far player kinks the
    # ball upwards (towards him), a hit kinks it away from him.
    for index, (side, away) in enumerate(((Side.NEAR, -1.0), (Side.FAR, 1.0))):
        boxes = _fill_short_gaps(players[side].boxes_px, _frames(FEET_MAX_GAP_S, fps))
        height = boxes[:, 3] - boxes[:, 1]
        in_reach = known & (
            _box_distance(centers, boxes) <= HIT_NEAR_BOX_HEIGHTS * height
        )
        swing = np.minimum(np.abs(before), np.abs(after))
        confirmed = (
            in_reach
            & (before * away < 0)
            & (after * away > 0)
            & (swing >= HIT_MIN_TURN_BOX_HEIGHTS * height)
        )
        score = np.where(in_reach & (kink * away > 0), kink * away / height, 0.0)
        # Prominence, not height: see 2. above.
        stretches, count = label(_extend_back(confirmed, confirm_lag))
        kinks, found = find_peaks(score, prominence=HIT_MIN_KINK)
        sharp = found["prominences"]
        # In box heights again: how far the ball is from the hitter and how high above
        # his feet, and how far ball and box wander from frame to frame.
        distance = _centre_distance(path, boxes) / height
        raised = (boxes[:, 3] - path[:, 1]) / height
        jitter = HIT_JITTER_WIDTHS * meta.width / height
        for stretch in range(1, count + 1):
            inside = np.flatnonzero(stretches == stretch)
            # The kink trails the stretch where the ball went unseen at the contact.
            mine = (kinks >= inside[0]) & (kinks <= inside[-1] + confirm_lag)
            if mine.any():
                contact = _contact(distance, raised, jitter, inside, confirm_lag)
                strength[contact], hitter[contact] = sharp[mine].max(), index

    peaks, _ = find_peaks(strength, distance=_frames(HIT_MIN_GAP_S, fps))
    sides = (Side.NEAR, Side.FAR)
    return [Hit(int(p), sides[hitter[p]]) for p in peaks]


def build_shots(
    hits: list[Hit], players: dict[Side, PlayerTrack], fps: float
) -> list[Shot]:
    """One shot per pair of consecutive hits by different sides.

    The ball's own path is unknown (it is in the air), but both ends of the shot are
    players' feet on the ground, so the straight distance between them is exact in
    court meters. Pairs from the same side (a hit the ball tracker missed) and pairs
    where either player's feet are unknown are skipped.
    """
    shots = []
    for start, end in itertools.pairwise(hits):
        seconds = (end.frame - start.frame) / fps
        if start.hitter == end.hitter or seconds <= 0:
            continue
        origin = players[start.hitter].feet_m[start.frame]
        target = players[end.hitter].feet_m[end.frame]
        if np.isnan(origin).any() or np.isnan(target).any():
            continue
        distance = float(np.linalg.norm(target - origin))
        shots.append(
            Shot(
                start.hitter, start.frame, end.frame, distance, distance / seconds * 3.6
            )
        )
    return shots


def cumulative_distance(feet_m: FloatArray, fps: float) -> FloatArray:
    """Meters walked up to and including each frame: (N,), never decreasing.

    Smoothing leaves a little jitter, and summing steps turns every bit of it into
    distance: a player standing still would "run" metres. So a step only counts while
    the player is moving over a longer baseline (see STANDING_SPEED_MS), and never if
    it is faster than a person can run (a glitch). A step into or out of an unseen
    frame is unknown and counts for nothing, so a gap adds no distance.
    """
    walked, _ = _walked_steps(feet_m, fps)
    return np.concatenate([[0.0], np.cumsum(walked)])[: len(feet_m)]


def player_stats(
    side: Side, track: PlayerTrack, hits: list[Hit], shots: list[Shot], fps: float
) -> PlayerStats:
    """Distance and speed from the smoothed feet; shot counts from hits and shots.

    Distance is cumulative_distance's, the number the overlay shows frame by frame.
    """
    walked, seen = _walked_steps(track.feet_m, fps)
    cumulative = cumulative_distance(track.feet_m, fps)
    distance = float(cumulative[-1]) if cumulative.size else 0.0

    speeds = [s.speed_kmh for s in shots if s.hitter == side]
    return PlayerStats(
        side=side,
        distance_m=distance,
        max_speed_kmh=float(walked.max() * fps * 3.6) if walked.size else 0.0,
        avg_speed_kmh=distance / (seen.sum() / fps) * 3.6 if seen.any() else 0.0,
        shots=sum(hit.hitter == side for hit in hits),
        avg_shot_speed_kmh=float(np.mean(speeds)) if speeds else None,
    )


# --- Helpers ---------------------------------------------------------------------


def _stitch(
    best: dict[Side, int],
    ranked: list[tuple[Side, int]],
    frames: IntArray,
    tracks: IntArray,
    feet_m: FloatArray,
    fps: float,
) -> dict[Side, list[int]]:
    """Every side's best track plus the tracks that continue it after an id switch.

    `ranked` has the candidate tracks of both sides, best score first, so when a
    person who stands still and the player who keeps moving both fit the same gap the
    player is tried first and the other is then seen in the same frames as him. A
    track joins one side only, and is tried again every round because a person whose
    id switched twice only fits after the first switch has been joined.
    """
    usable = np.isfinite(feet_m).all(axis=1)

    def seen(ids: list[int]) -> tuple[IntArray, FloatArray]:
        rows = np.flatnonzero(np.isin(tracks, ids) & usable)
        return frames[rows], feet_m[rows]

    chosen = {side: [track] for side, track in best.items()}
    taken = set(best.values())
    joined = True
    while joined:
        joined = False
        for side, track in ranked:
            fits = side in chosen and track not in taken
            if fits and _continues(*seen(chosen[side]), *seen([track]), fps):
                chosen[side].append(track)
                taken.add(track)
                joined = True
    return chosen


def _continues(
    known_frames: IntArray,
    known_feet: FloatArray,
    frames: IntArray,
    feet: FloatArray,
    fps: float,
) -> bool:
    """Whether a track can be the same person as the one seen at `known_frames`.

    Never in the same frame, and wherever one's sightings give way to the other's the
    person must have been able to walk from one foot position to the other in the
    time between, which is at most STITCH_MAX_GAP_S.
    """
    if np.intersect1d(known_frames, frames).size:
        return False
    frame = np.concatenate([known_frames, frames])
    xy = np.concatenate([known_feet, feet])
    new = np.arange(len(frame)) >= len(known_frames)
    order = np.argsort(frame, kind="stable")
    frame, xy, new = frame[order], xy[order], new[order]
    changes = new[1:] != new[:-1]  # consecutive sightings of two different tracks
    gap = np.diff(frame)[changes] / fps
    jump = np.linalg.norm(np.diff(xy, axis=0), axis=1)[changes]
    return bool(
        (gap <= STITCH_MAX_GAP_S).all()
        and (jump <= STITCH_SLACK_M + MAX_HUMAN_SPEED_MS * gap).all()
    )


def _walked_steps(feet_m: FloatArray, fps: float) -> tuple[FloatArray, BoolArray]:
    """Per step, (N-1,): its length if it counts as walked and else 0, and whether it is
    believable at all, which is seen at both ends and at a human speed.
    """
    step = np.linalg.norm(np.diff(feet_m, axis=0), axis=1)  # NaN across gaps
    seen = step * fps <= MAX_HUMAN_SPEED_MS  # False for NaN too
    return np.where(seen & _is_moving(feet_m, fps)[:-1], step, 0.0), seen


def _is_moving(feet_m: FloatArray, fps: float) -> BoolArray:
    """Whether the player covers STANDING_SPEED_MS or more across STANDING_CHORD_S."""
    n = len(feet_m)
    frame = np.arange(n)
    half = _frames(STANDING_CHORD_S / 2, fps)
    ahead, behind = np.minimum(frame + half, n - 1), np.maximum(frame - half, 0)
    seconds = np.maximum(ahead - behind, 1) / fps
    chord = np.linalg.norm(feet_m[ahead] - feet_m[behind], axis=1)
    return chord / seconds >= STANDING_SPEED_MS


def _frame_count(detections: Detections) -> int:
    return max(len(detections.people), len(detections.ball))


def _frames(seconds: float, fps: float) -> int:
    """A duration as a whole number of frames, at least one."""
    return max(1, round(seconds * fps))


def _flatten_people(
    detections: Detections,
) -> tuple[IntArray, IntArray, FloatArray, FloatArray, FloatArray]:
    """Every tracked person of every frame as parallel arrays, feet in court meters."""
    frames, tracks, conf, boxes, feet_px = [], [], [], [], []
    for i, people in enumerate(detections.people):
        for person in people:
            box = np.asarray(person.box_px, dtype=float)
            if (
                person.track_id is None
                or box.shape != (4,)
                or not np.isfinite(box).all()
            ):
                continue
            frames.append(i)
            tracks.append(person.track_id)
            conf.append(person.confidence)
            boxes.append(box)
            feet_px.append(person.foot_px)
    feet_m = detections.calibration.to_court(np.array(feet_px).reshape(-1, 2))
    return (
        np.array(frames, dtype=np.intp),
        np.array(tracks, dtype=np.intp),
        np.array(conf, dtype=float),
        np.array(boxes, dtype=float).reshape(-1, 4),
        feet_m,
    )


def _in_half(feet_m: FloatArray, side: Side) -> BoolArray:
    """Whether each foot point is inside the side's half court plus its margin."""
    x, y = feet_m[:, 0], feet_m[:, 1]
    depth = LENGTH / 2 + PLAYER_BASELINE_MARGIN_M
    in_depth = (y > 0) & (y <= depth) if side is Side.FAR else (y <= 0) & (y >= -depth)
    return in_depth & (np.abs(x) <= DOUBLES_WIDTH / 2 + PLAYER_SIDE_MARGIN_M)


def _fill_short_gaps(values: FloatArray, max_gap: int) -> FloatArray:
    """Linearly interpolate runs of unknown rows no longer than max_gap frames.

    Only gaps with a known row on both sides are filled: nothing is extrapolated.
    """
    known = ~np.isnan(values).any(axis=1)
    seen = np.flatnonzero(known)
    out = values.copy()
    if seen.size < 2:
        return out
    frame = np.arange(len(values))
    after = np.searchsorted(seen, frame)  # index of the next known row
    inside = (~known) & (after > 0) & (after < seen.size)
    gap = np.zeros(len(values), dtype=int)
    gap[inside] = seen[after[inside]] - seen[after[inside] - 1] - 1
    fill = inside & (gap <= max_gap)
    for column in range(values.shape[1]):
        out[fill, column] = np.interp(frame[fill], seen, values[seen, column])
    return out


def _runs(mask: BoolArray) -> list[tuple[int, int]]:
    """Half-open index ranges of the consecutive True stretches of a mask."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    )


def _extend_back(mask: BoolArray, frames: int) -> BoolArray:
    """True at every frame that has a True within the next `frames` frames."""
    reached = np.convolve(mask[::-1].astype(int), np.ones(frames + 1, dtype=int))
    return reached[: len(mask)][::-1] > 0


def _contact(
    distance: FloatArray,
    raised: FloatArray,
    jitter: FloatArray,
    stretch: IntArray,
    lag: int,
) -> int:
    """The frame of a confirmed stretch at which the ball meets the hitter.

    `distance` is the ball's distance to the centre of the hitter's box, `raised` its
    height above his feet and `jitter` how far either wanders from frame to frame,
    all per frame and in box heights. The stretch has a frame with a known distance,
    `lag` is how many frames its end can trail the contact.

    A ball comes to the hitter and leaves, and the contact is where it is closest.
    The first frame within jitter of the closest, not the closest itself: far from the
    camera the ball lingers beside him after the contact, and there the closest frame
    is only jitter. The search starts `lag` frames before the stretch, which can begin
    after the ball arrived.

    A ball that never came closer started in his hand: a serve. It is struck at the
    end of the toss, the last frame it is still as high as it gets.
    """
    arriving = np.arange(max(stretch[0] - lag, 0), stretch[-1] + 1)
    reach = distance[arriving]
    closest = np.nanmin(reach)
    meeting = np.flatnonzero(reach <= closest + jitter[arriving])[0]
    if np.nanmax(reach[: meeting + 1]) - closest >= HIT_MIN_APPROACH:
        return int(arriving[meeting])
    tossing = np.arange(stretch[0], min(stretch[-1] + lag, len(raised) - 1) + 1)
    top = raised[tossing]
    return int(tossing[np.flatnonzero(top >= np.nanmax(top) - jitter[tossing])[-1]])


def _centre_distance(points: FloatArray, boxes: FloatArray) -> FloatArray:
    """Distance from each point to the centre of its frame's box. NaN if unknown."""
    centre = np.stack([boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]], axis=1)
    return np.linalg.norm(points - centre / 2, axis=1)


def _box_distance(points: FloatArray, boxes: FloatArray) -> FloatArray:
    """Distance from each point to its frame's box, 0 inside it. NaN if unknown."""
    x, y = points[:, 0], points[:, 1]
    dx = np.maximum(np.maximum(boxes[:, 0] - x, x - boxes[:, 2]), 0)
    dy = np.maximum(np.maximum(boxes[:, 1] - y, y - boxes[:, 3]), 0)
    return np.hypot(dx, dy)
