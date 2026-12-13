"""Behaviour of the analytics stage, checked against a synthetic match with known truth.

The world is a real pinhole camera looking at a court in 3D: players are boxes on the
ground, the ball flies on parabolas and bounces, and the calibration is the true
ground-plane homography of that camera. So the ball in the air projects where a real
one would (not where the homography would put it), and everything the analysis
reports can be compared with numbers known by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np
import pytest

from tennisvision.analytics import (
    FEET_SIGMA_S,
    MAX_HUMAN_SPEED_MS,
    analyze,
    build_shots,
    clean_ball,
    cumulative_distance,
    detect_hits,
    player_stats,
    smooth_path,
)
from tennisvision.court import KEYPOINTS_M
from tennisvision.domain import (
    BallDetection,
    BallTrack,
    CourtCalibration,
    Detections,
    FloatArray,
    Hit,
    PersonDetection,
    PlayerTrack,
    Side,
    VideoMeta,
)

WIDTH, HEIGHT = 1280, 720
GRAVITY = 9.81
PLAYER_HEIGHT_M = 1.85
CONTACT_HEIGHT_M = 1.0

# Where each camera sits: (height above the court, focal length in pixels). The low
# one flattens the view, which makes the ball's vertical motion dominate the image,
# and the flat one so much that a ball hit by the far player keeps climbing the image
# for a quarter of a second after the contact.
CAMERAS = {"high": (13.0, 1500.0), "low": (9.0, 1800.0), "flat": (8.0, 1900.0)}


class Camera:
    """A pinhole camera 33 m behind the centre of the court, looking at it."""

    def __init__(self, height_m: float, focal_px: float) -> None:
        self.position = np.array([0.0, -33.0, height_m])
        self.focal = focal_px
        forward = np.array([0.0, -2.0, 0.0]) - self.position
        self.forward = forward / np.linalg.norm(forward)
        right = np.cross(self.forward, [0.0, 0.0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)

    def project(self, points_m: FloatArray) -> FloatArray:
        """(N, 3) world meters (x, y, height) -> (N, 2) pixels."""
        rel = np.atleast_2d(points_m) - self.position
        depth = rel @ self.forward
        return np.stack(
            [
                WIDTH / 2 + self.focal * (rel @ self.right) / depth,
                HEIGHT / 2 - self.focal * (rel @ self.up) / depth,
            ],
            axis=1,
        )

    def calibration(self) -> CourtCalibration:
        keypoints = self.project(np.c_[KEYPOINTS_M, np.zeros(len(KEYPOINTS_M))])
        homography, _ = cv2.findHomography(keypoints, KEYPOINTS_M)
        return CourtCalibration(homography, keypoints, reprojection_error_px=0.0)

    def person_boxes(self, feet_m: FloatArray) -> FloatArray:
        """(N, 2) court positions -> (N, 4) boxes of a person standing there."""
        ground = np.c_[feet_m, np.zeros(len(feet_m))]
        foot = self.project(ground)
        head = self.project(ground + [0.0, 0.0, PLAYER_HEIGHT_M])
        left = self.project(ground - [0.35, 0.0, 0.0])
        right = self.project(ground + [0.35, 0.0, 0.0])
        return np.c_[left[:, 0], head[:, 1], right[:, 0], foot[:, 1]]


def path(waypoints: list[tuple[float, float, float]], t: FloatArray) -> FloatArray:
    """Position at times t of a player moving between (t, x, y) waypoints.

    Each leg eases in and out, because a person cannot reverse direction instantly:
    straight-line interpolation would put sharp corners in the truth that no one runs.
    """
    way = np.asarray(waypoints, dtype=float)
    leg = np.clip(np.searchsorted(way[:, 0], t, side="right") - 1, 0, len(way) - 2)
    u = np.clip((t - way[leg, 0]) / (way[leg + 1, 0] - way[leg, 0]), 0.0, 1.0)
    ease = (u * u * (3.0 - 2.0 * u))[:, None]
    return way[leg, 1:] + (way[leg + 1, 1:] - way[leg, 1:]) * ease


Hit3 = tuple[float, Side, float]  # time, hitter, height of the contact in meters


def ball_flight(
    t: FloatArray,
    hits: list[Hit3],
    paths: dict[Side, list[tuple[float, float, float]]],
    bounces: list[float],
    toss: bool,
) -> FloatArray:
    """(N, 3) ball position, NaN where no flight is defined.

    Between two hits the ball moves at constant speed over the ground and follows two
    parabolas in height: down to the bounce at `bounces[i]` (fraction of the flight),
    then up to the next racket. With `toss`, the ball starts in the first hitter's
    hand and rises to the contact, which is at the top of the toss.
    """
    ball = np.full((len(t), 3), np.nan)
    for (t0, side0, h0), (t1, side1, h1), bounce in zip(
        hits, hits[1:], bounces, strict=False
    ):
        inside = (t >= t0) & (t <= t1)
        start = path(paths[side0], np.array([t0]))[0]
        end = path(paths[side1], np.array([t1]))[0]
        s = t[inside] - t0
        flight = t1 - t0
        to_bounce = bounce * flight
        after_bounce = flight - to_bounce
        climb = (0.5 * GRAVITY * to_bounce**2 - h0) / to_bounce
        rebound = (h1 + 0.5 * GRAVITY * after_bounce**2) / after_bounce
        height = np.where(
            s <= to_bounce,
            h0 + climb * s - 0.5 * GRAVITY * s**2,
            rebound * (s - to_bounce) - 0.5 * GRAVITY * (s - to_bounce) ** 2,
        )
        ground = start + (end - start) * (s / flight)[:, None]
        ball[inside] = np.c_[ground, np.maximum(height, 0.0)]
    if toss:
        t0, side, top = hits[0]
        early = t <= t0
        height = top - (top - CONTACT_HEIGHT_M) * (1 - t[early] / t0) ** 2
        ball[early] = np.c_[path(paths[side], t[early]), height]
    return ball


# The rally: times are multiples of 0.2 s so every hit lands on a whole frame at
# 25, 30 and 60 fps. The first and last entries are off-screen hits that make the
# ball already be flying when the clip starts and still be flying when it ends.
HITS: list[Hit3] = [
    (-1.2, Side.FAR, CONTACT_HEIGHT_M),
    (0.8, Side.NEAR, CONTACT_HEIGHT_M),
    (2.0, Side.FAR, CONTACT_HEIGHT_M),
    (3.4, Side.NEAR, CONTACT_HEIGHT_M),
    (4.6, Side.FAR, CONTACT_HEIGHT_M),
    (6.0, Side.NEAR, CONTACT_HEIGHT_M),
    (7.2, Side.FAR, CONTACT_HEIGHT_M),
    (8.6, Side.NEAR, CONTACT_HEIGHT_M),
]
SECONDS = 8.4
PATHS = {
    Side.NEAR: [
        (-1.2, -1.0, -12.5),
        (0.8, -1.5, -12.5),
        (2.0, 1.0, -12.8),
        (3.4, 2.0, -12.3),
        (4.6, -2.0, -13.0),
        (6.0, -0.5, -12.6),
        (7.2, 2.5, -12.9),
        (8.6, 0.0, -12.5),
    ],
    Side.FAR: [
        (-1.2, 1.0, 12.5),
        (0.8, 1.5, 12.8),
        (2.0, 0.5, 12.5),
        (3.4, -2.5, 12.9),
        (4.6, -2.0, 12.4),
        (6.0, 1.5, 12.8),
        (7.2, 2.0, 12.5),
        (8.6, 0.0, 12.5),
    ],
}


# A point that starts with a serve: toss, contact at the top of it (2.8 m), a flight
# of 0.6 s that lands in the service box, then a rally. Same times for either server.
SERVE_SECONDS = 6.4
SERVE_HITS: list[tuple[float, float]] = [(0.8, 2.8), (1.4, 1.0), (2.8, 1.0), (4.0, 1.0)]
SERVE_END = (5.4, 1.0)
SERVE_BOUNCES = [0.75, 0.8, 0.8, 0.8, 0.8]
SERVE_PATH = [
    (0.0, 1.0, 12.9),
    (0.8, 1.0, 12.9),
    (1.4, 0.0, 12.5),
    (2.8, 2.0, 12.6),
    (4.0, -1.5, 12.8),
    (5.4, 1.0, 12.5),
    (7.0, 0.0, 12.5),
]


def other(side: Side) -> Side:
    return Side.FAR if side is Side.NEAR else Side.NEAR


def serve_point(
    server: Side,
) -> tuple[list[Hit3], dict[Side, list[tuple[float, float, float]]]]:
    """Hits and player paths of a point served by `server` (mirrored for the other)."""
    sides = [server, other(server)] * 3
    hits = [
        (t, side, h)
        for (t, h), side in zip(
            [*SERVE_HITS, SERVE_END, (7.0, 1.0)], sides, strict=False
        )
    ]
    near = [(t, x, -y) for t, x, y in SERVE_PATH]
    far = [(t, -x, y) for t, x, y in SERVE_PATH]
    return hits, {Side.NEAR: near, Side.FAR: far}


@dataclass
class World:
    detections: Detections
    t: FloatArray
    feet: dict[Side, FloatArray]  # true court position per frame
    hits: list[tuple[int, Side]]  # true (frame, hitter) inside the clip
    ball_px: FloatArray  # true ball in the image, NaN while it is not in flight

    def distance(self, side: Side) -> float:
        return float(np.linalg.norm(np.diff(self.feet[side], axis=0), axis=1).sum())


def make_world(
    *,
    fps: float = 25.0,
    camera: str = "high",
    bounce: float = 0.8,
    bounces: list[float] | None = None,
    hits: list[Hit3] | None = None,
    seconds: float = SECONDS,
    toss: bool = False,
    seed: int = 0,
    pixel_jitter: float = 2.0,
    ball_miss: float = 0.15,
    player_miss: float = 0.0,
    distractors: bool = True,
    ball_false_positives: bool = True,
    paths: dict[Side, list[tuple[float, float, float]]] | None = None,
) -> World:
    rng = np.random.default_rng(seed)
    cam = Camera(*CAMERAS[camera])
    paths = paths or PATHS
    hits = hits or HITS
    n = round(seconds * fps)
    t = np.arange(n) / fps
    feet = {side: path(paths[side], t) for side in Side}

    actors: list[tuple[int, FloatArray, float]] = [
        (1, feet[Side.NEAR], player_miss),
        (2, feet[Side.FAR], player_miss),
    ]
    if distractors:
        still = lambda x, y: np.tile([x, y], (n, 1))  # noqa: E731
        actors += [
            (7, still(-7.5, -14.5), 0.0),  # line judge in the margin, never moves
            (8, still(7.5, 0.0), 0.0),  # umpire's chair at the net post
            (9, still(-8.0, 14.0), 0.0),  # line judge behind the far baseline
            (10, path([(0, 20, 10), (seconds, -20, 10)], t), 0.0),  # crowd walking
        ]
        kid = path([(3.0, -8.0, 13.0), (6.0, -8.0, 7.0)], t)  # ball kid, 3 s on court
        kid[(t < 3.0) | (t > 6.0)] = np.nan
        actors.append((11, kid, 0.0))

    people: list[list[PersonDetection]] = [[] for _ in range(n)]
    for track_id, position, miss in actors:
        boxes = cam.person_boxes(np.nan_to_num(position, nan=0.0))
        boxes += rng.normal(0.0, pixel_jitter, boxes.shape)
        for i in range(n):
            if np.isnan(position[i]).any() or rng.random() < miss:
                continue
            people[i].append(PersonDetection(boxes[i], 0.9, track_id))

    ball_xyz = ball_flight(t, hits, paths, bounces or [bounce] * len(hits), toss)
    in_flight = ~np.isnan(ball_xyz).any(axis=1)
    pixels = np.full((n, 2), np.nan)
    pixels[in_flight] = cam.project(ball_xyz[in_flight])
    true_pixels = pixels.copy()
    pixels += rng.normal(0.0, pixel_jitter * 0.75, pixels.shape)
    seen = in_flight & (rng.random(n) >= ball_miss)
    truth = [(round(h * fps), s) for h, s, _ in hits if 0 <= round(h * fps) < n]
    for frame, _ in truth:  # the ball is hardest to see at the racket
        seen[frame : frame + max(1, round(0.12 * fps))] = False
    ball = [BallDetection(pixels[i], 0.8) if seen[i] else None for i in range(n)]
    if ball_false_positives:
        # One lone detection, and one short cluster, on the other side of the image.
        for frame in (int(1.4 * fps), int(5.2 * fps), int(5.2 * fps) + 1):
            ball[frame] = BallDetection(np.array([1150.0, 90.0]), 0.5)

    meta = VideoMeta(fps=fps, width=WIDTH, height=HEIGHT, frame_count=n)
    detections = Detections(meta, cam.calibration(), people, ball)
    return World(detections, t, feet, truth, true_pixels)


def tolerance(fps: float, seconds: float = 0.12) -> int:
    return max(1, round(seconds * fps))


def renumbered(detections: Detections, new_id) -> Detections:
    """The same detections with other tracker ids: new_id(frame, id) -> id."""
    people = [
        [PersonDetection(p.box_px, p.confidence, new_id(i, p.track_id)) for p in frame]
        for i, frame in enumerate(detections.people)
    ]
    return replace(detections, people=people)


def with_person(
    detections: Detections, track_id: int, feet_m: FloatArray
) -> Detections:
    """The detections plus one more tracked person, standing at feet_m (NaN: absent)."""
    boxes = Camera(*CAMERAS["high"]).person_boxes(np.nan_to_num(feet_m))
    boxes += np.random.default_rng(track_id).normal(0.0, 2.0, boxes.shape)
    people = [
        frame
        if np.isnan(feet_m[i]).any()
        else [*frame, PersonDetection(boxes[i], 0.9, track_id)]
        for i, frame in enumerate(detections.people)
    ]
    return replace(detections, people=people)


# --- Players ---------------------------------------------------------------------


def test_each_side_gets_the_player_not_the_line_judges():
    # The players are missed in half the frames, so a judge who never moves is on
    # screen for more frames than either of them.
    world = make_world(player_miss=0.5)

    analysis = analyze(world.detections)

    for side in Side:
        feet = analysis.players[side].feet_m
        seen = ~np.isnan(feet).any(axis=1)
        assert seen.mean() > 0.9  # short misses are bridged
        error = np.linalg.norm(feet[seen] - world.feet[side][seen], axis=1)
        assert error.mean() < 0.35
        assert error.max() < 1.0


def test_players_found_when_the_tracker_gives_the_court_other_ids():
    world = make_world()
    swapped = {1: 41, 2: 5, 7: 2, 8: 1}  # the judges now carry the old player ids
    people = [
        [
            PersonDetection(p.box_px, p.confidence, swapped.get(p.track_id, p.track_id))
            for p in frame
        ]
        for frame in world.detections.people
    ]
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    assert np.nanmean(analysis.players[Side.NEAR].feet_m[:, 1]) == pytest.approx(
        np.mean(world.feet[Side.NEAR][:, 1]), abs=0.5
    )
    assert np.nanmean(analysis.players[Side.FAR].feet_m[:, 1]) == pytest.approx(
        np.mean(world.feet[Side.FAR][:, 1]), abs=0.5
    )


def test_people_without_a_track_id_are_never_chosen():
    world = make_world(distractors=False)
    stray = PersonDetection(np.array([600.0, 300.0, 660.0, 420.0]), 0.99, None)
    people = [[stray, *frame] for frame in world.detections.people]
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    for side in Side:
        seen = ~np.isnan(analysis.players[side].feet_m).any(axis=1)
        assert seen.mean() > 0.95
        error = np.linalg.norm(
            analysis.players[side].feet_m[seen] - world.feet[side][seen], axis=1
        )
        assert error.mean() < 0.35


def test_losing_a_player_does_not_disturb_the_other_side():
    world = make_world()
    people = [
        [p for p in frame if p.track_id != 2] for frame in world.detections.people
    ]
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    near = analysis.players[Side.NEAR].feet_m
    error = np.linalg.norm(near - world.feet[Side.NEAR], axis=1)
    assert np.isfinite(error).all() and error.mean() < 0.35
    assert analysis.stats[Side.NEAR].distance_m == pytest.approx(
        world.distance(Side.NEAR), rel=0.10
    )


def test_a_player_whose_track_id_drops_out_now_and_then_is_still_followed():
    world = make_world(distractors=False)
    rng = np.random.default_rng(3)
    people = [
        [
            PersonDetection(
                p.box_px, p.confidence, None if rng.random() < 0.1 else p.track_id
            )
            for p in frame
        ]
        for frame in world.detections.people
    ]
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    for side in Side:
        feet = analysis.players[side].feet_m
        assert np.isfinite(feet).all(axis=1).mean() > 0.95  # lost ids are short gaps
        error = np.linalg.norm(feet - world.feet[side], axis=1)
        assert np.nanmean(error) < 0.35


@pytest.mark.parametrize("fps", [25.0, 60.0])
@pytest.mark.parametrize(
    "switches",
    [{1: 0.4}, {2: 0.5}, {1: 0.4, 2: 0.5}],
    ids=["near", "far", "both"],
)
def test_a_player_whose_track_id_changes_mid_rally_is_followed_to_the_end(
    fps, switches
):
    # The tracker loses a player (net, crossing) and gives him a new id: the rest of
    # the rally must still be his, as if nothing had happened.
    world = make_world(fps=fps, seed=1)
    n = len(world.detections.people)
    at = {track: int(n * share) for track, share in switches.items()}
    detections = renumbered(
        world.detections, lambda i, t: t + 100 if i >= at.get(t, n) else t
    )

    analysis = analyze(detections)
    unswitched = analyze(world.detections)

    assert [h.hitter for h in analysis.hits] == [s for _, s in world.hits]
    assert analysis.hits == unswitched.hits
    assert analysis.shots == unswitched.shots
    for side in Side:
        np.testing.assert_allclose(
            analysis.players[side].feet_m, unswitched.players[side].feet_m
        )
        assert analysis.stats[side] == unswitched.stats[side]
        assert analysis.stats[side].distance_m == pytest.approx(
            world.distance(side), rel=0.10
        )


def test_a_player_whose_track_id_changes_twice_is_still_one_player():
    world = make_world(seed=1)
    n = len(world.detections.people)
    first, second = int(0.3 * n), int(0.6 * n)
    detections = renumbered(
        world.detections,
        lambda i, t: t if t != 1 else 1 if i < first else 101 if i < second else 201,
    )

    analysis = analyze(detections)

    np.testing.assert_allclose(
        analysis.players[Side.NEAR].feet_m,
        analyze(world.detections).players[Side.NEAR].feet_m,
    )


@pytest.mark.parametrize(
    ("fps", "gap_s", "followed"),
    [(25.0, 0.5, True), (60.0, 0.95, True), (25.0, 1.1, False), (60.0, 1.05, False)],
)
def test_a_player_unseen_for_up_to_a_second_is_followed_past_the_gap(
    fps, gap_s, followed
):
    # He is lost while sprinting (3 m/s and more, a few metres over the gap) and found
    # again under a new id: his track resumes if the gap is at most a second, whatever
    # the fps, and if it is longer whoever stands there is taken for a stranger.
    world = make_world(fps=fps, distractors=False, seed=1)
    n = len(world.detections.people)
    gone = range(int(6.1 * fps), int(6.1 * fps) + round(gap_s * fps))
    people = [
        [p for p in frame if not (p.track_id == 1 and i in gone)]
        for i, frame in enumerate(world.detections.people)
    ]
    detections = renumbered(
        replace(world.detections, people=people),
        lambda i, t: 101 if t == 1 and i >= gone.stop else t,
    )
    margin = int(0.4 * fps)  # the smoothing stops at the gap

    feet = analyze(detections).players[Side.NEAR].feet_m

    for seen in (slice(0, gone.start - margin), slice(gone.stop + margin, n)):
        known = np.isfinite(feet[seen]).all(axis=1)
        if seen.start == 0 or followed:
            assert known.all()
            error = np.linalg.norm(feet[seen] - world.feet[Side.NEAR][seen], axis=1)
            assert error.mean() < 0.35 and error.max() < 1.0
        else:
            assert not known.any()


@pytest.mark.parametrize(
    ("spot", "delay_s"),
    [((-6.5, -5.0), 0.0), (None, 2.0)],
    ids=["too_far_to_have_walked", "too_long_unseen"],
)
def test_someone_who_shows_up_where_or_when_the_player_could_not_be_is_a_stranger(
    spot, delay_s
):
    # The player's track ends for good and, with a new id, somebody else stands where
    # he could not have got to in time, or turns up after he had been gone for seconds
    # (and then at his side).
    world = make_world(seed=1)
    fps = world.detections.meta.fps
    n = len(world.detections.people)
    switch = int(0.4 * n)
    people = [
        [p for p in frame if not (p.track_id == 1 and i >= switch)]
        for i, frame in enumerate(world.detections.people)
    ]
    last = world.feet[Side.NEAR][switch - 1]
    spot = last + [0.5, 0.0] if spot is None else np.array(spot)
    stranger = np.full((n, 2), np.nan)
    stranger[switch + round(delay_s * fps) :] = spot
    detections = with_person(replace(world.detections, people=people), 50, stranger)

    analysis = analyze(detections)

    assert np.isnan(analysis.players[Side.NEAR].feet_m[switch + 5 :]).all()


def test_someone_who_runs_beside_the_player_is_never_taken_for_him():
    # A ball kid or a partner always within a metre of him, seen in most of his frames:
    # close enough to be joined, but nobody is in two places, so he never is.
    world = make_world(seed=1)
    n = len(world.detections.people)
    beside = world.feet[Side.NEAR] + [0.5, 0.0]
    beside[np.random.default_rng(1).random(n) < 0.2] = np.nan
    detections = with_person(world.detections, 80, beside)

    analysis = analyze(detections)

    np.testing.assert_allclose(
        analysis.players[Side.NEAR].feet_m,
        analyze(world.detections).players[Side.NEAR].feet_m,
    )


@pytest.mark.parametrize("judge_changes_id", [False, True], ids=["same_id", "new_id"])
def test_a_line_judge_next_to_the_player_at_an_id_switch_is_not_taken_for_him(
    judge_changes_id,
):
    # The judge stands a step away from where the player is when his id changes, and
    # a judge's id changes at that moment too. The player moves, the judge does not:
    # a person seen in the same frames as the player is never the player's continuation.
    world = make_world(seed=1)
    n = len(world.detections.people)
    switch = int(0.4 * n)
    judge = np.tile(world.feet[Side.NEAR][switch] + [0.6, 0.0], (n, 1))
    detections = renumbered(
        world.detections, lambda i, t: t + 100 if t == 1 and i >= switch else t
    )
    # The judge's old id sorts before the player's: ranked by id, he would go first.
    if judge_changes_id:
        old, new = judge.copy(), judge.copy()
        old[switch:] = np.nan
        new[:switch] = np.nan
        detections = with_person(with_person(detections, 0, old), 103, new)
    else:
        detections = with_person(detections, 0, judge)

    analysis = analyze(detections)

    np.testing.assert_allclose(
        analysis.players[Side.NEAR].feet_m,
        analyze(world.detections).players[Side.NEAR].feet_m,
    )


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_distance_is_close_to_truth_despite_jitter(fps):
    world = make_world(pixel_jitter=2.0, fps=fps)

    analysis = analyze(world.detections)

    for side in Side:
        truth = world.distance(side)
        assert analysis.stats[side].distance_m == pytest.approx(truth, rel=0.10)

    # The test would be vacuous if jitter did not matter: the unsmoothed path is far off.
    raw = np.array(
        [p.foot_px for f in world.detections.people for p in f if p.track_id == 1]
    )
    raw_m = world.detections.calibration.to_court(raw)
    assert np.linalg.norm(np.diff(raw_m, axis=0), axis=1).sum() > 1.5 * world.distance(
        Side.NEAR
    )


def test_speeds_are_close_to_truth():
    world = make_world()

    analysis = analyze(world.detections)

    for side in Side:
        step = np.linalg.norm(np.diff(world.feet[side], axis=0), axis=1)
        fps = world.detections.meta.fps
        stats = analysis.stats[side]
        assert stats.max_speed_kmh == pytest.approx(step.max() * fps * 3.6, rel=0.2)
        assert stats.avg_speed_kmh == pytest.approx(step.mean() * fps * 3.6, rel=0.12)


def walking(speed_ms: float, fps: float, seconds: float = 3.0) -> FloatArray:
    """(N, 2) court feet of a player who walks along x at a constant speed."""
    t = np.arange(round(seconds * fps)) / fps
    return np.c_[speed_ms * t, np.full_like(t, 12.0)]


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_a_steady_walk_is_measured_in_real_seconds_at_any_fps(fps):
    feet = walking(4.0, fps)
    track = PlayerTrack(Side.NEAR, np.zeros((len(feet), 4)), feet)

    stats = player_stats(Side.NEAR, track, [], [], fps)

    assert stats.distance_m == pytest.approx(4.0 * (len(feet) - 1) / fps, rel=1e-9)
    assert stats.max_speed_kmh == pytest.approx(4.0 * 3.6, rel=1e-9)
    assert stats.avg_speed_kmh == pytest.approx(4.0 * 3.6, rel=1e-9)


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_a_step_faster_than_a_person_can_run_is_a_glitch_whatever_the_fps(fps):
    just_under = walking(0.9 * MAX_HUMAN_SPEED_MS, fps)
    just_over = walking(1.1 * MAX_HUMAN_SPEED_MS, fps)

    assert cumulative_distance(just_under, fps)[-1] == pytest.approx(
        0.9 * MAX_HUMAN_SPEED_MS * (len(just_under) - 1) / fps, rel=1e-9
    )
    assert cumulative_distance(just_over, fps)[-1] == 0.0


def test_a_standing_player_covers_almost_no_distance():
    still = {
        Side.NEAR: [(0.0, 0.0, -12.5), (20.0, 0.0, -12.5)],
        Side.FAR: [(0.0, 0.0, 12.5), (20.0, 0.0, 12.5)],
    }
    world = make_world(paths=still, pixel_jitter=2.0)

    analysis = analyze(world.detections)

    for side in Side:
        assert analysis.stats[side].distance_m < 1.0


def test_a_long_gap_is_not_bridged_and_its_distance_not_invented():
    world = make_world(distractors=False)
    gone = range(int(3.0 * 25), int(5.0 * 25))  # near player out of sight for 2 s
    people = [
        [p for p in frame if not (p.track_id == 1 and i in gone)]
        for i, frame in enumerate(world.detections.people)
    ]
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    feet = analysis.players[Side.NEAR].feet_m
    middle = slice(int(3.5 * 25), int(4.5 * 25))
    assert np.isnan(feet[middle]).all()
    seen_truth = np.setdiff1d(np.arange(len(world.t)), list(gone))
    visible = np.linalg.norm(np.diff(world.feet[Side.NEAR], axis=0), axis=1)
    visible_distance = visible[np.isin(np.arange(len(visible)), seen_truth)].sum()
    assert analysis.stats[Side.NEAR].distance_m <= visible_distance * 1.05


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_cumulative_distance_ends_at_the_distance_in_the_stats(fps):
    world = make_world(fps=fps, seed=3)

    analysis = analyze(world.detections)

    for side in Side:
        feet = analysis.players[side].feet_m
        walked = cumulative_distance(feet, fps)
        assert walked.shape == (len(feet),)
        assert walked[0] == 0.0
        assert (np.diff(walked) >= 0).all()
        assert walked[-1] == analysis.stats[side].distance_m


def test_cumulative_distance_does_not_count_jitter_glitches_or_gaps():
    fps = 25.0
    rng = np.random.default_rng(0)
    feet = np.c_[np.zeros(200), np.full(200, 12.0)] + rng.normal(0.0, 0.03, (200, 2))
    raw = np.linalg.norm(np.diff(feet, axis=0), axis=1).sum()
    assert raw > 2.0  # jitter alone adds up to metres, or the rest would prove nothing
    assert cumulative_distance(feet, fps)[-1] < 0.1

    walk = walking(3.0, fps, seconds=8.0)
    glitch = walk.copy()
    glitch[100] += [3.0, 0.0]  # one frame where the feet jump 3 m and come back
    gap = walk.copy()
    gap[80:120] = np.nan
    steps_in_gap = 41  # every step that starts or ends on an unseen frame

    clean = cumulative_distance(walk, fps)
    assert cumulative_distance(glitch, fps)[100] <= clean[100]
    assert cumulative_distance(glitch, fps)[-1] <= clean[-1]
    walked = cumulative_distance(gap, fps)
    assert np.isfinite(walked).all()
    assert (np.diff(walked) >= 0).all()
    assert walked[-1] <= clean[-1] - steps_in_gap * 3.0 / fps + 1e-9
    assert walked[79] == walked[119]  # the gap adds nothing


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_smoothing_spreads_an_abrupt_move_over_the_same_seconds_at_any_fps(fps):
    xy = np.zeros((round(10 * fps), 2))
    xy[len(xy) // 2 :, 0] = 1.0

    profile = np.diff(smooth_path(xy, fps)[:, 0])  # a bell that adds up to 1
    frame = np.arange(len(profile))
    mean = (profile * frame).sum() / profile.sum()
    spread = np.sqrt((profile * (frame - mean) ** 2).sum() / profile.sum()) / fps

    assert spread == pytest.approx(FEET_SIGMA_S, rel=0.03)


def test_smoothing_keeps_short_gaps_filled_and_long_ones_open():
    fps = 25.0
    xy = np.c_[np.linspace(0.0, 10.0, 100), np.zeros(100)]
    xy[20:23] = np.nan  # 0.12 s
    xy[50:70] = np.nan  # 0.8 s

    smooth = smooth_path(xy, fps)

    assert np.isfinite(smooth[20:23]).all()
    assert np.isnan(smooth[50:70]).all()
    np.testing.assert_allclose(
        smooth[20:23, 0], xy[19, 0] + np.arange(1, 4) * 0.101, atol=0.15
    )


# --- Ball ------------------------------------------------------------------------


def test_ball_false_positives_are_dropped_and_not_marked_detected():
    world = make_world()
    fps = world.detections.meta.fps
    fake = [int(1.4 * fps), int(5.2 * fps), int(5.2 * fps) + 1]

    ball = clean_ball(world.detections)

    for frame in fake:
        assert not ball.detected[frame]
        # Filled in from its neighbours, or left unknown; never at the false position.
        assert np.isnan(ball.centers_px[frame, 0]) or ball.centers_px[frame, 0] < 1000


def test_short_ball_gaps_are_filled_and_long_ones_are_not():
    world = make_world(ball_false_positives=False, ball_miss=0.0)
    fps = world.detections.meta.fps
    ball_list = list(world.detections.ball)
    short = range(int(2.5 * fps), int(2.5 * fps) + 3)
    long_ = range(int(3.8 * fps), int(3.8 * fps) + int(0.8 * fps))
    for frame in (*short, *long_):
        ball_list[frame] = None
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        world.detections.people,
        ball_list,
    )

    ball = clean_ball(detections)

    assert np.isfinite(ball.centers_px[list(short)]).all()
    assert not ball.detected[list(short)].any()
    assert np.isnan(ball.centers_px[list(long_)]).all()
    seen = np.array([d is not None for d in ball_list])
    np.testing.assert_array_equal(ball.detected, seen)


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_a_fast_ball_is_not_taken_for_false_positives(fps):
    # 2.5 image widths per second is a fast serve: the ball moves 128 px per frame at
    # 25 fps, farther than a limit counted in image heights would let it.
    n = round(0.4 * fps)
    x = 100.0 + np.arange(n) * 2.5 * WIDTH / fps
    ball = [BallDetection(np.array([px, 360.0]), 0.9) for px in x]
    detections = blank(n, fps=fps, ball=ball)

    cleaned = clean_ball(detections)

    assert cleaned.detected.all()
    np.testing.assert_allclose(cleaned.centers_px[:, 0], x)


# --- Hits and shots --------------------------------------------------------------


@pytest.mark.parametrize("camera", ["high", "low", "flat"])
@pytest.mark.parametrize("fps", [25.0, 30.0, 60.0])
@pytest.mark.parametrize("bounce", [0.7, 0.8])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hits_are_found_once_each_with_the_right_hitter(camera, fps, bounce, seed):
    world = make_world(camera=camera, fps=fps, bounce=bounce, seed=seed)

    analysis = analyze(world.detections)

    # Every hit, in order, with its hitter; the bounce in the middle of every flight
    # (a kink in the image too) is not among them.
    assert [h.hitter for h in analysis.hits] == [s for _, s in world.hits]
    for found, (frame, _) in zip(analysis.hits, world.hits, strict=True):
        assert abs(found.frame - frame) <= tolerance(fps, 0.1)


@pytest.mark.parametrize("fps", [25.0, 30.0, 60.0])
def test_a_far_hit_is_where_the_ball_meets_the_player_not_where_the_image_turns(fps):
    # Seen from a flat camera, the court is so compressed by the far baseline that a
    # ball struck towards the camera keeps climbing the image after the contact: the
    # picture turns at the top of the arc, a quarter of a second later.
    world = make_world(camera="flat", fps=fps, bounce=0.85)
    for frame, side in world.hits:
        if side is Side.FAR:
            climbing = np.diff(world.ball_px[frame : frame + round(0.5 * fps), 1]) < 0
            assert np.argmin(climbing) / fps >= 0.2  # or the test would be vacuous

    analysis = analyze(world.detections)

    assert [h.hitter for h in analysis.hits] == [s for _, s in world.hits]
    for found, (frame, _) in zip(analysis.hits, world.hits, strict=True):
        assert abs(found.frame - frame) <= tolerance(fps, 0.1)


def serve_world(server: Side, fps: float, camera: str) -> World:
    hits, paths = serve_point(server)
    return make_world(
        hits=hits,
        paths=paths,
        bounces=SERVE_BOUNCES,
        seconds=SERVE_SECONDS,
        toss=True,
        fps=fps,
        camera=camera,
        ball_false_positives=False,
    )


@pytest.mark.parametrize("fps", [25.0, 60.0])
@pytest.mark.parametrize("camera", ["high", "low", "flat"])
def test_a_serve_from_the_far_side_is_the_first_hit(fps, camera):
    # The ball starts in the server's hand and is never closer to him than at the
    # start of the toss, so it is not timed like a ball that arrives: it is struck
    # where the toss ends.
    world = serve_world(Side.FAR, fps, camera)

    analysis = analyze(world.detections)

    assert [h.hitter for h in analysis.hits] == [s for _, s in world.hits]
    for found, (frame, _) in zip(analysis.hits, world.hits, strict=True):
        assert abs(found.frame - frame) <= tolerance(fps, 0.12)
    assert analysis.shots[0].speed_kmh > 2 * analysis.shots[1].speed_kmh  # a fast serve


@pytest.mark.parametrize("fps", [25.0, 60.0])
@pytest.mark.parametrize("camera", ["high", "low", "flat"])
def test_a_serve_from_the_near_side_does_not_spoil_the_rally_after_it(fps, camera):
    # Known limit: with no ball coming in to turn around, the near serve itself is
    # not recognised as a hit. What follows it must still be found, as precisely as
    # any other hit.
    world = serve_world(Side.NEAR, fps, camera)

    analysis = analyze(world.detections)

    assert [h.hitter for h in analysis.hits] == [s for _, s in world.hits[1:]]
    for found, (frame, _) in zip(analysis.hits, world.hits[1:], strict=True):
        assert abs(found.frame - frame) <= tolerance(fps, 0.12)


@pytest.mark.parametrize("camera", ["high", "low", "flat"])
def test_shot_speed_is_the_feet_distance_over_the_flight_time(camera):
    world = make_world(camera=camera)
    fps = world.detections.meta.fps

    analysis = analyze(world.detections)

    assert len(analysis.shots) == len(world.hits) - 1
    for shot, (start, hitter), (end, receiver) in zip(
        analysis.shots, world.hits, world.hits[1:], strict=False
    ):
        assert shot.hitter == hitter
        assert abs(shot.start_frame - start) <= tolerance(fps, 0.1)
        distance = np.linalg.norm(world.feet[receiver][end] - world.feet[hitter][start])
        speed = distance / ((end - start) / fps) * 3.6
        assert shot.distance_m == pytest.approx(distance, rel=0.06)
        assert shot.speed_kmh == pytest.approx(speed, rel=0.1)


def test_stats_count_each_players_shots_and_average_their_speed():
    world = make_world()

    analysis = analyze(world.detections)

    by_side = {s: [x.speed_kmh for x in analysis.shots if x.hitter == s] for s in Side}
    for side in Side:
        assert analysis.stats[side].shots == sum(h == side for _, h in world.hits)
        assert analysis.stats[side].avg_shot_speed_kmh == pytest.approx(
            np.mean(by_side[side])
        )


def test_the_ball_alone_cannot_make_a_hit_without_a_player_near_it():
    world = make_world(distractors=False)
    people = [[] for _ in world.detections.people]
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    assert analysis.hits == []
    assert analysis.shots == []
    assert [s.shots for s in analysis.stats.values()] == [0, 0]
    assert [s.avg_shot_speed_kmh for s in analysis.stats.values()] == [None, None]


def test_a_ball_that_turns_far_from_both_players_is_not_a_hit():
    world = make_world(distractors=False)
    # The same rally, but both players stand out wide beside the court.
    aside = {
        Side.NEAR: [(0.0, 8.0, -12.5), (SECONDS, 8.0, -12.5)],
        Side.FAR: [(0.0, -8.0, 12.5), (SECONDS, -8.0, 12.5)],
    }
    elsewhere = make_world(distractors=False, paths=aside, hits=[(0.8, Side.NEAR, 1.0)])
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        elsewhere.detections.people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    assert analysis.hits == []
    for side in Side:  # both players were found, they just are not where the ball is
        assert np.isfinite(analysis.players[side].feet_m).any()


def test_one_player_missing_still_finds_the_other_ones_hits():
    world = make_world(distractors=False)
    people = [
        [p for p in frame if p.track_id != 2] for frame in world.detections.people
    ]
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        people,
        world.detections.ball,
    )

    analysis = analyze(detections)

    assert {h.hitter for h in analysis.hits} == {Side.NEAR}
    assert len(analysis.hits) == 3
    assert analysis.shots == []  # a shot needs two players
    assert np.isnan(analysis.players[Side.FAR].feet_m).all()
    assert analysis.stats[Side.FAR].distance_m == 0.0


def test_shots_skip_hits_by_the_same_side_and_unknown_feet():
    fps = 25.0
    feet = np.zeros((100, 2))
    feet[:, 1] = -12.0
    far = np.full((100, 2), np.nan)
    far[60:] = [0.0, 12.0]
    players = {
        Side.NEAR: PlayerTrack(Side.NEAR, np.zeros((100, 4)), feet),
        Side.FAR: PlayerTrack(Side.FAR, np.zeros((100, 4)), far),
    }
    hits = [
        Hit(10, Side.NEAR),
        Hit(30, Side.NEAR),  # the far player's hit in between was missed
        Hit(50, Side.FAR),  # far player not yet seen at its own hit frame
        Hit(70, Side.NEAR),
        Hit(90, Side.FAR),
    ]

    shots = build_shots(hits, players, fps)

    assert [(s.start_frame, s.end_frame) for s in shots] == [(70, 90)]
    assert shots[0].distance_m == pytest.approx(24.0)
    assert shots[0].speed_kmh == pytest.approx(24.0 / 0.8 * 3.6)


# --- Degenerate inputs -----------------------------------------------------------


def blank(frames: int, fps: float = 25.0, ball=None, people=None) -> Detections:
    cam = Camera(*CAMERAS["high"])
    meta = VideoMeta(fps=fps, width=WIDTH, height=HEIGHT, frame_count=frames)
    return Detections(
        meta,
        cam.calibration(),
        people if people is not None else [[] for _ in range(frames)],
        ball if ball is not None else [None] * frames,
    )


@pytest.mark.parametrize("frames", [0, 1, 2, 5])
def test_empty_and_tiny_clips_give_empty_but_complete_results(frames):
    analysis = analyze(blank(frames))

    assert set(analysis.players) == set(Side)
    assert analysis.hits == [] and analysis.shots == []
    assert analysis.ball.centers_px.shape == (frames, 2)
    for side in Side:
        assert analysis.players[side].feet_m.shape == (frames, 2)
        assert analysis.stats[side].distance_m == 0.0
        assert analysis.stats[side].max_speed_kmh == 0.0
        assert analysis.stats[side].avg_shot_speed_kmh is None


def test_a_clip_without_a_ball_still_reports_the_players():
    world = make_world()
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        world.detections.people,
        [None] * len(world.detections.people),
    )

    analysis = analyze(detections)

    assert analysis.hits == []
    assert np.isnan(analysis.ball.centers_px).all()
    assert not analysis.ball.detected.any()
    for side in Side:
        assert analysis.stats[side].distance_m == pytest.approx(
            world.distance(side), rel=0.10
        )


def test_a_single_ball_detection_is_harmless():
    ball = [None] * 50
    ball[20] = BallDetection(np.array([640.0, 360.0]), 0.9)

    analysis = analyze(blank(50, ball=ball))

    assert analysis.hits == []
    assert analysis.ball.detected.sum() == 1


def test_ball_and_people_lists_of_different_length_do_not_raise():
    world = make_world()
    detections = Detections(
        world.detections.meta,
        world.detections.calibration,
        world.detections.people[:100],
        world.detections.ball,
    )

    analysis = analyze(detections)

    assert len(analysis.ball.centers_px) == len(world.detections.ball)
    assert len(analysis.players[Side.NEAR].feet_m) == len(world.detections.ball)


def test_non_finite_detections_are_ignored():
    people = [
        [PersonDetection(np.array([np.nan, 0.0, 10.0, 10.0]), 0.9, 1)]
        for _ in range(30)
    ]
    ball = [BallDetection(np.array([np.inf, np.nan]), 0.5)] * 30

    analysis = analyze(blank(30, people=people, ball=ball))

    assert analysis.hits == []
    assert not analysis.ball.detected.any()


@pytest.mark.parametrize("fps", [0.0, -25.0, float("nan")])
def test_a_video_without_a_usable_fps_is_rejected_loudly(fps):
    with pytest.raises(ValueError, match="fps"):
        analyze(blank(10, fps=fps))


def test_detect_hits_needs_no_players_to_return_nothing():
    world = make_world()
    ball = clean_ball(world.detections)
    n = len(ball.centers_px)
    nobody = {
        side: PlayerTrack(side, np.full((n, 4), np.nan), np.full((n, 2), np.nan))
        for side in Side
    }

    assert detect_hits(ball, nobody, world.detections.meta) == []


def test_hits_are_never_closer_together_than_a_real_exchange():
    # A ball zigzagging in front of both players: each turn is a hit by someone, but
    # turns 0.35 s apart cannot all be real, nobody returns a ball that fast.
    fps, n = 30.0, 90
    t = np.arange(n) / fps
    zigzag = np.abs(((t / 0.35 + 1) % 2) - 1)
    ball = BallTrack(np.c_[np.full(n, 500.0), 300 + 200 * zigzag], np.ones(n, bool))
    box = np.tile([450.0, 250.0, 550.0, 450.0], (n, 1))
    both = {side: PlayerTrack(side, box, np.zeros((n, 2))) for side in Side}
    meta = VideoMeta(fps=fps, width=WIDTH, height=HEIGHT, frame_count=n)

    hits = detect_hits(ball, both, meta)

    assert len(hits) >= 3
    assert np.diff([h.frame for h in hits]).min() >= 0.4 * fps
