from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from tennisvision.analytics import player_stats
from tennisvision.domain import (
    Analysis,
    BallTrack,
    CourtCalibration,
    Hit,
    PlayerStats,
    PlayerTrack,
    Shot,
    Side,
    VideoMeta,
)
from tennisvision.render import _COLOR, render

W, H, N, FPS = 640, 480, 40, 25.0
GRAY = 90
BALL_ROW = 300  # no player, panel or horizontal court line crosses this row at W=640


def homography(w: int, h: int) -> np.ndarray:
    """Top-down view: the image centre is the net centre, 16 m across and 24 m high."""
    return np.array([[16 / w, 0, -8], [0, -24 / h, 12], [0, 0, 1.0]])


def to_px(x_m: float, y_m: float, w: int = W, h: int = H) -> tuple[float, float]:
    return (x_m + 8) * w / 16, (12 - y_m) * h / 24


def make_analysis(w: int = W, h: int = H, n: int = N) -> Analysis:
    """Near player walks right along y = -8 m, far player stands at (2, 8) m."""
    calibration = CourtCalibration(
        image_to_court=homography(w, h),
        keypoints_px=np.zeros((14, 2)),
        reprojection_error_px=0.0,
    )
    near_feet = np.array([[-2 + 4 * i / (n - 1), -8.0] for i in range(n)])
    far_feet = np.tile([2.0, 8.0], (n, 1))
    players = {
        Side.NEAR: PlayerTrack(Side.NEAR, boxes_from(near_feet, w, h), near_feet),
        Side.FAR: PlayerTrack(Side.FAR, boxes_from(far_feet, w, h), far_feet),
    }
    ball = BallTrack(
        centers_px=np.array([[20.0 + 15 * i, BALL_ROW] for i in range(n)]),
        detected=np.ones(n, dtype=bool),
    )
    return Analysis(
        meta=VideoMeta(fps=FPS, width=w, height=h, frame_count=n),
        calibration=calibration,
        players=players,
        ball=ball,
        hits=[],
        shots=[],
        stats={
            side: PlayerStats(side, 0.0, 0.0, 0.0, 0, None)
            for side in (Side.NEAR, Side.FAR)
        },
    )


def boxes_from(feet_m: np.ndarray, w: int, h: int) -> np.ndarray:
    boxes = []
    for x_m, y_m in feet_m:
        x, y = to_px(x_m, y_m, w, h)
        boxes.append([x - 15, y - 60, x + 15, y])
    return np.array(boxes)


def without_players(analysis: Analysis) -> Analysis:
    """Same analysis with nobody seen: boxes and feet unknown."""
    return replace(
        analysis,
        players={
            side: PlayerTrack(
                side, np.full_like(t.boxes_px, np.nan), np.full_like(t.feet_m, np.nan)
            )
            for side, t in analysis.players.items()
        },
    )


def without_ball(analysis: Analysis) -> Analysis:
    n = len(analysis.ball.centers_px)
    return replace(
        analysis,
        ball=BallTrack(np.full((n, 2), np.nan), np.zeros(n, dtype=bool)),
    )


def blank(w: int = W, h: int = H, n: int = N) -> list[np.ndarray]:
    return [np.full((h, w, 3), GRAY, np.uint8) for _ in range(n)]


def frame_at(analysis: Analysis, i: int, w: int = W, h: int = H) -> np.ndarray:
    return list(render(blank(w, h, i + 1), analysis))[i]


def top_right(img: np.ndarray) -> np.ndarray:
    return img[: img.shape[0] // 2, img.shape[1] // 2 :]


def top_left(img: np.ndarray) -> np.ndarray:
    return img[: img.shape[0] // 2, : img.shape[1] // 2]


def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.any(a != b, axis=2)


def mini_court(img: np.ndarray) -> np.ndarray:
    """The top-right strip that holds the mini-court and none of the stats text."""
    return img[: img.shape[0] // 2, round(0.8 * img.shape[1]) :]


def centre(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()])


def stats_panel(analysis: Analysis, i: int) -> dict[str, list[str]]:
    """What the stats panel prints on frame i: {"near": [distance, shots, last shot]}."""
    drawn: list[str] = []
    draw = cv2.putText

    def spy(img, text, *args, **kwargs):
        drawn.append(text)
        return draw(img, text, *args, **kwargs)

    with patch.object(cv2, "putText", spy):
        ends = [len(drawn) for _ in render(blank(n=i + 1), analysis)]
    texts = drawn[ends[i - 1] if i else 0 : ends[i]]
    rows = texts[texts.index("Last shot") + 1 :]  # Near, 3 values, Far, 3 values
    return {rows[0].lower(): rows[1:4], rows[4].lower(): rows[5:8]}


def test_one_annotated_frame_per_input_frame_and_inputs_are_untouched():
    frames = blank()
    out = list(render(iter(frames), make_analysis()))

    assert len(out) == N
    assert all(f.shape == (H, W, 3) and f.dtype == np.uint8 for f in out)
    assert all((f == GRAY).all() for f in frames)
    assert all(changed(o, f).any() for o, f in zip(out, frames, strict=True))


@pytest.mark.parametrize("size", [(96, 72), (640, 480), (1280, 720), (300, 900)])
def test_panels_scale_to_any_frame_size(size: tuple[int, int]):
    w, h = size
    analysis = without_ball(without_players(make_analysis(w, h)))
    out = frame_at(analysis, 5, w, h)

    assert out.shape == (h, w, 3)
    # The court lines only reach 0.157w..0.843w, so the outer strips hold the panels alone.
    assert (out[: h // 4, round(0.9 * w) :] != GRAY).any()  # mini-court, top right
    assert (out[: h // 4, : round(0.1 * w)] != GRAY).any()  # stats, top left


def test_court_lines_are_projected_into_the_image():
    out = frame_at(without_ball(without_players(make_analysis())), 5)
    x, y = (round(v) for v in to_px(0.0, -6.4))  # the T on the near service line
    on_line = out[y - 3 : y + 4, x - 3 : x + 4]
    x, y = (round(v) for v in to_px(2.0, 3.0))  # inside the far service box
    in_box = out[y - 3 : y + 4, x - 3 : x + 4]

    assert (on_line != GRAY).any()
    assert (in_box == GRAY).all()


def test_each_player_gets_a_box_and_a_label_and_nothing_else_changes():
    analysis = make_analysis()
    i = 10
    diff = changed(frame_at(analysis, i), frame_at(without_boxes(analysis), i))

    allowed = np.zeros_like(diff)
    for track in analysis.players.values():
        x1, y1, x2, y2 = (round(v) for v in track.boxes_px[i])
        assert diff[y1 + 5 : y2 - 5, x1 - 1 : x1 + 2].any()  # left edge
        assert diff[y1 + 5 : y2 - 5, x2 - 1 : x2 + 2].any()  # right edge
        assert diff[y1 - 20 : y1, x1 : x1 + 90].any()  # label above the box
        assert not diff[y1 + 6 : y2 - 6, x1 + 4 : x2 - 4].any()  # inside stays clear
        allowed[max(y1 - 30, 0) : y2 + 3, x1 - 3 : x2 + 100] = True
    assert not (diff & ~allowed).any()


def without_boxes(analysis: Analysis) -> Analysis:
    return replace(
        analysis,
        players={
            side: replace(t, boxes_px=np.full_like(t.boxes_px, np.nan))
            for side, t in analysis.players.items()
        },
    )


def test_mini_court_follows_the_feet_and_only_the_mini_court():
    analysis = make_analysis()
    near = analysis.players[Side.NEAR]
    moved = replace(
        analysis,
        players={
            **analysis.players,
            Side.NEAR: replace(near, feet_m=near.feet_m + [1.0, 0.0]),
        },
    )
    diff = changed(frame_at(analysis, 10), frame_at(moved, 10))

    assert top_right(diff).any()
    assert not diff[:, : W // 2].any()
    assert not diff[H // 2 :].any()


def test_ball_in_the_air_is_not_plotted_on_the_mini_court_until_it_is_hit():
    analysis = make_analysis()
    i = 10
    with_ball, no_ball = frame_at(analysis, i), frame_at(without_ball(analysis), i)
    assert changed(with_ball, no_ball).any()  # the ball is drawn in the image
    assert not changed(top_right(with_ball), top_right(no_ball)).any()

    hit = replace(analysis, hits=[Hit(frame=i, hitter=Side.NEAR)])
    assert changed(top_right(frame_at(hit, i)), top_right(no_ball)).any()
    # the marker is short-lived: well after the hit the panel is back to normal
    late = i + 25
    assert not changed(
        top_right(frame_at(hit, late)), top_right(frame_at(analysis, late))
    ).any()


def test_ball_leaves_a_trail_that_fades_with_age():
    analysis = make_analysis()
    i = 25
    diff = np.abs(
        frame_at(analysis, i).astype(int)
        - frame_at(without_ball(analysis), i).astype(int)
    ).max(axis=2)

    def strength(frame: int) -> int:
        x = int(analysis.ball.centers_px[frame][0])
        return int(diff[BALL_ROW - 3 : BALL_ROW + 4, x - 3 : x + 4].max())

    assert strength(i) > 0
    assert strength(i - 8) > 0  # inside the trail
    assert strength(i - 8) < strength(i - 2)  # older is fainter
    assert strength(i - 20) == 0  # long gone


def test_all_unknown_tracks_and_no_shots_still_render():
    analysis = without_ball(without_players(make_analysis()))
    analysis = replace(analysis, hits=[Hit(frame=3, hitter=Side.FAR)])
    out = list(render(blank(), analysis))

    assert len(out) == N
    assert changed(top_left(out[-1]), top_left(blank(n=1)[0])).any()


def test_stats_panel_counts_only_shots_played_so_far():
    analysis = make_analysis()
    shot = Shot(Side.NEAR, start_frame=10, end_frame=20, distance_m=20.0, speed_kmh=110)
    shot_analysis = replace(analysis, shots=[shot])

    before = changed(
        top_left(frame_at(analysis, 5)), top_left(frame_at(shot_analysis, 5))
    )
    after = changed(
        top_left(frame_at(analysis, 12)), top_left(frame_at(shot_analysis, 12))
    )
    assert not before.any()
    assert after.any()

    # A shot with no measurable speed still counts: only the shot tally can differ.
    no_speed = replace(analysis, shots=[replace(shot, speed_kmh=float("nan"))])
    assert not changed(
        top_left(frame_at(analysis, 5)), top_left(frame_at(no_speed, 5))
    ).any()
    assert changed(
        top_left(frame_at(analysis, 12)), top_left(frame_at(no_speed, 12))
    ).any()


def test_stats_panel_accumulates_distance_as_players_move():
    analysis = make_analysis()
    start = top_left(frame_at(analysis, 0))
    assert changed(top_left(frame_at(analysis, N - 1)), start).any()
    # a player who never moves leaves the panel unchanged
    still = replace(
        analysis,
        players={
            side: replace(t, feet_m=np.tile(t.feet_m[0], (N, 1)))
            for side, t in analysis.players.items()
        },
    )
    assert not changed(
        top_left(frame_at(still, N - 1)), top_left(frame_at(still, 0))
    ).any()


def test_frames_beyond_the_analysis_are_still_annotated():
    analysis = make_analysis(n=10)
    out = list(render(blank(n=14), analysis))
    assert len(out) == 14
    assert changed(out[13], blank(n=1)[0]).any()


def test_the_stats_panel_shows_the_stats_of_the_frame_it_is_drawn_on():
    analysis = (
        make_analysis()
    )  # the near player walks 4 m in 39 steps, the far one stays
    shot = Shot(Side.NEAR, start_frame=10, end_frame=20, distance_m=20.0, speed_kmh=110)
    analysis = replace(analysis, shots=[shot])

    assert stats_panel(analysis, 9) == {
        "near": ["0.9 m", "0", "-"],
        "far": ["0.0 m", "0", "-"],
    }
    assert stats_panel(analysis, 10) == {
        "near": ["1.0 m", "1", "110 km/h"],
        "far": ["0.0 m", "0", "-"],
    }
    assert stats_panel(analysis, 11)["near"][0] == "1.1 m"
    assert stats_panel(analysis, 19)["near"][0] == "1.9 m"
    assert stats_panel(analysis, 20)["near"][0] == "2.1 m"


def test_the_distance_on_the_last_frame_is_the_distance_in_the_stats():
    # What the overlay adds up and what the stats report must be one number. This far
    # player stands and only the detector jitters, which a plain sum of steps would
    # show as metres; the near player walks, with one frame where his feet jump.
    n = 100
    analysis = make_analysis(n=n)
    rng = np.random.default_rng(0)
    still = np.array([2.0, 8.0]) + rng.normal(0.0, 0.03, (n, 2))
    walk = np.c_[np.linspace(-4.0, 4.0, n), np.full(n, -8.0)]
    walk[50] += [3.0, 0.0]
    feet = {Side.NEAR: walk, Side.FAR: still}
    players = {
        side: replace(analysis.players[side], feet_m=feet[side]) for side in feet
    }
    stats = {side: player_stats(side, players[side], [], [], FPS) for side in feet}
    analysis = replace(analysis, players=players, stats=stats)
    assert np.linalg.norm(np.diff(still, axis=0), axis=1).sum() > 2.0  # not vacuous
    assert stats[Side.NEAR].distance_m > 7.0

    shown = stats_panel(analysis, n - 1)

    for side in feet:
        assert shown[side.value][0] == f"{stats[side].distance_m:.1f} m"


def test_a_hit_is_marked_on_the_mini_court_where_the_hitter_stood():
    # The ball is in the air when it is hit, so where the image says it is, on the
    # ground, is somewhere else: it is the hitter's feet that belong to the court.
    analysis = without_boxes(make_analysis())
    near = analysis.players[Side.NEAR]
    nobody = replace(near, feet_m=np.full_like(near.feet_m, np.nan))
    analysis = replace(analysis, players={**analysis.players, Side.NEAR: nobody})
    i = 10
    hit = replace(analysis, hits=[Hit(frame=i, hitter=Side.FAR)])

    marker = changed(mini_court(frame_at(hit, i)), mini_court(frame_at(analysis, i)))
    dot = changed(
        mini_court(frame_at(analysis, i)),
        mini_court(frame_at(without_players(analysis), i)),
    )

    assert marker.any() and dot.any()
    np.testing.assert_allclose(centre(marker), centre(dot), atol=1.5)


def test_a_hit_by_a_player_who_is_not_seen_is_not_marked():
    analysis = replace(
        without_players(make_analysis()), hits=[Hit(frame=3, hitter=Side.FAR)]
    )
    without_hit = replace(analysis, hits=[])

    assert not changed(
        mini_court(frame_at(analysis, 3)), mini_court(frame_at(without_hit, 3))
    ).any()


@pytest.mark.parametrize("size", [(640, 480), (1280, 720)])
def test_the_mini_court_has_the_far_baseline_at_the_top_and_x_to_the_right(size):
    w, h = size
    analysis = without_ball(without_boxes(make_analysis(w, h)))
    spots = {Side.FAR: [3.0, 10.0], Side.NEAR: [-3.0, -10.0]}
    players = {
        side: replace(analysis.players[side], feet_m=np.tile(xy, (N, 1)))
        for side, xy in spots.items()
    }
    panel = mini_court(frame_at(replace(analysis, players=players), 5, w, h))

    lines = (panel >= 200).all(
        axis=2
    )  # the white court lines, the baselines on the outside
    rows = np.flatnonzero(lines.sum(axis=1) >= 10)
    cols = np.flatnonzero(lines.sum(axis=0) >= 10)
    top, bottom, left, right = rows.min(), rows.max(), cols.min(), cols.max()
    dots = {
        side: centre((panel == np.array(_COLOR[side])).all(axis=2)) for side in spots
    }

    assert top < dots[Side.FAR][1] < (top + bottom) / 2 < dots[Side.NEAR][1] < bottom
    assert left < dots[Side.NEAR][0] < (left + right) / 2 < dots[Side.FAR][0] < right
