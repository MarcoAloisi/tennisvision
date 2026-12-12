from dataclasses import replace

import numpy as np
import pytest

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
from tennisvision.render import render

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
