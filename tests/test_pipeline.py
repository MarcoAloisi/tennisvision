"""End to end on a synthetic point whose true answers are known.

A fake camera films a court: the near player walks 4 m along the baseline, the far
player stands still, a line judge stands still behind the far baseline, and the ball
goes near -> far -> near with a bounce in each flight. The detectors are fakes that
return the ground truth, so this tests everything after the neural networks:
calibration, player choice, hit detection, shot speed, rendering and video output.
"""

import itertools
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennisvision import __main__ as cli
from tennisvision import court
from tennisvision.detection import Detectors
from tennisvision.domain import BallDetection, PersonDetection, Side
from tennisvision.pipeline import run
from tennisvision.video import read_meta

FPS = 25.0
W, H = 1280, 720
N = 100
HITS = (10, 45, 80)  # near hits at 10, far at 45, near at 80
# The rally goes on outside the clip: the ball arrives from the far player and
# leaves towards him, as in any real point, so every hit in the clip has ball
# motion on both sides of it.
CONTACTS = (-25, *HITS, 115)
BOUNCE_AT = 0.7  # fraction of each flight

# Camera: doubles corners of the court -> image pixels (far side at the top).
CAMERA = cv2.getPerspectiveTransform(
    court.KEYPOINTS_M[[0, 1, 2, 3]].astype(np.float32),
    np.array([[430, 150], [850, 150], [200, 650], [1080, 650]], dtype=np.float32),
)


def to_px(points_m: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(
        np.asarray(points_m, float).reshape(-1, 1, 2), CAMERA
    ).reshape(-1, 2)


def near_feet(i: int) -> np.ndarray:
    return np.array([-2.0 + 4.0 * i / (N - 1), -12.5])


FAR_FEET = np.array([0.5, 12.5])
JUDGE_FEET = np.array([-6.5, 13.0])


def box(feet_m: np.ndarray, height_px: float) -> np.ndarray:
    x, y = to_px(feet_m)[0]
    return np.array([x - height_px / 4, y - height_px, x + height_px / 4, y])


def player_height(feet_m: np.ndarray) -> float:
    return 120.0 if feet_m[1] < 0 else 60.0


def ball_px(i: int) -> np.ndarray:
    """Ball in the image: its ground track projected, lifted by its height."""
    for k, (start, end) in enumerate(itertools.pairwise(CONTACTS)):
        if start <= i <= end:
            t = (i - start) / (end - start)
            # Contacts alternate far, near, far, ...: even flights go far -> near.
            src, dst = (
                (FAR_FEET, near_feet(end))
                if k % 2 == 0
                else (near_feet(start), FAR_FEET)
            )
            ground = src + t * (dst - src)
            hand_src = 0.55 * player_height(src)
            hand_dst = 0.55 * player_height(dst)
            if t < BOUNCE_AT:
                lift = hand_src * (1 - t / BOUNCE_AT) + 90 * np.sin(
                    np.pi * t / BOUNCE_AT
                )
            else:
                u = (t - BOUNCE_AT) / (1 - BOUNCE_AT)
                lift = hand_dst * u + 40 * np.sin(np.pi * u)
            return to_px(ground)[0] - [0.0, lift]
    raise AssertionError(f"frame {i} outside the rally")


def people_at(i: int) -> list[PersonDetection]:
    return [
        PersonDetection(box(near_feet(i), player_height(near_feet(i))), 0.9, 1),
        PersonDetection(box(FAR_FEET, 60.0), 0.9, 2),
        PersonDetection(box(JUDGE_FEET, 55.0), 0.8, 3),
    ]


def draw_frame(i: int) -> np.ndarray:
    frame = np.full((H, W, 3), (60, 130, 60), np.uint8)
    kp = to_px(court.KEYPOINTS_M).astype(int)
    for a, b in court.LINES:
        cv2.line(frame, tuple(kp[a]), tuple(kp[b]), (255, 255, 255), 2)
    for person in people_at(i):
        x1, y1, x2, y2 = person.box_px.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 40, 200), -1)
    if not np.isnan(ball_px(i)).any():
        cv2.circle(frame, tuple(ball_px(i).astype(int)), 4, (0, 255, 255), -1)
    return frame


@pytest.fixture
def point_video(tmp_path: Path) -> Path:
    path = tmp_path / "point.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (W, H))
    for i in range(N):
        writer.write(draw_frame(i))
    writer.release()
    return path


def ground_truth_detectors() -> Detectors:
    frame_index = itertools.count()
    ball_index = itertools.count()

    def ball(_frame: np.ndarray) -> list[BallDetection]:
        center = ball_px(next(ball_index))
        return [] if np.isnan(center).any() else [BallDetection(center, 0.8)]

    return Detectors(
        people=lambda _frame: people_at(next(frame_index)),
        ball=ball,
        court=lambda _frame: to_px(court.KEYPOINTS_M),
    )


def test_synthetic_point_end_to_end(point_video: Path, tmp_path: Path):
    analysis, written = run(point_video, tmp_path / "out.mp4", ground_truth_detectors())

    assert written.exists()
    out_meta = read_meta(written)
    assert (out_meta.width, out_meta.height) == (W, H)
    assert out_meta.frame_count == N

    assert analysis.calibration.reprojection_error_px < 1.0
    np.testing.assert_allclose(
        analysis.players[Side.NEAR].feet_m[50], near_feet(50), atol=0.05
    )
    np.testing.assert_allclose(
        analysis.players[Side.FAR].feet_m[50], FAR_FEET, atol=0.05
    )

    assert [h.hitter for h in analysis.hits] == [Side.NEAR, Side.FAR, Side.NEAR]
    assert all(
        abs(h.frame - true) <= 2 for h, true in zip(analysis.hits, HITS, strict=True)
    )

    first = analysis.shots[0]
    true_distance = np.linalg.norm(FAR_FEET - near_feet(HITS[0]))
    true_speed = true_distance / ((HITS[1] - HITS[0]) / FPS) * 3.6
    assert first.hitter is Side.NEAR
    assert first.speed_kmh == pytest.approx(true_speed, rel=0.1)

    assert analysis.stats[Side.NEAR].distance_m == pytest.approx(4.0, abs=0.5)
    assert analysis.stats[Side.FAR].distance_m < 0.5


def test_command_line_writes_the_video_and_prints_the_stats(
    point_video: Path, tmp_path: Path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "load_detectors", lambda models: ground_truth_detectors())

    cli.main([str(point_video), "-o", str(tmp_path / "out")])

    out = capsys.readouterr().out
    written = Path(out.splitlines()[0].removeprefix("Annotated video: "))
    assert written.stem == "out"
    assert written.exists()
    assert "near" in out
    assert "far" in out


def test_command_line_reports_a_missing_video_without_a_traceback(
    tmp_path: Path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "load_detectors", lambda models: ground_truth_detectors())

    with pytest.raises(SystemExit) as exited:
        cli.main([str(tmp_path / "missing.mp4")])

    assert exited.value.code == 1
    assert "video not found" in capsys.readouterr().err
