"""The detection pass without real weights.

detect() runs on fake detectors (plain callables) over synthetic frames. The
ultralytics parsers run on real `Results` objects built by hand, and the court model
and `load_detectors` run on randomly initialised networks saved to a temp folder, so
nothing here downloads anything.
"""

from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torchvision import models, transforms
from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml

from tennisvision import detection
from tennisvision.court import KEYPOINTS_M
from tennisvision.detection import (
    BALL_WEIGHTS,
    COURT_CALIBRATION_FRAMES,
    COURT_WEIGHTS,
    PEOPLE_WEIGHTS,
    Detectors,
    balls_from_result,
    detect,
    load_court_model,
    load_detectors,
    moving_ball,
    people_from_result,
)
from tennisvision.domain import (
    BallDetection,
    CourtCalibration,
    PersonDetection,
    VideoMeta,
)

W, H = 1280, 720
META = VideoMeta(fps=25.0, width=W, height=H, frame_count=8)

# Court keypoints as a broadcast camera sees them: the four doubles corners map to a
# trapezoid with the far baseline at the top, the rest follow from the homography.
CAMERA = cv2.getPerspectiveTransform(
    KEYPOINTS_M[[0, 1, 2, 3]].astype(np.float32),
    np.float32([[430, 150], [850, 150], [200, 650], [1080, 650]]),
)
TRUE_KEYPOINTS = cv2.perspectiveTransform(
    KEYPOINTS_M.reshape(-1, 1, 2), CAMERA
).reshape(-1, 2)

SENTINEL = CourtCalibration(
    image_to_court=np.eye(3), keypoints_px=np.zeros((14, 2)), reprojection_error_px=0.0
)


class VideoFailure(ValueError):
    pass


def ball_at(index: int) -> np.ndarray:
    return np.array([40.0 + (20 * index) % 1200, 300.0])


def make_frames(count: int) -> Iterator[np.ndarray]:
    """Frames whose first pixel holds their index, so fakes can tell them apart, with a
    ball that moves across them."""
    for index in range(count):
        frame = np.zeros((H, W, 3), np.uint8)
        frame[0, 0] = index
        x, y = ball_at(index).astype(int)
        frame[y - 3 : y + 4, x - 3 : x + 4] = 255
        yield frame


def index_of(frame: np.ndarray) -> int:
    return int(frame[0, 0, 0])


class Calls:
    """Which frame indices each fake detector saw, in order."""

    def __init__(self) -> None:
        self.people: list[int] = []
        self.ball: list[int] = []
        self.court: list[int] = []


def fake_detectors(
    court_for: Callable[[int], np.ndarray] = lambda index: TRUE_KEYPOINTS,
) -> tuple[Detectors, Calls]:
    calls = Calls()

    def people(frame: np.ndarray) -> list[PersonDetection]:
        calls.people.append(index_of(frame))
        box = np.array([index_of(frame), 0.0, index_of(frame) + 10.0, 20.0])
        return [PersonDetection(box_px=box, confidence=0.9, track_id=index_of(frame))]

    def ball(frame: np.ndarray) -> list[BallDetection]:
        calls.ball.append(index_of(frame))
        if index_of(frame) % 2:
            return []
        return [BallDetection(center_px=ball_at(index_of(frame)), confidence=0.5)]

    def court(frame: np.ndarray) -> np.ndarray:
        calls.court.append(index_of(frame))
        return court_for(index_of(frame))

    return Detectors(people=people, ball=ball, court=court), calls


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Make detect() read `count` synthetic frames, whatever the path."""

    def serve_frames(count: int, meta: VideoMeta = META) -> None:
        monkeypatch.setattr(detection, "read_meta", lambda path: meta)
        monkeypatch.setattr(detection, "iter_frames", lambda path: make_frames(count))

    return serve_frames


@pytest.fixture
def fit_recorder(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """Replace fit_calibration with one that records its input and returns SENTINEL."""
    received: list[np.ndarray] = []

    def fit(keypoints_px: np.ndarray, image_size: tuple[int, int]) -> CourtCalibration:
        received.append(keypoints_px)
        return SENTINEL

    monkeypatch.setattr(detection, "fit_calibration", fit)
    return received


VIDEO = Path("point.mp4")


def test_one_entry_per_frame_aligned_with_the_video(serve, fit_recorder):
    serve(8)
    detectors, _ = fake_detectors()

    result = detect(VIDEO, detectors)

    assert len(result.people) == len(result.ball) == 8
    assert [frame_people[0].track_id for frame_people in result.people] == list(
        range(8)
    )
    assert [b is None for b in result.ball] == [False, True] * 4
    np.testing.assert_array_equal(result.ball[2].center_px, ball_at(2))


def test_court_runs_only_on_the_first_frames(serve, fit_recorder):
    serve(8)
    detectors, calls = fake_detectors()

    detect(VIDEO, detectors)

    assert calls.court == list(range(COURT_CALIBRATION_FRAMES))
    assert calls.people == calls.ball == list(range(8))


def test_calibration_is_fitted_on_the_per_keypoint_median(serve, fit_recorder):
    serve(8)
    # One frame in five is far off; the median of the x offsets [0, 1, 2, 3, 100] is 2.
    offsets = [0.0, 1.0, 100.0, 3.0, 2.0]
    detectors, _ = fake_detectors(lambda i: TRUE_KEYPOINTS + [offsets[i], 0.0])

    result = detect(VIDEO, detectors)

    [fitted] = fit_recorder
    np.testing.assert_allclose(fitted, TRUE_KEYPOINTS + [2.0, 0.0])
    assert result.calibration is SENTINEL


def test_a_keypoint_missing_in_one_frame_still_gets_a_value(serve, fit_recorder):
    serve(8)

    def court_for(index: int) -> np.ndarray:
        keypoints = TRUE_KEYPOINTS.copy()
        keypoints[7] = np.nan  # never found
        if index == 0:
            keypoints[3] = np.nan  # found in every frame but the first
        return keypoints

    detect(VIDEO, fake_detectors(court_for)[0])

    [fitted] = fit_recorder
    np.testing.assert_allclose(fitted[3], TRUE_KEYPOINTS[3])
    assert np.isnan(fitted[7]).all()


def test_calibration_is_told_the_frame_size(serve, monkeypatch):
    serve(8, VideoMeta(fps=25.0, width=1920, height=1080, frame_count=8))
    sizes = []

    def fit(keypoints_px: np.ndarray, image_size: tuple[int, int]) -> CourtCalibration:
        sizes.append(image_size)
        return SENTINEL

    monkeypatch.setattr(detection, "fit_calibration", fit)

    detect(VIDEO, fake_detectors()[0])

    assert sizes == [(1920, 1080)]


def test_one_gross_outlier_frame_does_not_move_the_real_calibration(serve):
    serve(8)
    offsets = [0.0, 0.0, 0.0, 0.0, 300.0]
    detectors, _ = fake_detectors(lambda i: TRUE_KEYPOINTS + [offsets[i], 0.0])

    result = detect(VIDEO, detectors)

    np.testing.assert_allclose(
        result.calibration.to_court(TRUE_KEYPOINTS), KEYPOINTS_M, atol=0.05
    )


def test_meta_is_the_one_read_from_the_video_with_the_real_frame_count(
    serve, fit_recorder
):
    wrong_count = VideoMeta(fps=29.97, width=W, height=H, frame_count=999)
    serve(7, wrong_count)

    result = detect(VIDEO, fake_detectors()[0])

    assert result.meta == VideoMeta(fps=29.97, width=W, height=H, frame_count=7)
    assert len(result.people) == len(result.ball) == 7


def test_video_shorter_than_the_calibration_window(serve, fit_recorder):
    serve(3)
    detectors, calls = fake_detectors()

    result = detect(VIDEO, detectors)

    assert calls.court == [0, 1, 2]
    assert len(fit_recorder) == 1
    assert len(result.people) == 3


def test_decoding_far_fewer_frames_than_the_container_claims_warns(
    serve, fit_recorder, caplog
):
    serve(50, VideoMeta(fps=25.0, width=W, height=H, frame_count=100))

    with caplog.at_level("WARNING", logger=detection.__name__):
        result = detect(VIDEO, fake_detectors()[0])

    assert len(result.people) == 50
    assert "50 of the 100 frames" in caplog.text


def test_a_slightly_off_container_frame_count_does_not_warn(
    serve, fit_recorder, caplog
):
    serve(92, VideoMeta(fps=25.0, width=W, height=H, frame_count=100))

    with caplog.at_level("WARNING", logger=detection.__name__):
        detect(VIDEO, fake_detectors()[0])

    assert caplog.records == []


def test_video_without_frames_is_an_error(serve, fit_recorder):
    serve(0)

    with pytest.raises(ValueError, match="no frames"):
        detect(VIDEO, fake_detectors()[0])


def test_a_court_that_cannot_be_fitted_fails_before_the_rest_of_the_video(
    serve, monkeypatch
):
    serve(50)

    def fit(keypoints_px: np.ndarray, image_size: tuple[int, int]) -> CourtCalibration:
        raise VideoFailure("no court")

    monkeypatch.setattr(detection, "fit_calibration", fit)
    detectors, calls = fake_detectors()

    with pytest.raises(VideoFailure):
        detect(VIDEO, detectors)

    assert max(calls.people) < COURT_CALIBRATION_FRAMES


def test_frames_are_pulled_one_at_a_time(monkeypatch, fit_recorder):
    pulled = 0

    def counting_frames(path: Path) -> Iterator[np.ndarray]:
        nonlocal pulled
        for frame in make_frames(20):
            pulled += 1
            yield frame

    monkeypatch.setattr(detection, "read_meta", lambda path: META)
    monkeypatch.setattr(detection, "iter_frames", counting_frames)
    detectors, calls = fake_detectors()

    def people(frame: np.ndarray) -> list[PersonDetection]:
        assert pulled == len(calls.people) + 1, (
            "frames were read ahead of the detectors"
        )
        calls.people.append(index_of(frame))
        return []

    detect(VIDEO, Detectors(people=people, ball=detectors.ball, court=detectors.court))

    assert len(calls.people) == 20


def test_tracking_does_not_leak_from_one_video_to_the_next(serve, fit_recorder):
    serve(4)
    seen_in_track = 0

    def people(frame: np.ndarray) -> list[PersonDetection]:
        nonlocal seen_in_track
        seen_in_track += 1
        return [
            PersonDetection(box_px=np.zeros(4), confidence=1.0, track_id=seen_in_track)
        ]

    def reset() -> None:
        nonlocal seen_in_track
        seen_in_track = 0

    base, _ = fake_detectors()
    detectors = Detectors(people, base.ball, base.court, reset_tracking=reset)

    first = detect(VIDEO, detectors)
    second = detect(VIDEO, detectors)

    ids = [[p[0].track_id for p in result.people] for result in (first, second)]
    assert ids == [[1, 2, 3, 4], [1, 2, 3, 4]]


# --- ultralytics results -> domain types ---------------------------------------------


def result_from_rows(rows: list[list[float]], columns: int) -> Results:
    data = torch.tensor(rows, dtype=torch.float32).reshape(-1, columns)
    return Results(
        np.zeros((H, W, 3), np.uint8), "frame.jpg", {0: "person"}, boxes=data
    )


def test_people_with_track_ids():
    # columns: x1, y1, x2, y2, track id, confidence, class
    result = result_from_rows(
        [[10, 20, 30, 80, 3, 0.9, 0], [100, 20, 120, 90, 7, 0.6, 0]], columns=7
    )

    people = people_from_result(result)

    assert [p.track_id for p in people] == [3, 7]
    assert [round(p.confidence, 2) for p in people] == [0.9, 0.6]
    np.testing.assert_allclose(people[1].box_px, [100, 20, 120, 90])
    np.testing.assert_allclose(people[0].foot_px, [20, 80])


def test_people_without_track_ids_are_kept_with_none():
    # The tracker confirms no track for some frames: boxes come back without ids.
    result = result_from_rows(
        [[10, 20, 30, 80, 0.9, 0], [100, 20, 120, 90, 0.6, 0]], columns=6
    )

    people = people_from_result(result)

    assert [p.track_id for p in people] == [None, None]
    assert len(people) == 2


def test_no_people():
    assert people_from_result(result_from_rows([], columns=6)) == []


def test_ball_candidates_are_box_centres_most_confident_first():
    result = result_from_rows(
        [
            [0, 0, 10, 10, 0.3, 0],
            [100, 200, 108, 212, 0.8, 0],
            [300, 300, 310, 310, 0.5, 0],
        ],
        columns=6,
    )

    balls = balls_from_result(result)

    np.testing.assert_allclose(balls[0].center_px, [104, 206])
    assert [b.confidence for b in balls] == pytest.approx([0.8, 0.5, 0.3])
    assert balls_from_result(result_from_rows([], columns=6)) == []


def test_a_court_mark_that_scores_higher_loses_to_the_ball_that_moves():
    greys = {i: frame[..., 0] for i, frame in enumerate(make_frames(5))}
    mark = BallDetection(center_px=np.array([600.0, 500.0]), confidence=0.9)
    ball = BallDetection(center_px=ball_at(2), confidence=0.3)

    assert moving_ball([mark, ball], greys, 2) is ball
    assert moving_ball([mark], greys, 2) is None


# --- court keypoint model ------------------------------------------------------------


def resnet_for_keypoints() -> torch.nn.Module:
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 28)
    return model


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every weights file load_detectors wants: random networks, tiny where possible."""
    directory = tmp_path_factory.mktemp("models")
    for name in (PEOPLE_WEIGHTS, BALL_WEIGHTS):
        YOLO("yolo11n.yaml").save(directory / name)
    torch.manual_seed(0)
    torch.save(resnet_for_keypoints().state_dict(), directory / COURT_WEIGHTS)
    return directory


def test_court_keypoints_are_scaled_from_the_model_space_to_the_frame(models_dir):
    court = load_court_model(models_dir / COURT_WEIGHTS)
    # Flat frames resize to the same 224x224 input whatever their size, so the model
    # output is the same and only the scaling back can differ.
    native = court(np.full((224, 224, 3), 90, np.uint8))
    wide = court(np.full((360, 640, 3), 90, np.uint8))

    assert native.shape == (14, 2)
    assert native.dtype == np.float64
    np.testing.assert_allclose(wide, native * [640 / 224, 360 / 224], rtol=1e-4)


def test_court_model_reproduces_the_v1_predictions(models_dir):
    weights = models_dir / COURT_WEIGHTS
    frame = np.random.default_rng(0).integers(0, 256, (180, 320, 3), dtype=np.uint8)

    # The 2024 CourtLineDetector.predict, written out.
    model = resnet_for_keypoints()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    with torch.no_grad():
        v1 = model(transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).unsqueeze(0))
    v1 = v1.squeeze().numpy()
    v1[::2] *= 320 / 224.0
    v1[1::2] *= 180 / 224.0

    np.testing.assert_allclose(
        load_court_model(weights)(frame).ravel(), v1, rtol=1e-4, atol=1e-3
    )


# --- load_detectors ------------------------------------------------------------------


def test_load_detectors_names_every_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_detectors(tmp_path)

    for name in (PEOPLE_WEIGHTS, BALL_WEIGHTS, COURT_WEIGHTS):
        assert name in str(error.value)


def test_load_detectors_does_not_name_files_that_exist(tmp_path):
    (tmp_path / BALL_WEIGHTS).write_bytes(b"")

    with pytest.raises(FileNotFoundError) as error:
        load_detectors(tmp_path)

    assert PEOPLE_WEIGHTS in str(error.value)
    assert COURT_WEIGHTS in str(error.value)
    assert BALL_WEIGHTS not in str(error.value)


def test_loaded_detectors_run_on_a_frame(models_dir):
    detectors = load_detectors(models_dir)
    frame = np.random.default_rng(1).integers(0, 256, (120, 160, 3), dtype=np.uint8)

    for _ in range(2):
        detectors.reset_tracking()
        people = detectors.people(frame)
        balls = detectors.ball(frame)
        assert all(isinstance(p, PersonDetection) for p in people)
        assert all(isinstance(b, BallDetection) for b in balls)
        assert detectors.court(frame).shape == (14, 2)


def test_people_tracking_keeps_low_confidence_boxes_for_the_tracker(
    models_dir, monkeypatch
):
    seen = {}

    def predict(self, source=None, stream=False, **kwargs):
        seen.update(kwargs)
        return [result_from_rows([], columns=6)]

    monkeypatch.setattr(YOLO, "predict", predict)
    people = load_detectors(models_dir).people

    people(np.zeros((H, W, 3), np.uint8))

    # BoT-SORT only gets to rescue a blurred or occluded player in its second stage,
    # which takes boxes scoring between track_low_thresh and track_high_thresh.
    tracker = YAML.load(check_yaml(seen["tracker"]))
    assert seen["conf"] <= tracker["track_low_thresh"]
    assert seen["classes"] == [0]


def test_detect_reads_a_real_video_file(tmp_path, fit_recorder):
    path = tmp_path / "point.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    for index in range(7):
        writer.write(np.full((48, 64, 3), 30 * index, np.uint8))
    writer.release()
    calls = Calls()

    def people(frame: np.ndarray) -> list[PersonDetection]:
        calls.people.append(frame.shape)
        return []

    def court(frame: np.ndarray) -> np.ndarray:
        calls.court.append(frame.shape)
        return TRUE_KEYPOINTS

    detectors = Detectors(people=people, ball=lambda frame: [], court=court)

    result = detect(path, detectors)

    assert len(result.people) == len(result.ball) == 7
    assert len(calls.court) == COURT_CALIBRATION_FRAMES
    assert (result.meta.width, result.meta.height) == (64, 48)
