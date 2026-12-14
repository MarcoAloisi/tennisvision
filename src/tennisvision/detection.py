"""The detection pass: run the three vision models over a video in one streaming pass.

Each model is wrapped as a plain function from a BGR frame to a domain type, so the
rest of the pipeline never sees ultralytics or torch, and tests can swap in fakes.
"""

import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import models, transforms
from ultralytics import YOLO
from ultralytics.engine.results import Results

from tennisvision.calibration import fit_calibration
from tennisvision.court import KEYPOINTS_M
from tennisvision.court_lines import snap_to_lines
from tennisvision.domain import (
    BallDetection,
    CourtCalibration,
    Detections,
    FloatArray,
    PersonDetection,
)
from tennisvision.video import VideoError, iter_frames, read_meta

logger = logging.getLogger(__name__)

Frame = np.ndarray  # BGR, as OpenCV reads it

# File names load_detectors looks for. People and court are the v1 weights. The ball is
# YOLO26x retrained at 1280 px (training/colab/train.ipynb, job ball_v2_1280): the v1
# recipe at 640 px left 43% of the balls without a stride-8 anchor and never learnt, and
# the motion thresholds below were tuned with this model.
PEOPLE_WEIGHTS = "yolo11x.pt"
BALL_WEIGHTS = "ball_v2_1280.pt"
COURT_WEIGHTS = "keypoints_model_v5.pth"

PERSON_CLASS = 0  # "person" in COCO, which yolo11x was trained on
# No `conf` is passed to track(): ultralytics then uses 0.1, not the 0.25 of predict(),
# so BoT-SORT also receives the low-confidence boxes of blurred or occluded players for
# its second association stage (track_low_thresh 0.1 in botsort.yaml). That is what v1
# ran with. A conf of 0.25 starves that stage, tracks break and ids switch.
# ultralytics changed its default tracker between releases (the 8.4 default uses ReID
# features and a stricter new-track threshold); v1's tracks came from BoT-SORT.
PEOPLE_TRACKER = "botsort.yaml"
# Ball candidates must also move. The single-frame ball model fires on court marks and
# specks on the court that score like a ball but stay put; a ball differs from the frames
# MOTION_GAP before and after it. Both thresholds were chosen together on half of the
# evaluation clips and measured on the other half (eval/ball.py): F1 0.81 -> 0.92.
BALL_MIN_CONFIDENCE = 0.12
BALL_MIN_MOTION = 25  # grey levels, max over the patch around the candidate
MOTION_GAP = 2  # frames: 80 ms at 25 fps

COURT_MODEL_SIZE = 224  # input side the keypoint model was trained at
# The camera is static within a point, so the court is found once, from the median of
# the first few frames, which absorbs a single bad prediction.
COURT_CALIBRATION_FRAMES = 5
# The container's frame count is an estimate, but decoding far fewer frames than it
# claims means the file broke part-way through.
MIN_DECODED_FRACTION = 0.9

PeopleDetector = Callable[[Frame], list[PersonDetection]]
BallDetector = Callable[
    [Frame], list[BallDetection]
]  # candidates, most confident first
CourtDetector = Callable[[Frame], FloatArray]  # (14, 2) pixels, court.KEYPOINTS_M order


def _no_reset() -> None:
    pass


@dataclass(frozen=True)
class Detectors:
    people: PeopleDetector  # may keep tracker state across frames
    ball: BallDetector
    court: CourtDetector
    # Forget tracker state. detect() calls it before each video, so a Detectors
    # object loaded once can serve many videos without leaking tracks between them.
    reset_tracking: Callable[[], None] = _no_reset


def people_from_result(result: Results) -> list[PersonDetection]:
    """Person boxes from one ultralytics tracking result, with their track ids."""
    if result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.cpu().numpy()
    # boxes.id is None when the tracker confirmed no track this frame.
    track_ids = (
        [None] * len(boxes) if boxes.id is None else boxes.id.astype(int).tolist()
    )
    return [
        PersonDetection(
            box_px=box.astype(np.float64), confidence=float(conf), track_id=track_id
        )
        for box, conf, track_id in zip(boxes.xyxy, boxes.conf, track_ids, strict=True)
    ]


def balls_from_result(result: Results) -> list[BallDetection]:
    """Ball candidates from one ultralytics result, most confident first."""
    if result.boxes is None:
        return []
    boxes = result.boxes.cpu().numpy()
    order = np.argsort(-boxes.conf, kind="stable")
    return [
        BallDetection(
            center_px=np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float64),
            confidence=float(conf),
        )
        for (x1, y1, x2, y2), conf in zip(
            boxes.xyxy[order], boxes.conf[order], strict=True
        )
    ]


def grey(frame: Frame) -> np.ndarray:
    # The blur keeps compression noise from counting as motion.
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)


def motion(
    greys: dict[int, np.ndarray], t: int, center_px: FloatArray, radius: int = 8
) -> float:
    """How much the patch around `center_px` changed at frame t against BOTH frames
    MOTION_GAP away: before and after, or both after at the start of the video and both
    before at its end. A moving ball differs from both; a court mark from neither."""
    g = MOTION_GAP
    if t - g in greys and t + g in greys:
        a, b = t - g, t + g
    elif t - g not in greys:
        a, b = t + g, t + 2 * g
    else:
        a, b = t - g, t - 2 * g
    if a not in greys or b not in greys:
        return np.inf  # a video too short to tell: keep the candidate
    height, width = greys[t].shape
    x, y = int(center_px[0]), int(center_px[1])
    rows = slice(max(y - radius, 0), min(y + radius + 1, height))
    cols = slice(max(x - radius, 0), min(x + radius + 1, width))
    now, before, after = (greys[i][rows, cols].astype(np.int16) for i in (t, a, b))
    return float(np.max(np.minimum(np.abs(now - before), np.abs(now - after))))


def moving_ball(
    candidates: list[BallDetection], greys: dict[int, np.ndarray], t: int
) -> BallDetection | None:
    """The most confident candidate that moves."""
    return next(
        (c for c in candidates if motion(greys, t, c.center_px) >= BALL_MIN_MOTION),
        None,
    )


def load_court_model(weights: Path) -> CourtDetector:
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(KEYPOINTS_M) * 2)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    # The same transforms as training (training/court.py).
    preprocess = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((COURT_MODEL_SIZE, COURT_MODEL_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def court(frame: Frame) -> FloatArray:
        height, width = frame.shape[:2]
        batch = preprocess(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        with torch.inference_mode():
            output = model(batch)
        # x, y pairs in the model's input space; scale them back to the frame.
        keypoints = output.reshape(len(KEYPOINTS_M), 2).numpy().astype(np.float64)
        return keypoints * [width / COURT_MODEL_SIZE, height / COURT_MODEL_SIZE]

    return court


def snapped(court: CourtDetector) -> CourtDetector:
    """The court detector with each keypoint snapped to its painted lines.

    On our clips this takes the 2024 model's median error from 7 px to the labels'
    precision (eval/court.py). A keypoint whose lines are hidden keeps the model's guess.
    """

    def snapped_court(frame: Frame) -> FloatArray:
        guess = court(frame)
        exact = snap_to_lines(frame, guess)
        return np.where(np.isfinite(exact), exact, guess)

    return snapped_court


def load_detectors(models_dir: Path) -> Detectors:
    """The three models from models_dir; FileNotFoundError names any weights missing."""
    names = (PEOPLE_WEIGHTS, BALL_WEIGHTS, COURT_WEIGHTS)
    missing = [name for name in names if not (models_dir / name).is_file()]
    if missing:
        # Checked up front: ultralytics would try to download a missing yolo11x.pt,
        # and the container has a read-only filesystem and may have no network.
        raise FileNotFoundError(
            f"missing model weights in {models_dir}: {', '.join(missing)}"
        )

    people_model = YOLO(str(models_dir / PEOPLE_WEIGHTS))
    ball_model = YOLO(str(models_dir / BALL_WEIGHTS))

    def people(frame: Frame) -> list[PersonDetection]:
        [result] = people_model.track(
            frame,
            persist=True,
            classes=[PERSON_CLASS],
            tracker=PEOPLE_TRACKER,
            verbose=False,
        )
        return people_from_result(result)

    def ball(frame: Frame) -> list[BallDetection]:
        # predict, not track: a tracker adds nothing for one tiny fast object.
        [result] = ball_model.predict(frame, conf=BALL_MIN_CONFIDENCE, verbose=False)
        assert isinstance(result, Results)  # predict() yields tensors only with embed=
        return balls_from_result(result)

    def reset_tracking() -> None:
        # The next track() call builds a fresh predictor and fresh trackers.
        people_model.predictor = None

    return Detectors(
        people=people,
        ball=ball,
        court=snapped(load_court_model(models_dir / COURT_WEIGHTS)),
        reset_tracking=reset_tracking,
    )


def _calibrate(
    samples: list[FloatArray], image_size: tuple[int, int]
) -> CourtCalibration:
    with warnings.catch_warnings():
        # A keypoint missing in every sample stays NaN for fit_calibration to handle.
        warnings.simplefilter("ignore", RuntimeWarning)
        keypoints = np.nanmedian(np.stack(samples), axis=0)
    return fit_calibration(keypoints, image_size)


def detect(video_path: Path, detectors: Detectors) -> Detections:
    """Run every detector over the video, one frame at a time.

    The returned lists have one entry per frame actually decoded. The container's
    frame count is only an estimate, so the meta is corrected to match.
    """
    meta = read_meta(video_path)
    image_size = (meta.width, meta.height)
    detectors.reset_tracking()

    people: list[list[PersonDetection]] = []
    ball: list[BallDetection | None] = []
    court_samples: list[FloatArray] = []
    calibration: CourtCalibration | None = None
    # The ball of frame t is chosen once the frames motion() compares it with are read,
    # so candidates wait a few frames; only a sliding window of grey frames is kept.
    greys: dict[int, np.ndarray] = {}
    candidates: dict[int, list[BallDetection]] = {}
    g = MOTION_GAP

    for i, frame in enumerate(iter_frames(video_path)):
        if calibration is None:
            court_samples.append(detectors.court(frame))
            if len(court_samples) == COURT_CALIBRATION_FRAMES:
                # Fail now, not after minutes of player detection on a video with no court.
                calibration = _calibrate(court_samples, image_size)
        people.append(detectors.people(frame))
        greys[i] = grey(frame)
        candidates[i] = detectors.ball(frame)
        ball.append(None)
        for t in [t for t in candidates if i >= t + 2 * g or (t >= g and i >= t + g)]:
            ball[t] = moving_ball(candidates.pop(t), greys, t)
        greys.pop(i - 3 * g, None)
    for t, waiting in candidates.items():  # the last frames: compared with earlier ones
        ball[t] = moving_ball(waiting, greys, t)

    if not people:
        raise VideoError(f"no frames could be read from {video_path}")
    if calibration is None:  # the video is shorter than COURT_CALIBRATION_FRAMES
        calibration = _calibrate(court_samples, image_size)

    if len(people) < MIN_DECODED_FRACTION * meta.frame_count:
        # A decode error mid-file ends the stream early; the rest of the video is lost.
        logger.warning(
            "decoded %d of the %d frames %s reports; the analysis covers only those",
            len(people),
            meta.frame_count,
            video_path,
        )

    return Detections(
        meta=replace(meta, frame_count=len(people)),
        calibration=calibration,
        people=people,
        ball=ball,
    )
