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
from tennisvision.domain import (
    BallDetection,
    CourtCalibration,
    Detections,
    FloatArray,
    PersonDetection,
)
from tennisvision.video import iter_frames, read_meta

logger = logging.getLogger(__name__)

Frame = np.ndarray  # BGR, as OpenCV reads it

# File names of the v1 weights; load_detectors looks for exactly these.
PEOPLE_WEIGHTS = "yolo11x.pt"
BALL_WEIGHTS = "yolo11v2_best.pt"
COURT_WEIGHTS = "keypoints_model_v5.pth"

PERSON_CLASS = 0  # "person" in COCO, which yolo11x was trained on
# No `conf` is passed to track(): ultralytics then uses 0.1, not the 0.25 of predict(),
# so BoT-SORT also receives the low-confidence boxes of blurred or occluded players for
# its second association stage (track_low_thresh 0.1 in botsort.yaml). That is what v1
# ran with. A conf of 0.25 starves that stage, tracks break and ids switch.
# ultralytics changed its default tracker between releases (the 8.4 default uses ReID
# features and a stricter new-track threshold); v1's tracks came from BoT-SORT.
PEOPLE_TRACKER = "botsort.yaml"
BALL_MIN_CONFIDENCE = 0.15  # v1 value: the ball is a few pixels wide and scores low

COURT_MODEL_SIZE = 224  # input side the keypoint model was trained at
# The camera is static within a point, so the court is found once, from the median of
# the first few frames, which absorbs a single bad prediction.
COURT_CALIBRATION_FRAMES = 5
# The container's frame count is an estimate, but decoding far fewer frames than it
# claims means the file broke part-way through.
MIN_DECODED_FRACTION = 0.9

PeopleDetector = Callable[[Frame], list[PersonDetection]]
BallDetector = Callable[[Frame], BallDetection | None]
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
    boxes = result.boxes.cpu().numpy()
    if len(boxes) == 0:
        return []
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


def ball_from_result(result: Results) -> BallDetection | None:
    boxes = result.boxes.cpu().numpy()
    if len(boxes) == 0:
        return None
    best = int(boxes.conf.argmax())
    x1, y1, x2, y2 = boxes.xyxy[best]
    return BallDetection(
        center_px=np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float64),
        confidence=float(boxes.conf[best]),
    )


def load_court_model(weights: Path) -> CourtDetector:
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(KEYPOINTS_M) * 2)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()

    # The same transforms as training (app/training/tcourt_training.ipynb).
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


def load_detectors(models_dir: Path) -> Detectors:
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

    def ball(frame: Frame) -> BallDetection | None:
        # predict, not track: a tracker adds nothing for one tiny fast object.
        [result] = ball_model.predict(frame, conf=BALL_MIN_CONFIDENCE, verbose=False)
        return ball_from_result(result)

    def reset_tracking() -> None:
        # The next track() call builds a fresh predictor and fresh trackers.
        people_model.predictor = None

    return Detectors(
        people=people,
        ball=ball,
        court=load_court_model(models_dir / COURT_WEIGHTS),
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

    for frame in iter_frames(video_path):
        if calibration is None:
            court_samples.append(detectors.court(frame))
            if len(court_samples) == COURT_CALIBRATION_FRAMES:
                # Fail now, not after minutes of player detection on a video with no court.
                calibration = _calibrate(court_samples, image_size)
        people.append(detectors.people(frame))
        ball.append(detectors.ball(frame))

    if not people:
        raise ValueError(f"no frames could be read from {video_path}")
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
