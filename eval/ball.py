"""Ball detection evaluated on our own broadcast clips.

    uv run python eval/ball.py label                 # click the ball in sampled frames
    uv run python eval/ball.py score v1=PATH v2=PATH # precision/recall/F1 per model

Labels go to data/labels/ball.csv (local only: the clips are copyrighted).
`score` runs the model the way the pipeline does: its confidence threshold and its
pick of the most confident box per frame.
"""

import argparse
import csv
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from tennisvision.detection import BALL_MIN_CONFIDENCE, ball_from_result
from tennisvision.video import iter_frames

CLIPS = Path("data/clips/points")
LABELS = Path("data/labels/ball.csv")
STRIDE = 10  # every 10th frame at 25 fps = 2.5 Hz, ~600 frames over the 22 clips
TOLERANCES_PX = (5, 10, 20)  # 1080p frames; the ball is ~10-20 px wide

Label = tuple[float, float] | None  # ball centre, or None when not visible


def sampled_frames(clip: Path, stride: int) -> Iterator[tuple[int, np.ndarray]]:
    # Sequential decoding, not seeking: seek is not frame-exact on every codec, and
    # labelling and scoring must see the same frame for the same index.
    for i, frame in enumerate(iter_frames(clip)):
        if i % stride == 0:
            yield i, frame


def read_labels(path: Path) -> dict[tuple[str, int], Label]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {
            (r["clip"], int(r["frame"])): (float(r["x"]), float(r["y"]))
            if r["x"]
            else None
            for r in csv.DictReader(f)
        }


def write_labels(path: Path, labels: dict[tuple[str, int], Label]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "frame", "x", "y"])
        for (clip, frame), xy in sorted(labels.items()):
            w.writerow(
                [clip, frame, *(f"{v:.1f}" for v in xy)]
                if xy
                else [clip, frame, "", ""]
            )


def label(stride: int) -> None:
    labels = read_labels(LABELS)
    click: list[tuple[float, float]] = []
    cv2.namedWindow("ball", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(
        "ball",
        lambda ev, x, y, *_: (
            click.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None
        ),
    )
    print("click = ball | space = not visible | u = undo last | q = save and quit")
    history: list[tuple[str, int]] = []
    for clip in sorted(CLIPS.glob("*.mp4")):
        frames = [
            (i, f)
            for i, f in sampled_frames(clip, stride)
            if (clip.name, i) not in labels
        ]
        k = 0
        while k < len(frames):
            i, frame = frames[k]
            cv2.imshow("ball", frame)
            cv2.setWindowTitle(
                "ball", f"{clip.name} frame {i}  ({len(labels)} labelled)"
            )
            click.clear()
            key = -1
            while not click and key not in (ord(" "), ord("u"), ord("q")):
                key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                write_labels(LABELS, labels)
                return
            if key == ord("u"):
                if history:
                    labels.pop(history.pop())
                    k = max(k - 1, 0)
                continue
            labels[(clip.name, i)] = click[0] if click else None
            history.append((clip.name, i))
            write_labels(LABELS, labels)
            k += 1
    cv2.destroyAllWindows()
    print(f"done: {len(labels)} frames in {LABELS}")


def match(gt: Label, pred: Label, tol: float) -> tuple[int, int, int]:
    """(tp, fp, fn) for one frame. A detection too far from the ball is both an FP and
    an FN, as in the TrackNet evaluation."""
    if pred is None:
        return (0, 0, 1) if gt else (0, 0, 0)
    if gt is None:
        return (0, 1, 0)
    near = np.hypot(pred[0] - gt[0], pred[1] - gt[1]) <= tol
    return (1, 0, 0) if near else (0, 1, 1)


assert match(None, None, 5) == (0, 0, 0)
assert match((10, 10), None, 5) == (0, 0, 1)
assert match(None, (10, 10), 5) == (0, 1, 0)
assert match((10, 10), (13, 14), 5) == (1, 0, 0)  # 5 px away: inside
assert match((10, 10), (20, 10), 5) == (0, 1, 1)


def predict(weights: Path, labels: dict[tuple[str, int], Label]) -> tuple[dict, float]:
    from ultralytics import YOLO  # slow import, only needed here

    model = YOLO(str(weights))
    preds: dict[tuple[str, int], Label] = {}
    elapsed = 0.0
    for clip_name in sorted({c for c, _ in labels}):
        wanted = {i for c, i in labels if c == clip_name}
        for i, frame in sampled_frames(CLIPS / clip_name, 1):
            if i not in wanted:
                continue
            t = time.perf_counter()
            [result] = model.predict(frame, conf=BALL_MIN_CONFIDENCE, verbose=False)
            elapsed += time.perf_counter() - t
            ball = ball_from_result(result)
            preds[(clip_name, i)] = tuple(ball.center_px) if ball else None
    return preds, 1000 * elapsed / max(len(preds), 1)


def score(models: list[str]) -> None:
    labels = read_labels(LABELS)
    visible = sum(xy is not None for xy in labels.values())
    print(f"{len(labels)} frames, ball visible in {visible}\n")
    print("model  tol_px  precision  recall  f1     ms/frame")
    for spec in models:
        name, weights = spec.split("=", 1)
        preds, ms = predict(Path(weights), labels)
        for tol in TOLERANCES_PX:
            tp, fp, fn = np.sum(
                [match(labels[k], preds[k], tol) for k in labels], axis=0
            )
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-9)
            print(f"{name:6} {tol:6}  {p:9.3f}  {r:6.3f}  {f1:.3f}  {ms:8.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("label").add_argument("--stride", type=int, default=STRIDE)
    sub.add_parser("score").add_argument(
        "models", nargs="+", help="name=path/to/best.pt"
    )
    args = parser.parse_args()
    label(args.stride) if args.cmd == "label" else score(args.models)
