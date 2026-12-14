"""Ball detection evaluated on our own broadcast clips.

    uv run python eval/ball.py label                 # click the ball in sampled frames
    uv run python eval/ball.py score v1=PATH v2=PATH # precision/recall/F1 per model and post-filter

Labels go to data/labels/ball.csv (local only: the clips are copyrighted).
`score` runs the model the way the pipeline does: its confidence threshold and its
pick of the most confident box per frame.
"""

import argparse
import csv
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from tennisvision.detection import BALL_MIN_CONFIDENCE
from tennisvision.video import iter_frames

CLIPS = Path("data/clips/points")
LABELS = Path("data/labels/ball.csv")
STRIDE = 10  # every 10th frame at 25 fps = 2.5 Hz, ~600 frames over the 22 clips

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


GAP = 2  # three-frame difference against t-2 and t+2 (80 ms at 25 fps)
Candidate = tuple[float, float, float, float]  # x, y, score, motion


def motion(
    gray: dict[int, np.ndarray], t: int, x: float, y: float, r: int = 8
) -> float:
    """How much the patch around (x, y) changed at t against BOTH neighbours. A moving
    ball differs from both; a court mark differs from neither."""
    a, b = (
        (t - GAP, t + GAP)
        if t - GAP in gray and t + GAP in gray
        else ((t + GAP, t + 2 * GAP) if t - GAP not in gray else (t - GAP, t - 2 * GAP))
    )
    h, w = gray[t].shape
    x0, x1 = max(int(x) - r, 0), min(int(x) + r + 1, w)
    y0, y1 = max(int(y) - r, 0), min(int(y) + r + 1, h)
    c, pa, pb = (gray[i][y0:y1, x0:x1].astype(np.int16) for i in (t, a, b))
    return float(np.max(np.minimum(np.abs(c - pa), np.abs(c - pb))))


def yolo_candidates(weights: Path, labels: dict[tuple[str, int], Label]) -> dict:
    """Every box the model gives at conf >= 0.01, with its motion score."""
    from ultralytics import YOLO  # slow import, only needed here

    model = YOLO(str(weights))
    out: dict[tuple[str, int], list[Candidate]] = {}
    for clip_name in sorted({c for c, _ in labels}):
        wanted = {i for c, i in labels if c == clip_name}
        near = {i + d for i in wanted for d in range(-2 * GAP, 2 * GAP + 1)}
        gray, color = {}, {}
        for i, frame in enumerate(iter_frames(CLIPS / clip_name)):
            if i in near:
                gray[i] = cv2.GaussianBlur(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0
                )
            if i in wanted:
                color[i] = frame
        for t, frame in color.items():
            [result] = model.predict(frame, conf=0.01, verbose=False)
            boxes = result.boxes.cpu().numpy()
            out[(clip_name, t)] = [
                (cx, cy, float(conf), motion(gray, t, cx, cy))
                for (cx, cy), conf in zip(boxes.xywh[:, :2].tolist(), boxes.conf)
            ]
    return out


def load_candidates(spec: str, labels: dict[tuple[str, int], Label]) -> dict:
    """name=weights.pt runs YOLO once and caches; name=file.json reads a cache."""
    name, path = spec.split("=", 1)
    cache = (
        Path(path) if path.endswith(".json") else LABELS.parent / f"cand_{name}.json"
    )
    if not cache.exists():
        cands = yolo_candidates(Path(path), labels)
        cache.write_text(json.dumps({f"{c}|{i}": v for (c, i), v in cands.items()}))
    raw = json.loads(cache.read_text())
    return {(k.split("|")[0], int(k.split("|")[1])): v for k, v in raw.items()}


def pick(cands: list[Candidate], min_score: float, min_motion: float) -> Label:
    kept = [c for c in cands if c[2] >= min_score and c[3] >= min_motion]
    return max(kept, key=lambda c: c[2])[:2] if kept else None


def f1(
    labels: dict, preds: dict, keys: list, tol: float = 10
) -> tuple[float, float, float]:
    tp, fp, fn = np.sum([match(labels[k], preds[k], tol) for k in keys], axis=0)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


SCORES = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MOTIONS = [0, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50]


def score(models: list[str]) -> None:
    """Thresholds are chosen on odd-numbered clips (tune) and reported on even ones
    (test), so the reported number is not fitted to the frames it is measured on."""
    labels = read_labels(LABELS)
    tune = [k for k in labels if int(k[0][6:8]) % 2]
    test = [k for k in labels if not int(k[0][6:8]) % 2]
    print(f"tune {len(tune)} frames, test {len(test)} frames (tolerance 10 px)\n")
    print("model  variant          min_score  min_motion  precision  recall  f1")
    for spec in models:
        name = spec.split("=", 1)[0]
        cands = load_candidates(spec, labels)
        # Score scales differ (YOLO confidence vs WASB blob mass): search quantiles too.
        all_scores = [c[2] for cs in cands.values() for c in cs]
        scores = sorted(
            set(SCORES) | set(np.quantile(all_scores, np.linspace(0, 0.95, 20)))
        )
        # YOLO confidences live in [0, 1]; WASB blob mass does not, and has no default cut.
        base = BALL_MIN_CONFIDENCE if max(all_scores) <= 1 else 0.0

        def best(scores, motions):
            grid = [(s, m) for s in scores for m in motions]
            return max(
                grid,
                key=lambda sm: f1(labels, {k: pick(cands[k], *sm) for k in tune}, tune)[
                    2
                ],
            )

        variants = {
            "baseline": (base, 0),
            "1 threshold": best(scores, [0]),
            "2 motion": best([base], MOTIONS),
            "1+2": best(scores, MOTIONS),
        }
        for variant, (s, m) in variants.items():
            p, r, f = f1(labels, {k: pick(cands[k], s, m) for k in test}, test)
            print(
                f"{name:6} {variant:15} {s:10.2f}  {m:10}  {p:9.3f}  {r:6.3f}  {f:.3f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("label").add_argument("--stride", type=int, default=STRIDE)
    sub.add_parser("score").add_argument(
        "models", nargs="+", help="name=weights.pt or name=candidates.json"
    )
    args = parser.parse_args()
    label(args.stride) if args.cmd == "label" else score(args.models)
