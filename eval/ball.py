"""Ball detection evaluated on our own broadcast clips.

    uv run python eval/ball.py label                 # click the ball in sampled frames
    uv run python eval/ball.py score v1=PATH v2=PATH # precision/recall/F1 per model and post-filter

Labels go to data/labels/ball.csv (local only: the clips are copyrighted).
`score` runs the model the way the pipeline does: its confidence threshold and its
pick of the most confident box per frame.
"""

import argparse
import csv
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from ultralytics.engine.results import Results

from tennisvision.detection import BALL_MIN_CONFIDENCE, MOTION_GAP, grey, motion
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


Candidate = tuple[float, float, float, float]  # x, y, score, motion


def yolo_candidates(weights: Path, labels: dict[tuple[str, int], Label]) -> dict:
    """Every box the model gives at conf >= 0.01, with its motion score."""
    from ultralytics import YOLO  # slow import, only needed here

    model = YOLO(str(weights))
    out: dict[tuple[str, int], list[Candidate]] = {}
    for clip_name in sorted({c for c, _ in labels}):
        wanted = {i for c, i in labels if c == clip_name}
        near = {
            i + d for i in wanted for d in range(-2 * MOTION_GAP, 2 * MOTION_GAP + 1)
        }
        gray, color = {}, {}
        for i, frame in enumerate(iter_frames(CLIPS / clip_name)):
            if i in near:
                gray[i] = grey(frame)
            if i in wanted:
                color[i] = frame
        for t, frame in color.items():
            [result] = model.predict(frame, conf=0.01, verbose=False)
            assert isinstance(result, Results)
            assert result.boxes is not None
            boxes = result.boxes.cpu().numpy()
            out[(clip_name, t)] = [
                (cx, cy, float(conf), motion(gray, t, np.array((cx, cy))))
                for (cx, cy), conf in zip(
                    boxes.xywh[:, :2].tolist(), boxes.conf, strict=True
                )
            ]
    return out


def load_candidates(spec: str, labels: dict[tuple[str, int], Label]) -> dict:
    """name=weights.pt runs YOLO once and caches; name=file.json reads a cache. The
    cache is keyed by the weights' content, so new weights under an old name rerun."""
    name, path = spec.split("=", 1)
    if path.endswith(".json"):
        cache = Path(path)
    else:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
        cache = LABELS.parent / f"cand_{name}_{digest}.json"
    if not cache.exists():
        cands = yolo_candidates(Path(path), labels)
        cache.write_text(json.dumps({f"{c}|{i}": v for (c, i), v in cands.items()}))
    raw = json.loads(cache.read_text())
    return {(k.split("|")[0], int(k.split("|")[1])): v for k, v in raw.items()}


def pick(cands: list[Candidate], min_score: float, min_motion: float) -> Label:
    kept = [c for c in cands if c[2] >= min_score and c[3] >= min_motion]
    return max(kept, key=lambda c: c[2])[:2] if kept else None


def counts(labels: dict, preds: dict, keys: list, tol: float = 10) -> np.ndarray:
    """(tp, fp, fn) summed over the frames in keys."""
    return np.sum([match(labels[k], preds[k], tol) for k in keys], axis=0)


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def f1(
    labels: dict, preds: dict, keys: list, tol: float = 10
) -> tuple[float, float, float]:
    return prf(*counts(labels, preds, keys, tol))


def clip_bootstrap(groups: list, statistic, n: int = 2000) -> np.ndarray:
    """95 % interval of a statistic when whole clips are resampled. Frames of one clip
    are correlated, so resampling frames would make the interval too narrow. The seed
    is fixed, so two calls with the same number of clips draw the same resamples and
    their difference is a paired comparison."""
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(groups), size=(n, len(groups)))
    return np.percentile(
        [statistic([groups[i] for i in d]) for d in draws], [2.5, 97.5]
    )


SCORES = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MOTIONS = [0, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50]


def score(models: list[str]) -> None:
    """Thresholds are chosen on odd-numbered clips (tune) and reported on even ones
    (test), so the reported number is not fitted to the frames it is measured on."""
    labels = read_labels(LABELS)
    tune = [k for k in labels if int(k[0][6:8]) % 2]
    test = [k for k in labels if not int(k[0][6:8]) % 2]
    clips = sorted({c for c, _ in test})
    print(
        f"tune {len(tune)} frames, test {len(test)} frames in {len(clips)} clips "
        "(tolerance 10 px). Intervals: 95 %, clips resampled.\n"
    )
    print(
        "model  variant          min_score  min_motion  precision  recall  f1"
        "     f1 95 % CI    vs first row"
    )
    first: list[np.ndarray] | None = None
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

        def best(scores, motions, cands=cands):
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
            preds = {k: pick(cands[k], s, m) for k in test}
            per_clip = [
                counts(labels, preds, [k for k in test if k[0] == c]) for c in clips
            ]
            p, r, f = prf(*np.sum(per_clip, axis=0))
            lo, hi = clip_bootstrap(per_clip, lambda g: prf(*np.sum(g, axis=0))[2])
            if first is None:
                first, delta = per_clip, ""
            else:
                d_lo, d_hi = clip_bootstrap(
                    list(zip(per_clip, first, strict=True)),
                    lambda g: (
                        prf(*np.sum([a for a, _ in g], axis=0))[2]
                        - prf(*np.sum([b for _, b in g], axis=0))[2]
                    ),
                )
                delta = f"{f - prf(*np.sum(first, axis=0))[2]:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}]"
            print(
                f"{name:6} {variant:15} {s:10.2f}  {m:10}  {p:9.3f}  {r:6.3f}  {f:.3f}"
                f"  [{lo:.3f}, {hi:.3f}]  {delta}"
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
