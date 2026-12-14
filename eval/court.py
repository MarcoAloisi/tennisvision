"""Court keypoints and calibration evaluated on our own broadcast clips.

    uv run python eval/court.py label corners.csv     # seed from 4 corners, refine on the lines
    uv run python eval/court.py score v24=PATH v1=PATH # pixel and metre error per model

Labels go to data/labels/court.csv (local only: the clips are copyrighted).

Labelling: someone gives the 4 outer corners of the court to about 10 px (corners.csv).
A homography from them seeds all 14 keypoints, and each is then moved to where the two
painted lines that meet there actually cross: both lines are fitted to the white ridge
in the image, sub-pixel. The labels come from the image, not from the models under
test. The same refinement then follows the court every STRIDE frames, so the labels
also show whether the camera moves after the frames the pipeline calibrates on.

`score` runs each model the way the pipeline does: on the first
COURT_CALIBRATION_FRAMES frames, median per keypoint, then fit_calibration.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from tennisvision.calibration import CalibrationError, fit_calibration
from tennisvision.court import KEYPOINTS_M, LINES
from tennisvision.detection import COURT_CALIBRATION_FRAMES, load_court_model
from tennisvision.video import iter_frames

CLIPS = Path("data/clips/points")
LABELS = Path("data/labels/court.csv")
STRIDE = 25  # frames between saved labels: 1 s at 25 fps
TRACK_STEP = (
    1  # refine every frame: the camera pans up to ~10 px a frame during a point
)

# The two painted lines (indices into court.LINES) that cross at each keypoint.
CROSSING = [(0, 2), (0, 3), (1, 2), (1, 3), (0, 4), (1, 4), (0, 5), (1, 5),
            (6, 4), (6, 5), (7, 4), (7, 5), (6, 8), (7, 8)]  # fmt: skip
REACH = 120  # px along each line used for its local fit
SKIP = 12  # px around the crossing itself, where the other line hides the ridge
QA_MAX_RMS_PX = (
    3.0  # frames whose labels fit no flat court better than this are flagged
)
# A keypoint that the flat court through the others misses by more than this is not on
# the paint (a player stands on it). Lens distortion alone misses the near corners by
# 5-7 px on every frame of our clips; occluded points missed by 15 or more.
OFF_PLANE_PX = 10.0


def whiteness(frame: np.ndarray) -> np.ndarray:
    # A painted line is bright in all three channels; the court and its logos are not.
    return cv2.GaussianBlur(frame.min(axis=2).astype(np.float32), (3, 3), 0)


def ridge_points(
    white: np.ndarray, origin, direction, ends, half_width: float
) -> np.ndarray:
    """Sub-pixel centres of a bright line, sampled across it near `origin`."""
    normal = np.array([-direction[1], direction[0]])
    span = np.arange(-half_width, half_width + 0.5, 0.5)
    lo, hi = sorted(float((e - origin) @ direction) for e in ends)
    points = []
    for s in np.arange(-REACH, REACH + 1, 2.0):
        if abs(s) < SKIP or not lo <= s <= hi:
            continue
        across = origin + s * direction + span[:, None] * normal
        profile = cv2.remap(
            white,
            across[:, 0].astype(np.float32)[None],
            across[:, 1].astype(np.float32)[None],
            cv2.INTER_LINEAR,
        )[0]
        peak = int(np.argmax(profile))
        floor = float(np.median(profile))
        bright = profile > (profile[peak] + floor) / 2
        if (
            profile[peak] - floor < 30
            or bright.sum() * 0.5 > 12
            or not 0 < peak < len(span) - 1
        ):
            continue  # no line here: occluded, or a wide bright blob such as the net tape
        a, b, c = profile[peak - 1 : peak + 2]
        offset = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
        points.append(origin + s * direction + (span[peak] + offset * 0.5) * normal)
    return np.array(points)


def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vx, vy, x0, y0 = cv2.fitLine(
        points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
    ).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def intersect(p, d, q, e) -> np.ndarray:
    t = np.linalg.solve(np.column_stack([d, -e]), q - p)[0]
    return p + t * d


def refine(frame: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Move each seed keypoint to the crossing of its two painted lines. NaN if a line
    is not visible enough near it."""
    white = whiteness(frame)
    out = np.full_like(seeds, np.nan)
    for k, pair in enumerate(CROSSING):
        point = seeds[k]
        for half_width in (15.0, 4.0):  # find the lines, then fit them tightly
            lines = []
            for line in pair:
                a, b = seeds[LINES[line][0]], seeds[LINES[line][1]]
                direction = (b - a) / np.linalg.norm(b - a)
                ends = (a, b)  # sample only the painted segment, not beyond it
                found = ridge_points(white, point, direction, ends, half_width)
                if len(found) < 8:
                    break
                lines.append(fit_line(found))
            if len(lines) < 2:
                point = np.full(2, np.nan)
                break
            point = intersect(*lines[0], *lines[1])
        out[k] = point
    return out


def planar_rms(points: np.ndarray) -> float:
    """How far the labels are from the best flat court through them, in pixels."""
    ok = np.isfinite(points).all(axis=1)
    h, _ = cv2.findHomography(KEYPOINTS_M[ok], points[ok], 0)
    proj = cv2.perspectiveTransform(KEYPOINTS_M[ok][None], h)[0]
    return float(np.sqrt(np.mean(np.sum((proj - points[ok]) ** 2, axis=1))))


def drop_off_plane(points: np.ndarray) -> np.ndarray:
    """Drop, one at a time, the keypoint that the flat court through all the others
    misses by more than OFF_PLANE_PX: a line fitted to a player's leg, not to paint."""
    points = points.copy()
    while (ok := np.isfinite(points).all(axis=1)).sum() > 5:
        miss = np.zeros(len(points))
        for k in np.flatnonzero(ok):
            rest = ok.copy()
            rest[k] = False
            h, _ = cv2.findHomography(KEYPOINTS_M[rest], points[rest], 0)
            seen = cv2.perspectiveTransform(KEYPOINTS_M[k][None, None], h)[0, 0]
            miss[k] = np.linalg.norm(seen - points[k])
        if miss.max() <= OFF_PLANE_PX:
            break
        points[np.argmax(miss)] = np.nan
    return points


def label(corners_csv: Path, stride: int) -> None:
    rows = []
    for row in csv.DictReader(corners_csv.open()):
        c = [
            float(row[f"{n}_{a}"])
            for n in ("far_left", "far_right", "near_left", "near_right")
            for a in "xy"
        ]
        h, _ = cv2.findHomography(KEYPOINTS_M[:4], np.reshape(c, (4, 2)), 0)
        points = cv2.perspectiveTransform(KEYPOINTS_M[None], h)[0]
        for i, frame in enumerate(iter_frames(CLIPS / row["clip"])):
            if i % TRACK_STEP:
                continue
            refined = drop_off_plane(refine(frame, points))
            ok = np.isfinite(refined).all(axis=1)
            if ok.sum() < 6:  # a cut to another camera, or a pan faster than tracked
                print(f"{row['clip']} f{i:04d}: court lost, stop following it")
                break
            rms = planar_rms(refined)
            # Lost lines are re-seeded from the flat court through the others.
            h, _ = cv2.findHomography(KEYPOINTS_M[ok], refined[ok], 0)
            points = np.where(
                ok[:, None], refined, cv2.perspectiveTransform(KEYPOINTS_M[None], h)[0]
            )
            if i % stride:
                continue
            flag = "" if rms <= QA_MAX_RMS_PX and ok.sum() >= 10 else "  <-- check"
            print(
                f"{row['clip']} f{i:04d}: {ok.sum()}/14 found, planar rms {rms:.2f} px{flag}"
            )
            rows += [(row["clip"], i, k, *refined[k]) for k in range(len(refined))]
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    with LABELS.open("w", newline="") as f:
        csv.writer(f).writerows([("clip", "frame", "keypoint", "x", "y"), *rows])
    print(f"{len(rows)} keypoint labels -> {LABELS}")


def read_labels() -> dict[tuple[str, int], np.ndarray]:
    out: dict[tuple[str, int], np.ndarray] = {}
    for r in csv.DictReader(LABELS.open()):
        out.setdefault(
            (r["clip"], int(r["frame"])), np.full((len(KEYPOINTS_M), 2), np.nan)
        )
        out[(r["clip"], int(r["frame"]))][int(r["keypoint"])] = (
            float(r["x"]),
            float(r["y"]),
        )
    return out


def score(models: list[str]) -> None:
    labels = read_labels()
    clips = sorted({c for c, _ in labels})
    for spec in models:
        name, weights = spec.split("=", 1)
        model = load_court_model(Path(weights))
        raw, fitted, metres, later, floor, failed = [], [], [], [], [], []
        for clip in clips:
            frames = iter_frames(CLIPS / clip)
            samples = [model(next(frames)) for _ in range(COURT_CALIBRATION_FRAMES)]
            predicted = np.median(np.stack(samples), axis=0)  # as detection._calibrate
            first = labels[(clip, 0)]
            ok = np.isfinite(first).all(axis=1)
            best, _ = cv2.findHomography(first[ok], KEYPOINTS_M[ok], 0)
            seen = cv2.perspectiveTransform(first[ok][None], best)[0]
            floor.append(np.linalg.norm(seen - KEYPOINTS_M[ok], axis=1))
            raw.append(np.linalg.norm(predicted - first, axis=1))
            try:
                calibration = fit_calibration(predicted, (1920, 1080))
            except CalibrationError:
                failed.append(clip)
                continue
            fitted.append(np.linalg.norm(calibration.keypoints_px - first, axis=1))
            for (c, t), truth in labels.items():
                if c == clip:
                    err = np.linalg.norm(
                        calibration.to_court(truth) - KEYPOINTS_M, axis=1
                    )
                    (metres if t == 0 else later).append(err)
        report(name, raw, fitted, metres, later, floor, failed, len(clips))


def report(name, raw, fitted, metres, later, floor, failed, n_clips) -> None:
    def stats(errors, unit, within):
        e = np.concatenate(errors)
        e = e[np.isfinite(e)]
        return (f"median {np.median(e):.2f} {unit}, mean {e.mean():.2f}, p95 "
                f"{np.percentile(e, 95):.2f}, max {e.max():.2f}, <= {within} {unit}: "
                f"{np.mean(e <= within):.0%}  (n={len(e)})")  # fmt: skip

    print(f"\n{name}: calibration failed on {len(failed)}/{n_clips} clips {failed}")
    print(f"  keypoints, model     : {stats(raw, 'px', 10)}")
    print(f"  keypoints, calibrated: {stats(fitted, 'px', 10)}")
    print(f"  ground, frame 0      : {stats(metres, 'm', 0.10)}")
    print(f"  ground, later frames : {stats(later, 'm', 0.10)}")
    print(
        f"  ground, best flat fit: {stats(floor, 'm', 0.10)}  <- lens limit, any model"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label")
    lab.add_argument("corners", type=Path, help="CSV: clip and the 4 outer corners")
    lab.add_argument("--stride", type=int, default=STRIDE)
    sub.add_parser("score").add_argument("models", nargs="+", help="name=weights.pth")
    args = parser.parse_args()
    if args.command == "label":
        label(args.corners, args.stride)
    else:
        score(args.models)
