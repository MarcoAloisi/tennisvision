"""Court keypoints and calibration evaluated on our own broadcast clips.

    uv run python eval/court.py label corners.csv     # seed from 4 corners, refine on the lines
    uv run python eval/court.py score v24=PATH v1=PATH # pixel and metre error per model
    uv run python eval/court.py clicks                 # page to label frame 0 by hand
    uv run python eval/court.py score v24=PATH --truth data/labels/court_manual.csv

Labels go to data/labels/court.csv (local only: the clips are copyrighted).

Labelling: someone gives the 4 outer corners of the court to about 10 px (corners.csv).
A homography from them seeds all 14 keypoints, and each is then moved to where the two
painted lines that meet there actually cross: both lines are fitted to the white ridge
in the image, sub-pixel (tennisvision.court_lines). The labels come from the image, not from the models under
test. The same refinement then follows the court every STRIDE frames, so the labels
also show whether the camera moves after the frames the pipeline calibrates on.

`score` runs each model the way the pipeline does: on the first
COURT_CALIBRATION_FRAMES frames, median per keypoint, then fit_calibration. It scores
every model twice, as it predicts and snapped to the painted lines (court_lines).
Because court.csv comes from the same line fitting, the snapped rows mostly measure
agreement with it; hand labels from `clicks` give an independent check.
"""

import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from tennisvision.calibration import CalibrationError, fit_calibration
from tennisvision.court import KEYPOINTS_M
from tennisvision.court_lines import snap_to_lines
from tennisvision.detection import COURT_CALIBRATION_FRAMES, load_court_model, snapped
from tennisvision.video import iter_frames

CLIPS = Path("data/clips/points")
LABELS = Path("data/labels/court.csv")
STRIDE = 25  # frames between saved labels: 1 s at 25 fps
# Refine every frame: the camera pans up to ~10 px a frame during a point.
TRACK_STEP = 1
# Frames whose labels fit no flat court better than this are flagged for a look.
# Lens distortion alone leaves 0.9-1.5 px on our clips.
QA_MAX_RMS_PX = 3.0
IMAGE_SIZE = (1920, 1080)

# Hand labels for frame 0, made with `clicks`: independent of the line fitting.
MANUAL = Path("data/labels/court_manual.csv")
CLICK_CROP = 96  # px of the frame shown per keypoint
CLICK_ZOOM = 6
CLICK_JITTER = 12  # px: the crop is not centred on the answer

ROWS = {  # key: (title, unit, "within" threshold)
    "model": ("keypoints, model", "px", 10),
    "calibrated": ("keypoints, calibrated", "px", 10),
    "ground": ("ground, frame 0", "m", 0.10),
    "left out": ("ground, leave-one-out", "m", 0.10),
    "later": ("ground, later frames", "m", 0.10),
    "lens": ("ground, best flat fit", "m", 0.10),  # the lens limit, any model
}


def planar_rms(points: np.ndarray) -> float:
    """How far the labels are from the best flat court through them, in pixels."""
    ok = np.isfinite(points).all(axis=1)
    h, _ = cv2.findHomography(KEYPOINTS_M[ok], points[ok], 0)
    proj = cv2.perspectiveTransform(KEYPOINTS_M[ok][None], h)[0]
    return float(np.sqrt(np.mean(np.sum((proj - points[ok]) ** 2, axis=1))))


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
            refined = snap_to_lines(frame, points)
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


def read_labels(path: Path = LABELS) -> dict[tuple[str, int], np.ndarray]:
    out: dict[tuple[str, int], np.ndarray] = {}
    for r in csv.DictReader(path.open()):
        out.setdefault(
            (r["clip"], int(r["frame"])), np.full((len(KEYPOINTS_M), 2), np.nan)
        )
        out[(r["clip"], int(r["frame"]))][int(r["keypoint"])] = (
            float(r["x"]),
            float(r["y"]),
        )
    return out


CLICK_PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Court keypoints by hand</title>
<style>
  body { font: 15px system-ui; margin: 2rem; }
  canvas { image-rendering: pixelated; cursor: crosshair; border: 1px solid #888; }
</style>
<p>Click the exact centre of the <b>line crossing nearest the red mark</b>.
  <kbd>s</kbd> skip (hidden by a player) &middot; <kbd>Backspace</kbd> undo.</p>
<p id="status"></p>
<canvas id="c"></canvas>
<p><button id="save">Download CSV</button></p>
<script>
const tasks = __TASKS__, zoom = __ZOOM__, key = "court-clicks";
const answers = JSON.parse(localStorage.getItem(key) || "[]");
const canvas = document.getElementById("c"), ctx = canvas.getContext("2d");
const img = new Image();
function show() {
  localStorage.setItem(key, JSON.stringify(answers));
  const i = answers.length;
  document.getElementById("status").textContent =
    i < tasks.length ? `${i + 1} / ${tasks.length}: ${tasks[i].clip}, keypoint ${tasks[i].k}`
                     : `Done: ${tasks.length} answers. Download the CSV.`;
  if (i >= tasks.length) return;
  img.onload = () => {
    canvas.width = img.width * zoom; canvas.height = img.height * zoom;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "red";
    ctx.strokeRect((tasks[i].mx - 1) * zoom, (tasks[i].my - 1) * zoom, 3 * zoom, 3 * zoom);
  };
  img.src = "data:image/png;base64," + tasks[i].png;
}
canvas.onclick = (e) => {
  const t = tasks[answers.length], r = canvas.getBoundingClientRect();
  if (!t) return;
  // Pixel i spans [i, i+1) on screen but is centred at i in image coordinates: -0.5.
  answers.push({clip: t.clip, k: t.k, x: t.x0 + (e.clientX - r.left) / zoom - 0.5,
                y: t.y0 + (e.clientY - r.top) / zoom - 0.5});
  show();
};
document.onkeydown = (e) => {
  if (e.key === "s" && answers.length < tasks.length) {
    answers.push({clip: tasks[answers.length].clip, k: tasks[answers.length].k}); show();
  }
  if (e.key === "Backspace") { answers.pop(); show(); }
};
document.getElementById("save").onclick = () => {
  const rows = ["clip,frame,keypoint,x,y", ...answers.filter((a) => a.x !== undefined)
    .map((a) => `${a.clip},0,${a.k},${a.x.toFixed(2)},${a.y.toFixed(2)}`)];
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {type: "text/csv"}));
  a.download = "court_manual.csv"; a.click();
};
show();
</script>
"""


def clicks(seed: int = 0) -> None:
    """Write a page for labelling the frame-0 keypoints by hand, independently of the
    line fitting that made court.csv. Each crop is centred near a keypoint, with a
    random offset so the answer is not simply the centre."""
    rng = np.random.default_rng(seed)
    labels = read_labels()
    tasks = []
    for clip in sorted({c for c, _ in labels}):
        frame = next(iter_frames(CLIPS / clip))
        for k, xy in enumerate(labels[(clip, 0)]):
            if not np.isfinite(xy).all():
                continue
            cx, cy = (
                np.round(xy) + rng.integers(-CLICK_JITTER, CLICK_JITTER + 1, 2)
            ).astype(int)
            x0 = int(np.clip(cx - CLICK_CROP // 2, 0, frame.shape[1] - CLICK_CROP))
            y0 = int(np.clip(cy - CLICK_CROP // 2, 0, frame.shape[0] - CLICK_CROP))
            crop = frame[y0 : y0 + CLICK_CROP, x0 : x0 + CLICK_CROP]
            png = base64.b64encode(cv2.imencode(".png", crop)[1].tobytes()).decode()
            tasks.append({"clip": clip, "k": k, "x0": x0, "y0": y0, "mx": int(cx) - x0,
                          "my": int(cy) - y0, "png": png})  # fmt: skip
    page = CLICK_PAGE.replace("__TASKS__", json.dumps(tasks)).replace(
        "__ZOOM__", str(CLICK_ZOOM)
    )
    out = LABELS.parent / "court_clicks.html"
    out.write_text(page, encoding="utf-8")
    print(f"{len(tasks)} crops -> {out}. Save the CSV it downloads as {MANUAL}.")


def score(models: list[str], truth: Path) -> None:
    labels = read_labels(truth)
    clips = sorted({c for c, _ in labels})
    print(f"truth: {truth}, {len(clips)} clips. Intervals: 95 %, clips resampled.")
    for spec in models:
        name, weights = spec.split("=", 1)
        model = load_court_model(Path(weights))
        for variant, court in ((name, model), (f"{name} + snapped", snapped(model))):
            score_one(variant, court, labels, clips)


def score_one(name, court, labels, clips) -> None:
    """Every error list holds one array per clip, so the interval can resample clips."""
    rows: dict[str, list[np.ndarray]] = {k: [] for k in ROWS}
    failed = []
    for clip in clips:
        frames = iter_frames(CLIPS / clip)
        samples = [court(next(frames)) for _ in range(COURT_CALIBRATION_FRAMES)]
        predicted = np.nanmedian(np.stack(samples), axis=0)  # as detection._calibrate
        first = labels[(clip, 0)]
        ok = np.isfinite(first).all(axis=1)
        best, _ = cv2.findHomography(first[ok], KEYPOINTS_M[ok], 0)
        seen = cv2.perspectiveTransform(first[ok][None], best)[0]
        rows["lens"].append(np.linalg.norm(seen - KEYPOINTS_M[ok], axis=1))
        rows["model"].append(np.linalg.norm(predicted - first, axis=1))
        try:
            calibration = fit_calibration(predicted, IMAGE_SIZE)
        except CalibrationError:
            failed.append(clip)
            continue
        rows["calibrated"].append(
            np.linalg.norm(calibration.keypoints_px - first, axis=1)
        )
        rows["ground"].append(
            np.linalg.norm(calibration.to_court(first) - KEYPOINTS_M, axis=1)
        )
        rows["left out"].append(leave_one_out(predicted, first))
        later = [t for c, t in labels if c == clip and t > 0]
        if later:
            rows["later"].append(np.concatenate([
                np.linalg.norm(calibration.to_court(labels[(clip, t)]) - KEYPOINTS_M, axis=1)
                for t in later
            ]))  # fmt: skip
    print(f"\n{name}: calibration failed on {len(failed)}/{len(clips)} clips {failed}")
    for key, (title, unit, within) in ROWS.items():
        if rows[key]:
            print(f"  {title:22}: {stats(rows[key], unit, within)}")


def leave_one_out(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Ground error at each keypoint when the calibration is fitted without it. A
    homography through 14 points bends towards each of them; the point it did not
    see shows how well it maps the rest of the court."""
    errors = np.full(len(truth), np.nan)
    for k in np.flatnonzero(np.isfinite(truth).all(axis=1)):
        without = predicted.copy()
        without[k] = np.nan
        try:
            calibration = fit_calibration(without, IMAGE_SIZE)
        except CalibrationError:
            continue
        errors[k] = np.linalg.norm(
            calibration.to_court(truth[k][None])[0] - KEYPOINTS_M[k]
        )
    return errors


def stats(per_clip: list[np.ndarray], unit: str, within: float) -> str:
    def median(arrays):
        e = np.concatenate(arrays)
        return np.median(e[np.isfinite(e)])

    e = np.concatenate(per_clip)
    e = e[np.isfinite(e)]
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(per_clip), size=(2000, len(per_clip)))
    lo, hi = np.percentile(
        [median([per_clip[i] for i in d]) for d in draws], [2.5, 97.5]
    )
    return (f"median {np.median(e):.2f} {unit} [{lo:.2f}, {hi:.2f}], p95 "
            f"{np.percentile(e, 95):.2f}, max {e.max():.2f}, <= {within} {unit}: "
            f"{np.mean(e <= within):.0%}  (n={len(e)})")  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label")
    lab.add_argument("corners", type=Path, help="CSV: clip and the 4 outer corners")
    lab.add_argument("--stride", type=int, default=STRIDE)
    sco = sub.add_parser("score")
    sco.add_argument("models", nargs="+", help="name=weights.pth")
    sco.add_argument(
        "--truth", type=Path, default=LABELS, help=f"labels to score against ({MANUAL})"
    )
    sub.add_parser("clicks", help="page for labelling frame 0 by hand")
    args = parser.parse_args()
    if args.command == "label":
        label(args.corners, args.stride)
    elif args.command == "clicks":
        clicks()
    else:
        score(args.models, args.truth)
