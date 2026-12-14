# tennisvision

[![CI](https://github.com/MarcoAloisi/tennisvision/actions/workflows/ci.yml/badge.svg)](https://github.com/MarcoAloisi/tennisvision/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](.python-version)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

[Español](README.es.md)

Tennis point analysis from broadcast video. Upload a clip and get back an annotated video and the point's statistics:
- players, ball and court lines;
- a top-down mini-court;
- hits, the speed of each shot, and each player's distance and speed.

It started as my Deep Learning final project in 2024 and I am modernising it in phases. The original state is tagged [`v1.0-2024`](https://github.com/MarcoAloisi/tennisvision/releases/tag/v1.0-2024).

| | 2024 (`v1.0-2024`) | Now |
|---|---|---|
| Tests | none | 166, 98 % line and branch coverage, mutation testing |
| CI | none | lint, type check (ty), tests, Docker build and health check |
| Ball detector, mAP50 on the dataset's held-out test images | 0.00 (2024 recipe, retrained: YOLO11x at 640 px never learns) | 0.90 |
| Ball detection, F1 on broadcast clips | not measured | 0.92 [0.87–0.95] with the motion filter |
| Court calibration, ground error | 0.35 m (2024 model, measured now) | **0.02 m**, the lens limit |
| Dependencies | `requirements.txt` | uv lockfile, base images pinned by digest |

## Quickstart

```bash
git clone https://github.com/MarcoAloisi/tennisvision && cd tennisvision
mkdir -p models data
curl -L -o models/yolo11x.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt
uvx hf download marcoaloisi/tennisvision-ball ball_v2_1280.pt --local-dir models
# keypoints_model_v5.pth: from the 2024 folder linked under "Models", into models/
docker compose up --build
```

Open http://localhost:8000 and upload a point filmed by a fixed broadcast camera.

## How it works

```
video ──► detection ──► calibration ──► analytics ──► render ──► annotated video + stats
          (YOLO,        (homography      (players,     (overlays,
           ResNet50)     pixels→metres)   hits, shots)  mini-court)
```

| Module (`src/tennisvision/`) | What it does |
|---|---|
| `domain.py` | The types every stage shares |
| `court.py` | ITF court geometry in metres |
| `detection.py` | One pass over the video: people (YOLO + BoT-SORT), ball (YOLO26 and a motion filter) and court keypoints (ResNet50) |
| `court_lines.py` | Moves each court keypoint to where its two painted lines cross, to sub-pixel precision |
| `calibration.py` | The image → court homography, fitted with RANSAC from the keypoints |
| `analytics.py` | Picks the two players among all people, cleans the ball track, finds hits, computes shots and stats |
| `render.py`, `video.py` | Draws the overlays and writes WebM (VP9), which browsers play |
| `pipeline.py` | Joins the stages |
| `web/` | FastAPI app: upload, background analysis, results |

Two design decisions:
- **Distances are measured on the ground.** A homography is exact only for points on the court plane, so a shot's speed is measured between the hitter's and the receiver's feet, not from the ball in the air.
- **The video is never loaded whole into memory.** It is read frame by frame, once to detect and once to draw.

## Models

The weights are not in the repository. Put them in `models/`:

```
models/
├── yolo11x.pt              # people (official Ultralytics release)
├── ball_v2_1280.pt         # ball: YOLO26x retrained at 1280 px
└── keypoints_model_v5.pth  # court keypoints (2024)
```

- `yolo11x.pt`: [Ultralytics release v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt).
- `ball_v2_1280.pt`: [marcoaloisi/tennisvision-ball](https://huggingface.co/marcoaloisi/tennisvision-ball) on Hugging Face, public, with a model card (data, metrics, limitations). AGPL-3.0. Trained on [tennis ball detection](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection) by Viren Dhanwani (CC BY 4.0).
- `keypoints_model_v5.pth`: [2024 folder](https://drive.google.com/drive/folders/1kXu_O8Yg2R90vxw_ddSkUSCTt5j_bmA6?usp=sharing).

Training runs on Colab with `training/colab/train.ipynb`. The court model's code is `training/court.py`, which the notebook clones and calls; every run saves its recipe, commit, library versions and the dataset checksum next to the weights. The 2024 notebooks are kept at the [`v1.0-2024`](https://github.com/MarcoAloisi/tennisvision/tree/v1.0-2024/app/training) tag.

## Running

### With Docker

```bash
docker compose up --build
```

Open http://localhost:8000. Compose mounts `models/` read-only and `data/` for uploads and results. On Linux create `data/` as your user first (`mkdir data`): the container does not run as root.

### Without Docker

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                          # Python 3.13, CPU torch
uv run uvicorn tennisvision.web:app --port 8000  # web app
uv run tennisvision point.mp4 -o annotated       # one video from the terminal (.webm or .mp4)
```

### Configuration

| Variable | Default | What it controls |
|---|---|---|
| `TENNISVISION_MODELS_DIR` | `./models` | Folder with the weights |
| `TENNISVISION_DATA_DIR` | `./data` | Uploads and results. Emptied at startup |
| `TENNISVISION_MAX_UPLOAD_MB` | `500` | Largest upload |
| `TENNISVISION_MAX_ACTIVE_JOBS` | `3` | Analyses queued or running before new uploads are refused |
| `TENNISVISION_MAX_FINISHED_JOBS` | `20` | Finished analyses kept; older ones are deleted with their video |

Invalid values stop the app at startup with a message naming the variable.

It is a local, single-user app: no authentication, one video analysed at a time, analyses kept in memory (lost on restart). Compose publishes it on `127.0.0.1` only. See [SECURITY.md](SECURITY.md).

## Development

```bash
uv run pytest                                      # tests
uv run ty check                                    # types
uv run ruff check && uv run ruff format            # lint and format
uv run coverage run -m pytest && uv run coverage report
scripts/mutation.sh                                # mutation testing (Docker, Linux container)
```

An end-to-end test (`tests/test_pipeline.py`) films a synthetic point with a virtual camera whose answers are known. The detectors return the truth, and the test checks everything after the neural networks: calibration, player choice, hits, speeds, rendering and video.

## Measured accuracy

Measured on 22 points of a real broadcast (an Australian Open 2026 semi-final) with my own labels. The video and labels are not published because the footage is copyrighted. The scripts to repeat the measurement on your own clips are in `eval/`. Brackets give 95 % confidence intervals from resampling whole points: frames of one point are alike, so resampling frames would make the interval too narrow.

**Ball** (`eval/ball.py`, 129 test frames in 11 points). Thresholds were chosen on the other 11 points.

| | Precision | Recall | F1 |
|---|---|---|---|
| Model only | 0.77 | 0.85 | 0.81 [0.71–0.86] |
| Model + motion filter | 0.94 | 0.90 | **0.92** [0.87–0.95] |

The filter's gain, paired on the same points, is +0.11 F1 [+0.07, +0.17]. It is all one match from one camera.

On the ball dataset's own test split (50 images, never used for training or for choosing the epoch), the published model scores mAP50 0.90 and mAP50-95 0.50. The 2024 recipe, YOLO11x at 640 px, scores 0.00 on the same images: most balls are smaller than its smallest stride, so it never learns. Details are on the [model card](https://huggingface.co/marcoaloisi/tennisvision-ball).

**Court** (`eval/court.py`, 3,578 keypoints in 256 frames). Errors are measured on the ground, in metres.

| | Keypoint error | Ground, start of point (max) | Ground, keypoint left out of the fit (max) | Ground, rest of point (p95) |
|---|---|---|---|---|
| 2024 model | 7.1 px | 0.35 m [0.32–0.38] (0.81) | 0.35 m (0.81) | 1.08 m |
| Model + snapping to the lines | 1.0 px | **0.02 m** [0.02–0.02] (0.09) | 0.03 m (0.16) | 0.72 m |

- **Left out of the fit:** the calibration is fitted on 13 keypoints and measured on the 14th. A homography through 14 points bends towards each of them; the point it did not see shows how well it maps the rest of the court.
- **The lens limit is 0.02 m:** the error of the best possible homography through the labels.
- **Rest of the point:** the remaining error comes from the camera, which moves in 8 of the 22 points while the calibration is done only at the start.
- **How the labels were made:** with the same line fitting, seeded from 4 hand-clicked corners, so the "+ snapping" row above partly measures agreement with that method. The table below checks it against labels made without it.

**Court, against independent labels** (first frame of each point, 305 keypoints). Two AI passes (Claude Sonnet and Opus) placed each crossing by eye on zoomed crops, without seeing the labels above. 282 agreed within 2 px, a threshold set in advance, and their average is the label. The other 23 were clicked by hand, and 1 was hidden by a player. On those 23, the hand clicks sit 0.54 px from the line-fit labels (median).

| | Keypoint error | Ground, start of point (max) | Ground, keypoint left out of the fit (max) |
|---|---|---|---|
| 2024 model | 7.3 px | 0.38 m [0.32–0.39] (0.82) | 0.38 m (0.82) |
| Model + snapping to the lines | 0.6 px | **0.02 m** [0.02–0.03] (0.11) | 0.04 m [0.03–0.04] (0.12) |

To repeat it on your own clips: `eval/court.py clicks` writes the labelling page and `score --truth` scores against its CSV.

## Known limitations

- The court is calibrated on the first 5 frames and the camera is assumed not to move. In 8 of the 22 measured points the camera shifts by 14–79 px, and there the ground error reaches 2.4 m. Camera cuts are not supported.
- A shot's speed is the average over its flight, bounce included. It is lower than the broadcast radar's, which measures the speed off the racket.
- The near player's serve is often not detected as a hit.

## Acknowledgements

- The 2024 version started from Abdullah Tarek's [tennis_analysis](https://github.com/abdullahtarek/tennis_analysis) tutorial (YOLO players and ball, ResNet50 court keypoints, mini-court). Everything in `src/` has since been rewritten.
- [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO and its BoT-SORT tracker.
- [tennis ball detection](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection) dataset by Viren Dhanwani (CC BY 4.0).
- [TennisCourtDetector](https://github.com/yastrebksv/TennisCourtDetector) by yastrebksv, whose dataset the court model is trained on.

## License

[AGPL-3.0](LICENSE). It is the license of [Ultralytics](https://github.com/ultralytics/ultralytics), which the detection depends on. Anyone who offers a modified version as a web service must publish its source code.
