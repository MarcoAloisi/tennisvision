"""Behaviour of the web app through HTTP, with the detectors and the pipeline faked.

The fakes replace the tennisvision.detection and tennisvision.pipeline modules, so
these tests need no weights, no torch and no real video.
"""

import logging
import sys
import threading
import time
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tennisvision.domain import (
    Analysis,
    BallTrack,
    CourtCalibration,
    Hit,
    PlayerStats,
    PlayerTrack,
    Shot,
    Side,
    VideoMeta,
)
from tennisvision.web.api import create_app
from tennisvision.web.config import Settings

VIDEO = b"not really a video, the fake pipeline does not decode it"
FRAMES = 250


def canned_analysis() -> Analysis:
    nan_boxes = np.full((FRAMES, 4), np.nan)
    nan_feet = np.full((FRAMES, 2), np.nan)
    return Analysis(
        meta=VideoMeta(fps=25.0, width=1280, height=720, frame_count=FRAMES),
        calibration=CourtCalibration(
            image_to_court=np.eye(3),
            keypoints_px=np.zeros((14, 2)),
            reprojection_error_px=0.0,
        ),
        players={
            Side.NEAR: PlayerTrack(Side.NEAR, nan_boxes, nan_feet),
            Side.FAR: PlayerTrack(Side.FAR, nan_boxes, nan_feet),
        },
        ball=BallTrack(
            centers_px=np.full((FRAMES, 2), np.nan),
            detected=np.zeros(FRAMES, dtype=bool),
        ),
        hits=[Hit(50, Side.NEAR), Hit(100, Side.FAR), Hit(150, Side.NEAR)],
        shots=[
            Shot(Side.NEAR, 50, 100, distance_m=20.0, speed_kmh=90.0),
            Shot(Side.FAR, 100, 150, distance_m=21.5, speed_kmh=72.0),
        ],
        stats={
            Side.NEAR: PlayerStats(Side.NEAR, 41.5, 18.2, 6.1, 1, 90.0),
            Side.FAR: PlayerStats(Side.FAR, 35.0, 15.0, 5.0, 1, 72.0),
        },
    )


class FakePipeline:
    """Stands in for tennisvision.detection and tennisvision.pipeline."""

    def __init__(self) -> None:
        self.detectors = object()
        self.weights_error: Exception | None = None
        self.run_error: Exception | None = None
        self.gate: threading.Event | None = None  # when set, run() waits for it
        self.models_dirs: list = []
        self.inputs: list = []
        self.running = 0
        self.max_running = 0

    def load_detectors(self, models_dir):
        self.models_dirs.append(models_dir)
        if self.weights_error is not None:
            raise self.weights_error
        return self.detectors

    def run(self, video_path, output_path, detectors):
        assert detectors is self.detectors
        self.inputs.append(video_path)
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if self.gate is not None:
                assert self.gate.wait(timeout=10), "test never released the pipeline"
            if self.run_error is not None:
                raise self.run_error
            # The real pipeline may change the extension, e.g. to .webm.
            written = output_path.with_suffix(".webm")
            written.write_bytes(b"annotated:" + video_path.read_bytes())
            return canned_analysis(), written
        finally:
            self.running -= 1


@pytest.fixture
def pipeline(monkeypatch):
    fake = FakePipeline()
    detection = types.ModuleType("tennisvision.detection")
    detection.load_detectors = fake.load_detectors
    pipeline_module = types.ModuleType("tennisvision.pipeline")
    pipeline_module.run = fake.run
    monkeypatch.setitem(sys.modules, "tennisvision.detection", detection)
    monkeypatch.setitem(sys.modules, "tennisvision.pipeline", pipeline_module)
    yield fake
    if fake.gate is not None:
        fake.gate.set()


@pytest.fixture
def settings(tmp_path):
    return Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        max_upload_bytes=16 * 1024,
    )


@pytest.fixture
def client(settings, pipeline):
    with TestClient(create_app(settings)) as client:
        yield client


def upload(client, filename="point.mp4", content=VIDEO):
    return client.post("/api/jobs", files={"file": (filename, content, "video/mp4")})


def wait_for(client, job_id, states, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in states:
            return job
        assert time.monotonic() < deadline, f"job stuck in {job['status']}"
        time.sleep(0.01)


def finished(client, job_id):
    return wait_for(client, job_id, {"done", "failed"})


def test_upload_is_analysed_and_the_result_served(client, pipeline):
    response = upload(client)
    assert response.status_code == 202
    created = response.json()
    assert created["status"] == "queued"

    job = finished(client, created["id"])
    assert job["status"] == "done"
    assert job["error"] is None
    result = job["result"]
    assert result["duration_s"] == 10.0
    assert result["fps"] == 25.0
    assert result["stats"]["near"] == {
        "distance_m": 41.5,
        "max_speed_kmh": 18.2,
        "avg_speed_kmh": 6.1,
        "shots": 1,
        "avg_shot_speed_kmh": 90.0,
    }
    assert result["stats"]["far"]["distance_m"] == 35.0
    assert result["shots"] == [
        {
            "hitter": "near",
            "start_s": 2.0,
            "end_s": 4.0,
            "distance_m": 20.0,
            "speed_kmh": 90.0,
        },
        {
            "hitter": "far",
            "start_s": 4.0,
            "end_s": 6.0,
            "distance_m": 21.5,
            "speed_kmh": 72.0,
        },
    ]

    video = client.get(result["video_url"])
    assert video.status_code == 200
    assert video.headers["content-type"] == "video/webm"
    assert video.content == b"annotated:" + VIDEO


def test_video_can_be_fetched_in_ranges_so_browsers_can_seek(client):
    job = finished(client, upload(client).json()["id"])
    video = client.get(job["result"]["video_url"], headers={"Range": "bytes=0-9"})
    assert video.status_code == 206
    assert video.content == b"annotated:"


def test_startup_creates_the_data_dir(settings, pipeline):
    assert not settings.data_dir.exists()
    with TestClient(create_app(settings)):
        assert settings.data_dir.is_dir()


@pytest.mark.parametrize(
    "filename", ["point.mp4", "POINT.MOV", "clip.avi", "clip.mkv", "clip.webm"]
)
def test_every_video_extension_is_accepted_whatever_its_case(client, filename):
    response = upload(client, filename)
    assert response.status_code == 202
    assert finished(client, response.json()["id"])["status"] == "done"


@pytest.mark.parametrize(
    "filename", ["notes.txt", "clip.mp4.exe", "no-extension", "photo.png"]
)
def test_other_files_are_rejected_and_nothing_is_stored(client, settings, filename):
    response = upload(client, filename)
    assert response.status_code == 415
    assert list((settings.data_dir / "jobs").iterdir()) == []


def test_oversized_upload_is_rejected_and_nothing_is_stored(client, settings):
    too_big = b"x" * (settings.max_upload_bytes + 1)
    response = upload(client, content=too_big)
    assert response.status_code == 413
    assert list((settings.data_dir / "jobs").iterdir()) == []


def test_upload_just_under_the_limit_is_accepted(client, settings):
    response = upload(client, content=b"x" * (settings.max_upload_bytes - 1024))
    assert response.status_code == 202


def test_empty_upload_is_rejected_and_nothing_is_stored(client, settings):
    response = upload(client, content=b"")
    assert response.status_code == 400
    assert list((settings.data_dir / "jobs").iterdir()) == []


@pytest.mark.parametrize(
    "filename", ["../../escape.mp4", "..\\..\\escape.mp4", "/tmp/escape.mp4"]
)
def test_client_filename_does_not_choose_where_the_upload_is_stored(
    client, settings, pipeline, tmp_path, filename
):
    job = finished(client, upload(client, filename).json()["id"])
    assert job["status"] == "done"

    [stored] = pipeline.inputs
    assert stored.parent.parent == settings.data_dir / "jobs"
    assert "escape" not in stored.name
    assert stored.read_bytes() == VIDEO
    assert list(tmp_path.rglob("escape*")) == []
    assert not (tmp_path.parent / "escape.mp4").exists()


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/does-not-exist").status_code == 404
    assert client.get("/api/jobs/does-not-exist/video").status_code == 404


def test_video_is_404_until_the_job_is_done(client, pipeline):
    pipeline.gate = threading.Event()
    job_id = upload(client).json()["id"]
    running = wait_for(client, job_id, {"running"})
    assert running["result"] is None

    assert client.get(f"/api/jobs/{job_id}/video").status_code == 404

    pipeline.gate.set()
    done = finished(client, job_id)
    assert client.get(done["result"]["video_url"]).status_code == 200


def test_uploads_are_analysed_one_at_a_time_in_order(client, pipeline):
    pipeline.gate = threading.Event()
    first = upload(client).json()["id"]
    wait_for(client, first, {"running"})
    second = upload(client).json()["id"]

    time.sleep(0.1)  # give a second pipeline the chance to start if it could
    assert client.get(f"/api/jobs/{second}").json()["status"] == "queued"

    pipeline.gate.set()
    assert finished(client, first)["status"] == "done"
    assert finished(client, second)["status"] == "done"
    assert pipeline.max_running == 1
    assert [p.parent.name for p in pipeline.inputs] == [first, second]


def test_missing_weights_fail_the_job_but_not_the_app(client, pipeline):
    pipeline.weights_error = FileNotFoundError("missing model weights: ball.pt")

    job = finished(client, upload(client).json()["id"])

    assert job["status"] == "failed"
    assert "ball.pt" in job["error"]
    assert job["result"] is None
    assert client.get("/").status_code == 200


def test_weights_added_later_work_without_restarting(client, pipeline):
    pipeline.weights_error = FileNotFoundError("missing model weights: ball.pt")
    assert finished(client, upload(client).json()["id"])["status"] == "failed"

    pipeline.weights_error = None
    assert finished(client, upload(client).json()["id"])["status"] == "done"


def test_detectors_are_loaded_once_from_the_configured_dir(client, settings, pipeline):
    for _ in range(2):
        assert finished(client, upload(client).json()["id"])["status"] == "done"

    assert pipeline.models_dirs == [settings.models_dir]


def test_pipeline_error_fails_the_job_and_is_logged_with_its_traceback(
    client, pipeline, caplog
):
    pipeline.run_error = ValueError("court not found in the video")

    with caplog.at_level(logging.ERROR):
        job = finished(client, upload(client).json()["id"])

    assert job["status"] == "failed"
    assert job["error"] == "court not found in the video"
    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert record.exc_info[0] is ValueError


def test_failed_job_does_not_stop_the_next_one(client, pipeline):
    pipeline.run_error = ValueError("court not found in the video")
    assert finished(client, upload(client).json()["id"])["status"] == "failed"

    pipeline.run_error = None
    assert finished(client, upload(client).json()["id"])["status"] == "done"


def test_page_and_its_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert 'type="file"' in page.text
    assert ".mp4" in page.text  # the accepted extensions come from the server

    for asset in ("/static/style.css", "/static/app.js"):
        assert client.get(asset).status_code == 200


def test_settings_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("TENNISVISION_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("TENNISVISION_MODELS_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("TENNISVISION_MAX_UPLOAD_MB", "7")

    settings = Settings.from_env()

    assert settings.data_dir == tmp_path / "d"
    assert settings.models_dir == tmp_path / "m"
    assert settings.max_upload_bytes == 7 * 1024 * 1024


def test_settings_defaults(monkeypatch):
    for name in (
        "TENNISVISION_DATA_DIR",
        "TENNISVISION_MODELS_DIR",
        "TENNISVISION_MAX_UPLOAD_MB",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings.from_env()

    assert settings.data_dir.name == "data"
    assert settings.models_dir.name == "models"
    assert settings.max_upload_bytes == 500 * 1024 * 1024
