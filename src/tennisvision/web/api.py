"""The web app: upload a video, follow its analysis job, watch the result."""

import logging
import os
import shutil
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from tennisvision.web.config import Settings
from tennisvision.web.jobs import Job, JobRunner, JobState, JobStore
from tennisvision.web.schemas import JobResponse, job_response

PACKAGE_DIR = Path(__file__).parent
COPY_CHUNK_BYTES = 1024 * 1024

# What may be uploaded, and the media type each kind is served back with.
VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
}


def create_app(settings: Settings | None = None) -> FastAPI:
    """The web app; settings default to the TENNISVISION_* environment variables."""
    settings = settings or Settings()
    jobs_dir = settings.data_dir / "jobs"
    store = JobStore()
    runner = JobRunner(store, settings.models_dir, settings.max_finished_jobs)
    templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        # No-op when the host (uvicorn, pytest) already configured logging.
        logging.basicConfig(level=logging.INFO)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        # The job store is in memory and starts empty, so whatever is on disk from
        # a previous run is an orphan nobody can reach.
        for orphan in jobs_dir.iterdir():
            if orphan.is_dir():
                shutil.rmtree(orphan, ignore_errors=True)
        yield
        runner.close()

    app = FastAPI(title="tennisvision", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")

    def find_job(job_id: str) -> Job:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Trabajo no encontrado")
        return job

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        """Liveness for the container health check: the server answers requests."""
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "extensions": sorted(VIDEO_TYPES),
                "max_upload_bytes": settings.max_upload_bytes,
            },
        )

    # def, not async def: copying the upload to disk is blocking I/O, so the
    # threadpool runs it and the event loop stays free for the polling requests.
    @app.post(
        "/api/jobs",
        status_code=status.HTTP_202_ACCEPTED,
        max_body_size=settings.max_upload_bytes,
        responses={
            400: {"description": "Empty file"},
            413: {"description": "Upload larger than the configured limit"},
            429: {"description": "Too many jobs queued or running"},
            415: {"description": "Not a supported video extension"},
        },
    )
    def create_job(file: UploadFile, request: Request) -> JobResponse:
        # Only used to pick from VIDEO_TYPES. Nothing the client sent ends up in a path.
        extension = os.path.splitext(file.filename or "")[1].lower()
        if extension not in VIDEO_TYPES:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                f"Formato no admitido. Usa uno de: {', '.join(sorted(VIDEO_TYPES))}",
            )

        job_id = uuid.uuid4().hex
        job_dir = jobs_dir / job_id
        input_path = job_dir / f"input{extension}"
        job = Job(
            id=job_id,
            state=JobState.QUEUED,
            input_path=input_path,
            output_path=job_dir / "annotated.mp4",
        )
        # The slot is reserved before the copy, which takes seconds: a separate
        # check-then-add would let concurrent uploads all pass the cap.
        if not store.add_if_room(job, settings.max_active_jobs):
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Hay demasiados análisis en curso. Inténtalo de nuevo en unos minutos.",
            )
        try:
            job_dir.mkdir(parents=True)
            with input_path.open("wb") as out:
                shutil.copyfileobj(file.file, out, COPY_CHUNK_BYTES)
            if input_path.stat().st_size == 0:
                raise HTTPException(
                    status.HTTP_400_BAD_REQUEST, "El archivo está vacío"
                )
        except BaseException:
            store.discard(job_id)
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        response = _response(job, request)
        runner.submit(job_id)
        return response

    # async def: only a dict lookup under a lock that is never held while the
    # pipeline runs, so there is nothing to push to a thread.
    @app.get("/api/jobs/{job_id}", responses={404: {"description": "Unknown job"}})
    async def get_job(job_id: str, request: Request) -> JobResponse:
        return _response(find_job(job_id), request)

    # async def: FileResponse streams the file itself without blocking the loop,
    # and it answers Range requests, which browsers need to seek in a video.
    @app.get(
        "/api/jobs/{job_id}/video",
        name="job_video",
        response_class=FileResponse,
        responses={404: {"description": "Unknown job, or analysis not finished"}},
    )
    async def get_video(job_id: str) -> FileResponse:
        job = find_job(job_id)
        if job.result is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "El video aún no está listo")
        path = job.result.video_path
        media_type = VIDEO_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media_type)

    return app


def _response(job: Job, request: Request) -> JobResponse:
    return job_response(job, request.url_for("job_video", job_id=job.id).path)
