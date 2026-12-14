"""Analysis jobs: one uploaded video, from upload to result.

A job moves queued -> running -> done | failed and never back. The store owns
every transition, so a job can't be done and carry an error, or be queued and
carry a result.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from tennisvision.domain import Analysis

if TYPE_CHECKING:
    from tennisvision.detection import Detectors

logger = logging.getLogger(__name__)

# What the client is told when a job fails. Never the exception text: it is English
# and carries absolute paths. The traceback goes to the log instead.
MISSING_WEIGHTS = "Faltan los pesos de los modelos en el servidor."
NO_COURT = "No se encontró la pista en el vídeo. Hace falta un plano fijo de la pista completa."
UNREADABLE_VIDEO = "No se pudo leer el vídeo."
INTERNAL_ERROR = "Error interno al analizar el vídeo."


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


_NEXT_STATES = {
    JobState.QUEUED: {JobState.RUNNING},
    JobState.RUNNING: {JobState.DONE, JobState.FAILED},
    JobState.DONE: set(),
    JobState.FAILED: set(),
}


class InvalidTransition(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class JobResult:
    analysis: Analysis
    video_path: (
        Path  # the annotated video as written; its extension is the pipeline's choice
    )


@dataclass(frozen=True, slots=True)
class Job:
    """Immutable snapshot: readers never see a job halfway through a transition."""

    id: str
    state: JobState
    input_path: Path
    output_path: Path  # where the pipeline is asked to write, the extension may change
    error: str | None = None
    result: JobResult | None = None


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def add_if_room(self, job: Job, max_active: int) -> bool:
        """Count and add under one lock, so concurrent uploads cannot all pass the cap."""
        with self._lock:
            if self._active() >= max_active:
                return False
            self._jobs[job.id] = job
            return True

    def discard(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _active(self) -> int:
        return sum(
            job.state in (JobState.QUEUED, JobState.RUNNING)
            for job in self._jobs.values()
        )

    def start(self, job_id: str) -> Job:
        return self._move(job_id, JobState.RUNNING)

    def finish(self, job_id: str, result: JobResult) -> Job:
        return self._move(job_id, JobState.DONE, result=result)

    def fail(self, job_id: str, error: str) -> Job:
        return self._move(job_id, JobState.FAILED, error=error)

    def prune(self, keep: int) -> list[Job]:
        """Forget all but the newest `keep` finished jobs and return the ones dropped,
        so the caller can delete their files. Jobs are kept in submission order."""
        with self._lock:
            finished = [
                job
                for job in self._jobs.values()
                if job.state in (JobState.DONE, JobState.FAILED)
            ]
            dropped = finished[: max(len(finished) - keep, 0)]
            for job in dropped:
                del self._jobs[job.id]
            return dropped

    def _move(
        self,
        job_id: str,
        state: JobState,
        *,
        error: str | None = None,
        result: JobResult | None = None,
    ) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            if state not in _NEXT_STATES[job.state]:
                raise InvalidTransition(f"job {job_id}: {job.state} -> {state}")
            moved = replace(job, state=state, error=error, result=result)
            self._jobs[job_id] = moved
            return moved


class JobRunner:
    """Runs jobs one at a time, in submission order.

    BackgroundTasks is not enough: it runs each task as soon as its response is
    sent, in the shared request threadpool, so two uploads would run two
    pipelines at once. Each one holds gigabytes of frames and detector state and
    wants every CPU core. A single-worker executor is the queue and the limit.
    """

    def __init__(self, store: JobStore, models_dir: Path, keep_finished: int) -> None:
        self._store = store
        self._models_dir = models_dir
        self._keep_finished = keep_finished
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="analysis"
        )
        # Only the one worker thread reads or writes this, so it needs no lock.
        self._detectors: Detectors | None = None

    def submit(self, job_id: str) -> None:
        self._executor.submit(self._run, job_id)

    def close(self) -> None:
        # A running pipeline can't be interrupted: the interpreter still waits for it at exit.
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, job_id: str) -> None:
        job = self._store.start(job_id)
        started = time.perf_counter()
        try:
            # Imported here so the app starts, and serves the page, without torch
            # loaded and without weights on disk.
            from tennisvision.calibration import CalibrationError
            from tennisvision.detection import load_detectors
            from tennisvision.pipeline import run
            from tennisvision.video import VideoError

            try:
                if self._detectors is None:
                    # A failed load is not cached: drop the weights in and upload again.
                    self._detectors = load_detectors(self._models_dir)
            except FileNotFoundError:
                logger.exception("job %s failed: model weights missing", job_id)
                outcome: JobResult | str = MISSING_WEIGHTS
            else:
                try:
                    analysis, video_path = run(
                        job.input_path, job.output_path, self._detectors
                    )
                    outcome = JobResult(analysis, video_path)
                except CalibrationError:
                    logger.exception("job %s failed: no court found", job_id)
                    outcome = NO_COURT
                except VideoError:
                    logger.exception("job %s failed: unreadable video", job_id)
                    outcome = UNREADABLE_VIDEO
        except Exception:
            logger.exception("job %s failed", job_id)
            outcome = INTERNAL_ERROR
        # The upload is only an input: free the disk before anyone can see the job
        # finish, so a finished job never still holds it.
        job.input_path.unlink(missing_ok=True)
        # Each finished job keeps its annotated video, so the disk only grows unless
        # old ones go. Make room for this one before it shows as finished.
        for old in self._store.prune(self._keep_finished - 1):
            shutil.rmtree(old.output_path.parent, ignore_errors=True)
        if isinstance(outcome, JobResult):
            self._store.finish(job_id, outcome)
            logger.info("job %s done in %.1f s", job_id, time.perf_counter() - started)
        else:
            self._store.fail(job_id, outcome)
