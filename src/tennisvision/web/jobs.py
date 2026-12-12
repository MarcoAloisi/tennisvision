"""Analysis jobs: one uploaded video, from upload to result.

A job moves queued -> running -> done | failed and never back. The store owns
every transition, so a job can't be done and carry an error, or be queued and
carry a result.
"""

from __future__ import annotations

import logging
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

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.id] = job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(self, job_id: str) -> Job:
        return self._move(job_id, JobState.RUNNING)

    def finish(self, job_id: str, result: JobResult) -> Job:
        return self._move(job_id, JobState.DONE, result=result)

    def fail(self, job_id: str, error: str) -> Job:
        return self._move(job_id, JobState.FAILED, error=error)

    def _move(self, job_id: str, state: JobState, **fields: object) -> Job:
        with self._lock:
            job = self._jobs[job_id]
            if state not in _NEXT_STATES[job.state]:
                raise InvalidTransition(f"job {job_id}: {job.state} -> {state}")
            moved = replace(job, state=state, **fields)
            self._jobs[job_id] = moved
            return moved


class JobRunner:
    """Runs jobs one at a time, in submission order.

    BackgroundTasks is not enough: it runs each task as soon as its response is
    sent, in the shared request threadpool, so two uploads would run two
    pipelines at once. Each one holds gigabytes of frames and detector state and
    wants every CPU core. A single-worker executor is the queue and the limit.
    """

    def __init__(self, store: JobStore, models_dir: Path) -> None:
        self._store = store
        self._models_dir = models_dir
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
            from tennisvision.detection import load_detectors
            from tennisvision.pipeline import run

            if self._detectors is None:
                # A failed load is not cached: drop the weights in and upload again.
                self._detectors = load_detectors(self._models_dir)
            analysis, video_path = run(job.input_path, job.output_path, self._detectors)
        except Exception as exc:
            logger.exception("job %s failed", job_id)
            self._store.fail(job_id, str(exc) or type(exc).__name__)
        else:
            self._store.finish(job_id, JobResult(analysis, video_path))
            logger.info("job %s done in %.1f s", job_id, time.perf_counter() - started)
