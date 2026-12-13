"""What the API sends to clients. Separate from the domain types so the JSON
stays stable when the analysis internals change."""

from pydantic import BaseModel

from tennisvision.domain import Shot, Side
from tennisvision.web.jobs import Job, JobState


class PlayerStatsResponse(BaseModel):
    distance_m: float
    max_speed_kmh: float
    avg_speed_kmh: float
    shots: int
    avg_shot_speed_kmh: float | None


class ShotResponse(BaseModel):
    hitter: Side
    start_s: float  # when the ball leaves the hitter's racket, in video time
    end_s: float
    distance_m: float
    speed_kmh: float


class ResultResponse(BaseModel):
    video_url: str
    duration_s: float
    fps: float
    stats: dict[Side, PlayerStatsResponse]
    shots: list[ShotResponse]


class JobResponse(BaseModel):
    id: str
    status: JobState
    error: str | None = None  # set when failed
    result: ResultResponse | None = None  # set when done


def _shot_response(shot: Shot, fps: float) -> ShotResponse:
    return ShotResponse(
        hitter=shot.hitter,
        start_s=shot.start_frame / fps,
        end_s=shot.end_frame / fps,
        distance_m=shot.distance_m,
        speed_kmh=shot.speed_kmh,
    )


def job_response(job: Job, video_url: str) -> JobResponse:
    result = None
    if job.result is not None:
        analysis = job.result.analysis
        result = ResultResponse(
            video_url=video_url,
            duration_s=analysis.meta.duration_s,
            fps=analysis.meta.fps,
            stats={
                side: PlayerStatsResponse.model_validate(stats, from_attributes=True)
                for side, stats in analysis.stats.items()
            },
            shots=[_shot_response(s, analysis.meta.fps) for s in analysis.shots],
        )
    return JobResponse(id=job.id, status=job.state, error=job.error, result=result)
