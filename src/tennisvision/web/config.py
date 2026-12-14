"""Runtime configuration, read once from TENNISVISION_* environment variables.

pydantic-settings parses and validates them at startup: a typo such as
TENNISVISION_MAX_UPLOAD_MB=abc, or a 0 that would reject every upload, stops the app
with a message naming the variable instead of failing on the first request.
"""

from pathlib import Path

from pydantic import PositiveInt, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIB = 1024 * 1024


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TENNISVISION_", frozen=True)

    data_dir: Path = Path("data")  # uploads and annotated videos, one folder per job
    models_dir: Path = Path("models")  # detector weights
    max_upload_mb: PositiveInt = (
        500  # whole request body: the video plus multipart framing
    )
    max_active_jobs: PositiveInt = 3  # queued plus running; past this uploads get a 429
    max_finished_jobs: PositiveInt = (
        20  # older finished jobs and their videos are deleted
    )

    @field_validator("data_dir", "models_dir")
    @classmethod
    def _absolute(cls, path: Path) -> Path:
        return path.resolve()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * MIB
