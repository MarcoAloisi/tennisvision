"""Runtime configuration, read once from the environment."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Self

MIB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path  # uploads and annotated videos, one sub-folder per job
    models_dir: Path  # detector weights
    max_upload_bytes: int  # whole request body: the video plus multipart framing
    max_active_jobs: int = 3  # queued plus running; past this uploads get a 429

    @classmethod
    def from_env(cls) -> Self:
        return cls(
            data_dir=Path(os.environ.get("TENNISVISION_DATA_DIR", "data")).resolve(),
            models_dir=Path(
                os.environ.get("TENNISVISION_MODELS_DIR", "models")
            ).resolve(),
            max_upload_bytes=int(os.environ.get("TENNISVISION_MAX_UPLOAD_MB", "500"))
            * MIB,
            max_active_jobs=int(os.environ.get("TENNISVISION_MAX_ACTIVE_JOBS", "3")),
        )
