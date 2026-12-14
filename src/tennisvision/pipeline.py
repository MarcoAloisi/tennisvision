"""The whole analysis: detect, interpret, draw.

The video is read twice, streaming both times: once to detect, once to draw.
Holding every frame in memory between the two passes would cost ~2.6 GB per
minute of 720p video, re-decoding costs a few seconds.
"""

from pathlib import Path

from tennisvision.analytics import analyze
from tennisvision.detection import Detectors, detect
from tennisvision.domain import Analysis
from tennisvision.render import render
from tennisvision.video import iter_frames, write_video


def run(
    video_path: Path, output_path: Path, detectors: Detectors
) -> tuple[Analysis, Path]:
    """Detect, analyse and render one point. Returns the analysis and the path of the
    annotated video, whose extension the codec chooses."""
    analysis = analyze(detect(video_path, detectors))
    written = write_video(
        output_path, render(iter_frames(video_path), analysis), analysis.meta
    )
    return analysis, written
