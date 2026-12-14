"""Analyse one video from the command line: tennisvision point.mp4"""

import argparse
import logging
from pathlib import Path

from tennisvision.calibration import CalibrationError
from tennisvision.detection import load_detectors
from tennisvision.domain import Analysis
from tennisvision.pipeline import run
from tennisvision.video import VideoError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tennisvision", description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("annotated"),
        help="output path; the extension is set by the codec (.webm or .mp4)",
    )
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    try:
        analysis, written = run(args.video, args.output, load_detectors(args.models))
    except (FileNotFoundError, VideoError, CalibrationError) as error:
        parser.exit(1, f"tennisvision: error: {error}\n")
    print(f"Annotated video: {written}")
    print(summary(analysis))


def summary(analysis: Analysis) -> str:
    lines = ["player  distance  top speed  shots  avg shot"]
    for side, s in analysis.stats.items():
        shot = (
            "-" if s.avg_shot_speed_kmh is None else f"{s.avg_shot_speed_kmh:.0f} km/h"
        )
        lines.append(
            f"{side.value:6}  {s.distance_m:6.1f} m  {s.max_speed_kmh:5.1f} km/h"
            f"  {s.shots:5}  {shot}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
