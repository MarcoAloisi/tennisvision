"""Analyse one video from the command line: python -m tennisvision point.mp4"""

import argparse
import logging
from pathlib import Path

from tennisvision.detection import load_detectors
from tennisvision.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(prog="tennisvision", description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("annotated.mp4"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    analysis, written = run(args.video, args.output, load_detectors(args.models))
    print(f"Annotated video: {written}")
    for stats in analysis.stats.values():
        print(stats)
    for shot in analysis.shots:
        print(shot)


if __name__ == "__main__":
    main()
