"""Video file I/O: stream frames in, write a browser-playable file out.

Nothing here holds more than one frame in memory, so clip length is bounded by
disk, not RAM.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from tennisvision.domain import VideoMeta

# Tried in order; the first one this OpenCV build can open wins. VP9 in WebM plays
# in every current browser and is writable by the ffmpeg inside the opencv wheel.
# H.264 comes second for builds that ship it: the wheel cannot load its openh264
# encoder (a separate Cisco binary), so avc1 fails here. mp4v/XVID are deliberately
# absent: they write fine but no browser plays them, which fails silently in the UI.
_BROWSER_CODECS = (("VP90", ".webm"), ("avc1", ".mp4"))


class VideoError(ValueError):
    """The file exists but is not a video this OpenCV build can read."""


def read_meta(path: Path) -> VideoMeta:
    """Frame rate, size and frame count. Raises VideoError if OpenCV cannot read it."""
    cap = _open(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            # Some containers (live-style webm, truncated files) carry no frame count.
            count = _count_frames(cap)
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        raise VideoError(f"{path} does not report a frame rate")
    if width <= 0 or height <= 0 or count <= 0:
        raise VideoError(f"{path} has no decodable video frames")
    return VideoMeta(fps=fps, width=width, height=height, frame_count=count)


def iter_frames(path: Path) -> Iterator[np.ndarray]:
    """Yield BGR frames one at a time. Errors surface on the first iteration."""
    cap = _open(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def write_video(path: Path, frames: Iterable[np.ndarray], meta: VideoMeta) -> Path:
    """Write frames to a browser-playable file and return the path actually written.

    The extension of `path` is replaced to match the container the codec needs.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    writer, target = _open_writer(path, meta)
    written = 0
    try:
        for frame in frames:
            if frame.shape != (meta.height, meta.width, 3):
                raise ValueError(
                    f"frame {written} has shape {frame.shape}, "
                    f"expected {(meta.height, meta.width, 3)}"
                )
            writer.write(frame)
            written += 1
        if written == 0:
            raise ValueError("no frames to write")
    except BaseException:
        writer.release()
        target.unlink(missing_ok=True)
        raise
    writer.release()
    return target


def _open(path: Path) -> cv2.VideoCapture:
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoError(f"cannot decode {path} as video")
    return cap


def _count_frames(cap: cv2.VideoCapture) -> int:
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    count = 0
    while cap.grab():
        count += 1
    return count


def _open_writer(path: Path, meta: VideoMeta) -> tuple[cv2.VideoWriter, Path]:
    for fourcc, suffix in _BROWSER_CODECS:
        target = path.with_suffix(suffix)
        writer = cv2.VideoWriter(
            str(target),
            cv2.VideoWriter.fourcc(*fourcc),
            meta.fps,
            (meta.width, meta.height),
        )
        if writer.isOpened():
            return writer, target
        writer.release()
    tried = ", ".join(f"{fourcc} ({suffix})" for fourcc, suffix in _BROWSER_CODECS)
    raise RuntimeError(
        f"this OpenCV build cannot write a browser-playable video; tried {tried}"
    )
