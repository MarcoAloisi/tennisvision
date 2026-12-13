from pathlib import Path

import cv2
import numpy as np
import pytest

from tennisvision.domain import VideoMeta
from tennisvision.video import iter_frames, read_meta, write_video

W, H, N = 160, 120, 30
FPS = 24.0  # deliberately not 25: the fps must come from the file
ORANGE = (0, 200, 255)  # BGR
BROWSER_FOURCCS = {"VP90", "VP80", "avc1", "H264"}


def synthetic_frames() -> list[np.ndarray]:
    frames = []
    for i in range(N):
        frame = np.full((H, W, 3), 30, np.uint8)
        cv2.circle(frame, (10 + 4 * i, H // 2), 8, ORANGE, -1)
        frames.append(frame)
    return frames


def fourcc_of(path: Path) -> str:
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    return "".join(chr((code >> (8 * k)) & 0xFF) for k in range(4))


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    # Written with cv2 directly (MJPG always works) so the reader tests do not
    # depend on write_video.
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for frame in synthetic_frames():
        writer.write(frame)
    writer.release()
    return path


def test_read_meta_reports_what_is_in_the_file(clip: Path):
    meta = read_meta(clip)
    assert meta.fps == FPS
    assert (meta.width, meta.height) == (W, H)
    assert meta.frame_count == N


def test_iter_frames_streams_every_frame_as_bgr(clip: Path):
    frames = iter_frames(clip)
    first = next(frames)
    assert first.shape == (H, W, 3)
    assert first.dtype == np.uint8
    count = 1 + sum(1 for _ in frames)
    assert count == N
    # The orange disc centred at (10, H // 2) must keep its channel order.
    b, g, r = (int(v) for v in first[H // 2, 10])
    assert b < 60 and r > 200 and 140 < g < 255


def test_write_video_round_trips_through_a_browser_codec(clip: Path, tmp_path: Path):
    meta = read_meta(clip)
    written = write_video(tmp_path / "out.avi", iter_frames(clip), meta)

    assert written.suffix in {".webm", ".mp4"}  # the .avi we asked for was replaced
    assert written.is_file()
    assert fourcc_of(written) in BROWSER_FOURCCS

    back = read_meta(written)
    assert back.fps == pytest.approx(meta.fps)
    assert (back.width, back.height, back.frame_count) == (W, H, N)

    original = next(iter_frames(clip)).astype(int)
    decoded = next(iter_frames(written)).astype(int)
    assert np.abs(original - decoded).mean() < 8  # lossy codec, same picture


def test_write_video_creates_missing_directories(clip: Path, tmp_path: Path):
    target = tmp_path / "nested" / "dir" / "out.webm"
    written = write_video(target, iter_frames(clip), read_meta(clip))
    assert written.is_file()


def test_write_video_rejects_a_frame_of_the_wrong_size_and_leaves_no_file(
    tmp_path: Path,
):
    meta = VideoMeta(fps=FPS, width=W, height=H, frame_count=2)
    frames = [np.zeros((H, W, 3), np.uint8), np.zeros((H + 2, W, 3), np.uint8)]
    with pytest.raises(ValueError, match="frame 1"):
        write_video(tmp_path / "bad.webm", frames, meta)
    assert list(tmp_path.glob("bad.*")) == []


def test_write_video_rejects_an_empty_stream(tmp_path: Path):
    meta = VideoMeta(fps=FPS, width=W, height=H, frame_count=0)
    with pytest.raises(ValueError):
        write_video(tmp_path / "empty.webm", [], meta)
    assert list(tmp_path.glob("empty.*")) == []


def test_missing_file_raises_instead_of_returning_nothing(tmp_path: Path):
    missing = tmp_path / "nope.mp4"
    with pytest.raises(FileNotFoundError):
        read_meta(missing)
    with pytest.raises(FileNotFoundError):
        next(iter_frames(missing))


def test_a_file_that_is_not_a_video_raises_value_error(tmp_path: Path):
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is not a video")
    with pytest.raises(ValueError):
        read_meta(fake)
    with pytest.raises(ValueError):
        next(iter_frames(fake))
