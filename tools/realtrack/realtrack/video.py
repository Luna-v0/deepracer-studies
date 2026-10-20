"""Video access: metadata, frame iteration with real timestamps, background median.

Phone videos are variable-frame-rate (the 2026-10 Samsung clips report r_frame_rate=120 and
~30 fps on average), so every per-frame output uses the decoder's presentation timestamp
(CAP_PROP_POS_MSEC), never frame_index / fps.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VideoMeta:
    path: str
    n_frames: int
    width: int
    height: int
    fps: float
    duration_s: float
    start_time: _dt.datetime | None  # local wall clock from the file name (1 s resolution)

    @property
    def name(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]


_NAME_RE = re.compile(r"(20\d{6})_(\d{6})")


def start_time_from_name(path: str) -> _dt.datetime | None:
    """Samsung names clips <YYYYMMDD>_<HHMMSS> at the recording START (checked 2026-10-17:
    the mp4 creation_time tag is the END, = name + duration)."""
    m = _NAME_RE.search(os.path.basename(path))
    if not m:
        return None
    return _dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def open_video(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    return cap


def probe(path: str) -> VideoMeta:
    cap = open_video(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    cap.release()
    if n <= 0 or w <= 0:
        raise RuntimeError(f"unreadable video (no frames): {path}")
    return VideoMeta(path, n, w, h, fps, n / fps, start_time_from_name(path))


def iter_frames(path: str, start_frame: int = 0, stop_frame: int | None = None):
    """Yield (frame_index, t_seconds, frame_bgr) sequentially (decode-forward; seeking a 4K
    H.264 file per frame is far slower than reading through)."""
    cap = open_video(path)
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    i = start_frame
    while True:
        if stop_frame is not None and i >= stop_frame:
            break
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        yield i, t, frame
        i += 1
    cap.release()


def read_frame_at(path: str, t_s: float) -> np.ndarray | None:
    cap = open_video(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t_s) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def background_median(path: str, n_samples: int = 41, width: int | None = 1920) -> np.ndarray:
    """Per-pixel median over evenly spaced frames: removes the car and people moving through
    the frame, leaving the static track. `width` resizes (keeps aspect); None = native."""
    meta = probe(path)
    idxs = np.linspace(0, max(meta.n_frames - 2, 0), n_samples).astype(int)
    cap = open_video(path)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        if width and frame.shape[1] != width:
            frame = cv2.resize(frame, (width, int(round(frame.shape[0] * width / frame.shape[1]))),
                               interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    if len(frames) < 3:
        raise RuntimeError(f"could not sample frames for the background: {path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)
