"""Ephemeral Step 09 -> 11 cache. Only hand clips, never stereo depth inputs."""
from __future__ import annotations

from collections import deque
import hashlib
import json
import os
from pathlib import Path
from queue import Full, Queue
import shutil
import sys
import tempfile
from threading import Thread

import cv2
import numpy as np

from data.data_process.fisheye_intrinsics import physical_eye_for_half

WINDOW, WARMUP = 3613, 48


def enabled():
    return (os.environ.get("EGOGARMENT_HAND_DETECTOR", "vidihand2") == "vidihand2"
            and os.environ.get("EGOGARMENT_SHARE_HAND_RECTIFICATION", "1") == "1")


def windows(n):
    start = 0
    while start < n:
        first = max(0, start - WARMUP)
        end = min(first + WINDOW, n)
        yield first, start, end
        start = end


def _writer(clip, size, fps):
    runtime = Path(os.environ.get("EGOGARMENT_VIDIHAND2_ROOT",
                                  Path(__file__).resolve().parents[2] / ".vidihand2"))
    pkg = str(runtime / "pkg")
    sys.path.insert(0, pkg)
    try:
        import imageio_ffmpeg
    finally:
        sys.path.remove(pkg)
    return imageio_ffmpeg.write_frames(
        str(clip), size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p", macro_block_size=1, quality=None,
        output_params=["-crf", "12", "-threads", "3", "-preset", "veryfast"])


def encode_windows(frames, count, size, fps, directory):
    """Both routes use exactly the same BGR inputs, window boundaries and codec."""
    history = deque(maxlen=WARMUP)
    for first, start, end in windows(count):
        clip = directory / f"{first}_{end}.mp4"
        writer = _writer(clip, size, fps)
        writer.send(None)
        try:
            for frame in history:
                writer.send(frame)
            for _ in range(start, end):
                frame = next(frames)
                writer.send(frame)
                history.append(frame)
        finally:
            writer.close()
        yield clip


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _location(output, video, cal, rows, half, eye):
    axis = np.array([(r["video_frame_index"], r["utc_ns"]) for r in rows], dtype="<i8")
    stat = video.stat()
    info = [str(video.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
            half, eye, cal, hashlib.sha256(axis.tobytes()).hexdigest(),
            WINDOW, WARMUP, cv2.__version__, _sha(Path(__file__))]
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return output / (".step09_hand_" + key)


def cached_clips(ctx, rows, cal, eye):
    """Validate the complete set before any GPU work. Never combine partial sources."""
    if not enabled():
        return None
    try:
        root = _location(ctx["stereo_path"].parent, ctx["video_path"], cal,
                         rows, ctx["half_index"], eye)
        if not root.is_dir():
            return None
        meta = json.loads((root / "ready.json").read_text())
        fps = float(meta["fps"])
        paths = [root / f"{a}_{b}.mp4" for a, _, b in windows(len(rows))]
        if (meta["key"] != root.name or not np.isfinite(fps) or fps <= 0
                or meta["clock"] != hashlib.sha256(f"{root.name}:{fps}".encode()).hexdigest()
                or [_sha(p) for p in paths] != meta["sha256"]):
            raise ValueError("hand clip manifest mismatch")
        return fps, paths
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"[ViDiHand2] invalid rectification cache, using raw video: {exc}", flush=True)
        return None


class HandClipWriter:
    """Best effort. A slow encoder must not change SLAM frame selection or stop tracking."""
    def __init__(self, output, video, cal, rows, half, fps):
        self.eye = physical_eye_for_half(cal, half)
        self.root = _location(output, video, cal, rows, half, self.eye)
        self.size = tuple(cal["rectification"]["output_size"])
        self.fps = fps
        self.first = int(rows[0]["video_frame_index"])
        self.count = len(rows)
        self.aborted = False
        self.queue = Queue(maxsize=48)
        self.thread = Thread(target=self._encode, name="step09-hand-clip", daemon=True)
        self.thread.start()

    def submit(self, index, left, right):
        if self.aborted or index < self.first or not self.thread.is_alive():
            return
        try:
            # The C++ tracker may retain or mutate its input after this call.
            image = left if self.eye == "left" else right
            self.queue.put_nowait((index, image.copy()))
        except (Full, MemoryError):
            self.aborted = True

    def close(self):
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except Full:
                continue
        self.thread.join()

    def _frames(self):
        for i in range(self.first, self.first + self.count):
            item = self.queue.get()
            if self.aborted or item is None or item[0] != i:
                raise ValueError(f"slow encoder or incomplete frame sequence at {i}")
            if (i - self.first) % 128 == 0 and shutil.disk_usage(self.root.parent).free < (2 << 30):
                raise OSError("low disk space")
            yield item[1]

    def _encode(self):
        try:
            if self.root.exists():
                return
            # Publish a complete directory in one rename. Partial writes are private.
            with tempfile.TemporaryDirectory(dir=self.root.parent, prefix=".hand_tmp_") as tmp:
                stage = Path(tmp) / "clips"
                stage.mkdir()
                hashes = []
                clips = encode_windows(self._frames(), self.count, self.size, self.fps, stage)
                for clip, (first, _, end) in zip(clips, windows(self.count)):
                    cap = cv2.VideoCapture(str(clip))
                    try:
                        if (not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) != end-first
                                or (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != self.size):
                            raise ValueError("incomplete encoded clip")
                    finally:
                        cap.release()
                    hashes.append(_sha(clip))
                clock = hashlib.sha256(f"{self.root.name}:{self.fps}".encode()).hexdigest()
                meta = dict(key=self.root.name, fps=self.fps, sha256=hashes, clock=clock)
                (stage / "ready.json").write_text(json.dumps(meta))
                stage.rename(self.root)
                print(f"[slam] shared {self.count} rectified frames ({self.eye})", flush=True)
        except Exception as exc:
            print(f"[slam] skipped optional hand clip cache: {exc}", flush=True)
