"""Selective MJPEG decode for the calibration MKV, preserving source frame indices."""
from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterator

import cv2
import numpy as np

_MAX_SPOOL_BYTES = 1 << 30


class SelectionUnavailable(RuntimeError):
    """Retry the entire detection pass with the ordinary sequential reader."""


def _copy_packets(path: Path, indices: set[int], expected: int, spool) -> None:
    # Demux the complete stream. CAP_PROP_FRAME_COUNT and time seeks are unreliable
    # on these MKVs. A selected image must have exactly one independent packet.
    raw = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_FORMAT, -1])
    try:
        if (not raw.isOpened() or raw.get(cv2.CAP_PROP_FORMAT) != -1
                or raw.get(cv2.CAP_PROP_FOURCC) != cv2.VideoWriter_fourcc(*"MJPG")):
            raise SelectionUnavailable("FFmpeg raw MJPEG packets unavailable")
        count = 0
        while True:
            ok, buf = raw.read()
            if not ok:
                break
            packet = memoryview(buf).cast("B")
            if packet[:2] != b"\xff\xd8" or packet[-2:] != b"\xff\xd9":
                raise SelectionUnavailable(f"incomplete JPEG packet {count}")
            if count in indices:
                if spool.tell() + len(packet) > _MAX_SPOOL_BYTES:
                    raise SelectionUnavailable("selected MJPEG exceeds spool limit")
                spool.write(packet)
            count += 1
        if count != expected:
            raise SelectionUnavailable(f"packet count {count}, expected {expected}")
    finally:
        raw.release()


def selected_mjpeg(
    path: Path, expected: int, wanted: set[int],
) -> Iterator[tuple[int, np.ndarray]]:
    """Decode only requested packets in order with the same FFmpeg BGR conversion."""
    if not wanted or min(wanted) < 0 or max(wanted) >= expected:
        raise SelectionUnavailable("empty or out-of-range frame selection")
    try:
        with NamedTemporaryFile(suffix=".mjpg") as spool:
            _copy_packets(path, wanted, expected, spool)
            spool.flush()
            # imdecode uses a different JPEG color conversion. Keep FFmpeg here.
            cap = cv2.VideoCapture(spool.name, cv2.CAP_FFMPEG)
            try:
                if not cap.isOpened():
                    raise SelectionUnavailable("could not open selected packets")
                for index in sorted(wanted):
                    ok, frame = cap.read()
                    if not ok:
                        raise SelectionUnavailable(f"could not decode frame {index}")
                    yield index, frame
                if cap.grab():
                    raise SelectionUnavailable("extra frame in selected packets")
            finally:
                cap.release()
    except (OSError, cv2.error, TypeError, ValueError) as exc:
        raise SelectionUnavailable(str(exc)) from exc
