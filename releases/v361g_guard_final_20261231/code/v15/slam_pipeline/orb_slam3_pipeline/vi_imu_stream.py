"""Timestamp-corrected raw IMU delivery for native ORB-SLAM3 preintegration."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_imu_for_slam(session_dir: Path, *, time_origin_utc_ns: int,
                      time_offset_s: float = 0.) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from slam_pipeline.board_world_calibration import _load_head_imu_utc

    utc, acc, gyro = _load_head_imu_utc(session_dir)
    return (utc - int(time_origin_utc_ns)) / 1e9 - float(time_offset_s), acc, gyro


def missing_intervals(intervals):
    if not len(intervals):
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(intervals > 1.5 * np.median(intervals))


def measured_mask(times, acc, gyro):
    if (times.ndim != 1 or acc.shape != (len(times), 3) or gyro.shape != acc.shape
            or not all(np.isfinite(values).all() for values in (times, acc, gyro))):
        raise ValueError('Invalid IMU sample layout or nonfinite values')
    if len(times) < 2 or np.any(times[1:] < times[:-1]):
        raise ValueError('Insufficient or unordered measured IMU samples')
    duplicates = np.flatnonzero(times[1:] == times[:-1])
    if len(duplicates) and any(not np.array_equal(values[duplicates], values[duplicates + 1])
                               for values in (acc, gyro)):
        raise ValueError('Conflicting IMU samples at identical timestamps')
    return np.r_[True, times[1:] > times[:-1]]


class IMUFrameStream:
    """Consume each real sample once, including one sample at/after the frame boundary."""

    def __init__(self, times: np.ndarray, acc: np.ndarray, gyro: np.ndarray,
                 camera_times: np.ndarray, *, frequency_hz: float):
        times, acc, gyro = np.asarray(times), np.asarray(acc), np.asarray(gyro)
        camera_times = np.asarray(camera_times)
        keep = measured_mask(times, acc, gyro)
        if (camera_times.ndim != 1 or not len(camera_times)
                or not np.isfinite(camera_times).all() or np.any(np.diff(camera_times) <= 0)):
            raise ValueError('Invalid camera or IMU sample layout')
        samples = np.column_stack([acc, gyro, times]).astype(np.float64)
        self.samples = np.ascontiguousarray(samples[keep])
        self.times = self.samples[:, 6]
        self.covered_frames = int(np.searchsorted(camera_times, self.times[-1], side='right'))
        if not self.covered_frames or len(camera_times) - self.covered_frames > 1:
            raise ValueError('IMU does not cover the camera sequence (more than one tail frame missing)')
        self.cursor = max(0, int(np.searchsorted(self.times, camera_times[0] - .1)))
        if self.times[0] >= camera_times[0]:
            raise ValueError('IMU needs a sample before the first camera frame')
        preceding = int(np.searchsorted(self.times, camera_times[0], side='left')) - 1
        self.cursor = min(self.cursor, preceding)
        end = min(len(self.times), int(np.searchsorted(self.times, camera_times[self.covered_frames-1])) + 1)
        intervals = np.diff(self.times[self.cursor:end])
        if not len(intervals):
            raise ValueError('Insufficient measured IMU intervals')
        measured_hz = float(1 / np.median(intervals))
        if not np.isfinite(frequency_hz) or frequency_hz <= 0 or abs(measured_hz / frequency_hz - 1) > .25:
            raise ValueError('IMU frequency differs from the VI settings by more than 25%')
        original_count = len(self.times)
        gaps = missing_intervals(intervals) + self.cursor
        repairs = []
        if len(gaps):
            pieces = []
            start = 0
            for index in gaps:
                left, right = self.samples[index:index + 2]
                count = max(2, round((right[6] - left[6]) * measured_hz))
                pieces.extend([self.samples[start:index+1], np.linspace(left, right, count+1)[1:-1]])
                repairs.append(dict(start_s=float(left[6]), end_s=float(right[6]), inserted=count-1,
                                    gap_ms=float(right[6] - left[6]) * 1000))
                start = index + 1
            pieces.append(self.samples[start:])
            self.samples = np.ascontiguousarray(np.concatenate(pieces))
            self.times = self.samples[:, 6]
            if not np.isfinite(self.samples).all() or not np.all(np.diff(self.times) > 0):
                raise ValueError('Invalid repaired IMU timeline')
        self.last_camera_time = -np.inf
        self.audit = dict(samples=len(self.times), duplicate_samples_removed=int((~keep).sum()),
                          frequency_hz_measured=measured_hz, max_gap_s=float(intervals.max()),
                          excluded_tail_frames=len(camera_times)-self.covered_frames,
                          measured_samples=original_count, interpolated_samples=len(self.times)-original_count,
                          gap_count=len(repairs), gaps_over_100ms=int(np.count_nonzero(intervals > .100000001)),
                          repairs=repairs, delivery='linear interpolation inside bounded gaps, no extrapolation')
        self.warning = None
        self.audit['frequency_warning'] = bool(abs(measured_hz / frequency_hz - 1) > .05)
        if repairs or len(times) != original_count or self.audit['excluded_tail_frames'] or self.audit['frequency_warning']:
            self.warning = dict(code='imu_review', **{key: self.audit[key] for key in (
                'gap_count', 'gaps_over_100ms', 'max_gap_s', 'interpolated_samples',
                'duplicate_samples_removed', 'frequency_warning',
                'excluded_tail_frames', 'frequency_hz_measured')})

    def take(self, camera_time: float) -> np.ndarray:
        if not np.isfinite(camera_time) or camera_time <= self.last_camera_time:
            raise ValueError('Camera timestamps must increase')
        if camera_time > self.times[-1]:
            raise ValueError('Camera frame lacks terminal IMU coverage')
        end = min(len(self.times), int(np.searchsorted(self.times, camera_time, side='left')) + 1)
        batch = self.samples[self.cursor:end]
        if len(batch) < 2:
            raise ValueError('Insufficient new IMU samples for frame preintegration')
        self.cursor = end
        self.last_camera_time = camera_time
        return batch
