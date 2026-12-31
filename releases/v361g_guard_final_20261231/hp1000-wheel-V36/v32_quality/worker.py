from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / 'v31_batch'), str(BASE / 'v29_gait')]
STAGE, OUTPUT, FRESH, RAW = sys.argv[1:5]
SOURCE = Path(FRESH) / 'processed' / os.environ['S']
LIP_ONLY = not (SOURCE / 'fused_pre_ik.pt').is_file()
HAND = Path(OUTPUT) / 'disabled' if LIP_ONLY else Path(FRESH) / 'vidi' / SOURCE.name
os.environ.update(T=str(SOURCE), OUT=str(HAND), EGOGARMENT_SESSIONS_ROOT=RAW,
                  EGOGARMENT_PROCESSED_ROOT=str(SOURCE.parent))

import anchor
import audit
import process
from profile36 import resolve
from height import assess
from motion import blocks


@lru_cache(maxsize=1)
def skeleton():
    betas = resolve(Path(RAW) / SOURCE.name, SOURCE, os.environ['EGOGARMENT_SMPL_BETA_PROFILE'],
                    Path(os.environ['ENGINE']))
    return anchor.skeleton(betas)


def validate():
    ticks, prefix, _ = process.timeline()
    _, raw_utc, _ = anchor.head_imu._load_session_frame_clock(anchor.RAW / SOURCE.name)
    if len(ticks) > len(raw_utc) or np.max(abs(raw_utc[:len(ticks)] - ticks)) > 512:
        raise ValueError('SLAM clock does not match raw exposures')
    if os.environ['EGOGARMENT_SMPL_BETA_PROFILE'] == 'record':
        original = np.load(Path(FRESH) / 'clock.npy')
        if (original.dtype != np.int64 or original.shape != raw_utc.shape or not (np.diff(original) > 0).all()
                or np.max(abs(original - raw_utc)) > 512 or not np.array_equal(original[:len(ticks)], ticks)):
            raise ValueError('Record exposure clock differs from capture or SLAM')
    if not json.loads((SOURCE / 'stereo_calibration_selfcheck.json').read_text())['passed']:
        raise ValueError('Rejected stereo calibration')
    depth_clock = np.load(SOURCE / 'release/depth_full_float32.h5.utc.npy')
    if (len(raw_utc) != prefix + len(depth_clock) or not np.all(np.diff(raw_utc) > 0)
            or np.max(np.abs(raw_utc[prefix:] - depth_clock)) > 512):
        raise ValueError('Depth clock does not match the raw formal exposures')
    clock = anchor.load(SOURCE / 'timestamps_utc_ns_lip.pt').numpy()
    pose = anchor.load(SOURCE / 'pose_base_lip.pt')
    if pose.shape != (len(clock), 24, 3, 3) or not np.isfinite(pose.numpy()).all() or not (np.diff(clock) > 0).all():
        raise ValueError('Incompatible LIP pose or time axis')
    if not LIP_ONLY:
        fused = anchor.load(SOURCE / 'fused_pre_ik.pt')
        np.testing.assert_allclose(fused['base_local'].numpy(), pose.numpy(), atol=1.e-5)
        if fused['fused_local'].shape != pose.shape or fused['hand_pose'].shape != (len(clock), 2, 15, 3, 3):
            raise ValueError('Incompatible fused pose')
        for name in ('fused_local', 'hand_pose'):
            if not np.isfinite(fused[name].numpy()).all():
                raise ValueError('Nonfinite upstream ' + name)
    return dict(exposures=len(raw_utc), tracked_clock=len(ticks), prefix=prefix, lip=len(clock))


def lip_input():
    import torch

    original = anchor.load

    def load(path):
        if path == SOURCE / 'fused_pre_ik.pt':
            pose = original(SOURCE / 'pose_base_lip.pt')
            return dict(fused_local=pose, hand_pose=torch.eye(3).expand(len(pose), 2, 15, 3, 3))
        return original(path)

    anchor.load = load


def sample(track):
    import h5py
    from height_probe import plane_height

    path = SOURCE / 'release/depth_full_float32.h5'
    utc = np.load(str(path) + '.utc.npy')
    filled = np.load(str(path) + '.filled.npy')
    video = track['video_frame_index']
    np.testing.assert_array_equal(utc[video] - utc[0], track['formal_ns'])
    if not (np.diff(utc) > 0).all() or filled.shape != utc.shape:
        raise ValueError('Invalid depth clock')
    intrinsic = json.loads((SOURCE / 'stereo_calibration.json').read_text())['rectification']['camera_matrix']
    vertical, horizontal = np.mgrid[:600:8, :960:8]
    rays = np.stack((horizontal, vertical, np.ones_like(horizontal)), -1) @ np.linalg.inv(intrinsic).T
    indices = np.concatenate([np.arange(block.start, block.stop, 15) for block in blocks(track)])
    planes = np.full(len(indices), np.nan)
    with h5py.File(path) as data:
        if data.attrs['unit'] != 'm' or data['depth'].shape != (len(utc), 600, 960):
            raise ValueError('Invalid depth dimensions or units')
        for slot, index in enumerate(indices):
            frame = video[index]
            if filled[frame] and abs(utc[frame] - track['timestamps_utc_ns'][index]) <= 20000000:
                planes[slot] = plane_height(data['depth'][frame], rays, track['before_support'][index, :3, :3])
    return np.column_stack([indices, planes, track['before_support'][indices, 1, 3], track['relative_height'][indices]])


def heights(output):
    with np.load(output.parent / 'final/smplh.npz') as data:
        track = dict(data)
    layers = None
    reason = None
    try:
        layers = sample(track)
    except (OSError, KeyError, ValueError, IndexError, AssertionError, ImportError) as error:
        reason = type(error).__name__ + ': ' + str(error)[:220]
    evidence = assess(track, layers)
    np.savez_compressed(output / 'height.npz', **evidence)
    counts = dict(Counter(evidence['evidence'].tolist()))
    covered = int(np.isfinite(evidence['height_m']).sum())
    return dict(status='SUCCESS' if covered else 'DEGRADED', counts=counts, covered=covered,
                valid=int(track['tracking_valid'].sum()), depth_issue=reason,
                planes=int(np.isfinite(evidence['plane_m']).sum()))


def main(output):
    anchor.RAW = Path(RAW)
    status = output / 'status.json'
    if STAGE == 'height':
        stats = heights(output)
    elif STAGE == 'audit':
        audit.main(output, skeleton())
        stats = json.loads(status.read_text())
    else:
        checks = validate() if STAGE == 'prepare' else {}
        if LIP_ONLY:
            lip_input()
        process.main(STAGE, output, skeleton())
        stats = dict(json.loads(status.read_text()), **checks)
    stats['body_input'] = 'LIP_ONLY' if LIP_ONLY else 'FUSED'
    status.write_text(json.dumps(stats, allow_nan=False))


if __name__ == '__main__':
    main(Path(OUTPUT))
