import os
from pathlib import Path
import runpy
import shutil
import sys

import numpy as np

import adaptive
from model36 import ASSETS
from stage import NAS, configure, digest, read


folder = Path(os.environ['V27_FRESH'])
job = read(folder / 'job.json')
task = sys.argv[1]
sys.argv = [sys.argv[0]]
raw, processed, setup = configure(job, folder, task)
if (raw.resolve() != NAS / job['relative'] or raw.resolve() != Path(os.environ['V27_CAPTURE'])
        or not setup):
    raise ValueError('Unexpected NAS source or board')
scripts = Path(__file__).resolve().parent
orb = processed / 'orbslam3'


def execute(name):
    runpy.run_path(str(scripts / (name + '.py')), run_name='__main__')


if task == 'precheck':
    from slam_pipeline.board_world_calibration import _load_head_imu_utc

    frames = np.load(folder / 'clock.npy')[:read(folder / 'input.json')['prefix']]
    ticks, acceleration, gyro = _load_head_imu_utc(raw)
    if (len(frames) < 2 or not (np.diff(frames) > 0).all() or not (np.diff(ticks) > 0).all()
            or not np.isfinite(np.column_stack([ticks, acceleration, gyro])).all()):
        raise ValueError('Invalid calibration camera or head IMU timeline')
    intervals = np.diff(ticks[(ticks >= frames[0]) & (ticks <= frames[-1])]) / 1e9
    print('VI_PREFIX', len(intervals), 'intervals, over 10 ms:', int((intervals > .01).sum()),
          'max_ms:', float(intervals.max() * 1000) if len(intervals) else None, flush=True)
    if len(intervals) < 100 or intervals.max() > .01:
        adaptive.write(processed / 'vi_exclusion.json', dict(session=raw.name, reason='prefix_gap_or_insufficient_samples'))
elif task == 'calibration':
    adaptive.runtime()
    from data.data_process import session_device_matching as devices

    if os.environ.get('V36_PACKAGES_ROOT'):
        devices.PACKAGES_ROOT = Path(os.environ['V36_PACKAGES_ROOT']).resolve(strict=True)
        if not devices._packages():
            raise ValueError('Configured calibration directory has no complete packages')
    print('PROFESSIONAL_PACKAGES', [path.name for path in devices._packages()], flush=True)
    geometry = adaptive.select(raw, processed)
    meta = read(folder / 'input.json')
    if meta['left'] != job['left'] or geometry['original_left'] != job['left']:
        raise ValueError('Original NAS layout changed')
    meta.update(original_left=job['left'], left=geometry['left'])
    adaptive.write(folder / 'input.json', meta)
elif task == 'source':
    if (read(raw / 'Parameter/smpl_body_shape.json')['model_asset'] != ASSETS[job['gender']]
            or digest(raw / 'stereo.mkv') != job['video_sha256']):
        raise ValueError('Unexpected SMPL model or NAS video digest')
    print('NAS_VIDEO_VERIFIED')
elif task == 'validate':
    from data.data_process.frames_synced import load_frames_synced

    rows, prefix = load_frames_synced(raw, apply_pipeline_window=False)
    clock = np.array([int(row['utc_ns']) for row in rows], dtype=np.int64)
    np.testing.assert_array_equal(clock, np.load(folder / 'clock.npy'))
    meta = read(folder / 'input.json')
    hands = folder / 'vidi' / raw.name
    info = read(hands / 'input.json')
    geometry = read(processed / 'geometry.json')
    if (prefix != info['prefix'] or len(clock) - prefix != info['frames'] or
            meta['original_left'] != job['left'] or geometry['original_left'] != job['left'] or
            meta['left'] != geometry['left'] or geometry['calibration_sha256'] != info['calibration_sha256'] or
            geometry['session'] != raw.name or info['session'] != raw.name or
            read(raw / 'Parameter/smpl_body_shape.json')['model_asset'] != ASSETS[job['gender']] or
            abs((clock[-1] - clock[0]) / 1e9 - job['seconds']) > 2 or not np.all(np.diff(clock) > 0) or
            digest(hands / 'mano.npz') != info['model_sha256'] or
            digest(processed / 'stereo_calibration.json') != info['calibration_sha256'] or
            (raw / 'stereo.mkv').stat().st_size != meta['video_bytes']):
        raise ValueError('NAS/cache identity mismatch')
    with np.load(hands / 'mano.npz') as data:
        np.testing.assert_array_equal(data['utc'], clock[prefix:])
    print('NAS_OK', len(clock), prefix, (clock[-1] - clock[prefix]) / 1e9)
elif task == 'track':
    adaptive.track(raw, processed)
    print('SLAM_MODE', read(orb / 'slam_metadata.json')['sensor'])
elif task in ('fusion', 'verify_fusion'):
    import torch

    if task == 'fusion':
        sys.path.insert(0, os.environ['V8'] + '/src')
        execute('fusion')
    fused = torch.load(processed / 'fused.pt', map_location='cpu', weights_only=False)
    source = fused['source']
    if source['fingers'] != 'vidihand2_mano_hand_pose' or Path(source['input_dir']).resolve() != processed.resolve():
        raise ValueError('Fusion source mismatch')
    reference = read(processed / 'camera_smpl_calibration.json')['smpl_foot_reference']
    shape = read(raw / 'Parameter/smpl_body_shape.json')
    if reference['smpl_beta_profile'] != job['record'] or Path(reference['model_path']).name != shape['model_asset']:
        raise ValueError('Calibration body profile mismatch')
    np.testing.assert_allclose(reference['smpl_betas'], shape['betas'], atol=1e-6, rtol=0)
    if 'smpl_betas' in fused:
        np.testing.assert_allclose(fused['smpl_betas'].numpy(), shape['betas'], atol=1e-6, rtol=0)
    clock = torch.load(processed / 'timestamps_utc_ns_lip.pt', map_location='cpu', weights_only=False)
    if not torch.all(clock.diff() > 0):
        raise ValueError('Non-increasing body timestamps')
    original = torch.load(processed / 'fused_pre_ik.pt', map_location='cpu', weights_only=False, mmap=True)
    for name, dims in [('fused_local', (24, 3, 3)), ('hand_pose', (2, 15, 3, 3))]:
        values = fused[name]
        if values.shape != (len(clock), *dims) or not torch.isfinite(values).all() or not torch.equal(values, original[name]):
            raise ValueError('Incomplete or inconsistent fusion: ' + name)
    temp = processed / 'fused_pre_ik.pt.partial'
    shutil.copyfile(processed / 'fused.pt', temp)
    temp.replace(processed / 'fused_pre_ik.pt')
    print('FUSION_VERIFIED', job['record'], len(clock), 'body profile, calibration, pose and hand tensors')
else:
    raise ValueError(task)
