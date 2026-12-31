import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from data import data_process

if Path(__file__).resolve().parent.name == 'adapter':
    bundled = Path(__file__).resolve().parents[2] / 'v29_gait/v27_source_20261229/support/raw5/smpl_opt_v3/engine/data/data_process'
    data_process.__path__.insert(0, str(bundled.resolve(strict=True)))

import observations_v8 as adapter
from data.data_process.frames_synced import load_frames_synced
from data.data_process import head_imu, head_imu_process, head_imu_slam_drift_align
from EgoGarment.real_stage_a import fuse_recording
from EgoGarment.stage_a import config
from EgoGarment.stage_a.noise import temporal_so3_confidence


def fit_mount_twist(sensed, visual, up, blocks):
    up = up / np.linalg.norm(up)
    horizontal = sensed - (sensed @ up)[:, None] * up
    target = visual - (visual @ up)[:, None] * up
    magnitude = np.linalg.norm(horizontal, axis=1)
    active = (magnitude > np.deg2rad(1.5)) & (magnitude < np.deg2rad(25.))
    active &= np.abs(np.linalg.norm(target, axis=1) - magnitude) < .35 * magnitude
    active &= np.abs((sensed - visual) @ up) < np.deg2rad(1.5)
    train = active & (blocks % 3 != 2)
    test = active & ~train
    info = dict(train=int(train.sum()), holdout=int(test.sum()), accepted=False)
    if train.sum() < 40 or test.sum() < 15 or np.unique(blocks[test]).size < 2:
        return None, info
    cosine = (horizontal[train] * target[train]).sum(1)
    sine = np.cross(horizontal[train], target[train]) @ up
    delta = np.arctan2(sine, cosine)
    center = np.angle(np.exp(1j * delta).mean())
    angle = center + np.median(np.angle(np.exp(1j * (delta - center))))
    turn = Rotation.from_rotvec(up * angle).as_matrix()
    before = np.degrees(np.linalg.norm(sensed[test] - visual[test], axis=1))
    after = np.degrees(np.linalg.norm(sensed[test] @ turn.T - visual[test], axis=1))
    info.update(twist_deg=float(np.degrees(angle)), before_deg=np.percentile(before, [50,90]).tolist(),
                after_deg=np.percentile(after, [50,90]).tolist())
    info['accepted'] = bool(np.median(after) < .6 * np.median(before) and np.median(after) < 1.
                            and np.percentile(after, 90) < min(2., np.percentile(before, 90)))
    return (turn if info['accepted'] else None), info


def refine_mount(folder, raw, *, apply=False):
    path = folder/'head_imu_metadata.json'
    metadata = json.loads(path.read_text())['head_imu']
    if metadata.get('imu_to_camera_source') != 'tpose_gravity_shortest_arc':
        return
    track = adapter.load(folder/'orbslam3/slam_trajectory.pt')
    utc = track['utc_ns'].numpy()
    ticks, acceleration, gyro = head_imu._load_head_imu(raw/'imu.csv')
    clock = head_imu._map_imu_to_utc(ticks, *head_imu._load_session_frame_clock(raw)[:2])
    start, end = metadata['calibration_window_utc_ns']
    stance = (clock >= start) & (clock <= end)
    if stance.sum() < 30 or len(utc) < 6 or np.any(np.diff(clock) <= 0):
        return
    rect = np.array(json.loads((folder/'stereo_calibration.json').read_text())['rectification']['rotation_left'])
    axes = rect @ np.asarray(metadata['imu_to_camera'])
    up = axes @ np.median(acceleration[stance], axis=0)
    if not np.isfinite(up).all() or np.linalg.norm(up) < 1.:
        return
    rates = (gyro - np.asarray(metadata['gyro_bias_rad_s'])) @ axes.T
    integral = np.cumsum((rates[1:] + rates[:-1]) * (.5e-9 * np.diff(clock))[:,None], axis=0)
    angles = np.stack([np.interp(utc, clock[1:], axis) for axis in integral.T], axis=1)
    valid = (track['tracking_state'].numpy() == 2) & (utc >= clock[0]) & (utc <= clock[-1])
    valid &= utc <= int(adapter.load(folder/'timestamps_utc_ns_lip.pt')[-1])
    gaps = np.r_[False, (np.diff(utc) > 50000000) | (np.diff(utc) <= 0)]
    gaps |= np.isin(np.arange(len(utc)), track.get('atlas_stitch', {}).get('reset_frames', []))
    if 'map_id' in track:
        gaps[1:] |= np.diff(track['map_id'].numpy()) != 0
    breaks = np.cumsum(gaps | ~valid)
    imu_breaks = np.r_[0, np.cumsum(np.diff(clock) > 15000000)][np.searchsorted(clock,utc).clip(max=len(clock)-1)]
    blocks = (utc - utc[0]) // 2000000000
    pairs = valid[:-4] & (breaks[:-4] == breaks[4:]) & (imu_breaks[:-4] == imu_breaks[4:]) & (blocks[:-4] == blocks[4:])
    if not pairs.any():
        return
    rotation = track['camera_world'].numpy()[:,:3,:3]
    visual = Rotation.from_matrix(rotation[:-4][pairs].transpose(0,2,1) @ rotation[4:][pairs]).as_rotvec()
    turn, info = fit_mount_twist((angles[4:] - angles[:-4])[pairs], visual, up, blocks[:-4][pairs])
    print('IMU mount cross-check', info, flush=True)
    info['applied'] = apply and turn is not None
    if info['applied']:
        revised = rect.T @ turn @ axes
        options = dict(head_imu_process.RUN, session_dir=raw, output_dir=folder, overwrite=True,
                       head_device_id=metadata['head_device_id'], imu_to_camera=revised)
        payload = head_imu_process.process_head_imu(**options)
        np.testing.assert_allclose(payload['head_imu']['imu_to_camera'], revised, atol=1e-6)
        payload['head_imu'].update(imu_to_camera_source='gravity_plus_motion_twist',
                                   original_imu_to_camera=metadata['imu_to_camera'])
    else:
        payload = json.loads(path.read_text())
    payload['head_imu']['motion_check'] = info
    path.write_text(json.dumps(payload, allow_nan=False, indent=2))


def gravity_correction(imu, slam, covered, cuts):
    up = np.array([0., 1., 0.])
    sensed = (slam @ imu[:, 1, :, None])[..., 0]
    correction = np.broadcast_to(np.eye(3), slam.shape).copy()
    angle = np.zeros(len(imu))
    pairs = covered[1:] & covered[:-1] & ~cuts[1:]
    starts = np.flatnonzero(covered & ~np.r_[False, pairs])
    ends = np.flatnonzero(covered & ~np.r_[pairs, False]) + 1
    for start, end in zip(starts, ends):
        region = slice(start, end)
        gravity = gaussian_filter1d(sensed[region], .4 * config.FPS, axis=0, mode='nearest')
        axis = np.cross(gravity, up)
        length = np.linalg.norm(axis, axis=1)
        radians = np.arctan2(length, gravity[:, 1])
        angle[region] = np.degrees(radians)
        gain = np.clip((angle[region] - 15.) / 20., 0., 1.)
        gain = gain**2 * (3. - 2. * gain)
        axis /= np.maximum(length[:, None], 1e-8)
        axis[length < 1e-8] = [1., 0., 0.]
        correction[region] = Rotation.from_rotvec(axis * (gain * radians)[:, None]).as_matrix()
    return correction, angle


def align_observations(folder, *, apply_gravity=True, original=None):
    drift = head_imu_slam_drift_align
    settings = drift.RUN
    path = folder / 'observations.pt'
    observations = adapter.load(path) if original is None else copy.deepcopy(original)
    ticks = adapter.load(folder / 'timestamps_utc_ns_lip.pt').numpy()
    if ticks.ndim != 1 or len(ticks) < 2 or not np.isfinite(ticks).all() or not (np.diff(ticks) > 0).all():
        raise ValueError('Invalid LIP timestamp sequence')
    seconds = (ticks - ticks[0]) * 1.e-9
    imu = observations['R_head'].double().numpy()
    slam, tracked, gap = drift.slam_head_orientation(folder, ticks, slam_method=settings['slam_method'],
                                                     max_time_gap_ms=settings['max_time_gap_ms'])
    covered = tracked & (observations['mask_h'].numpy() > .5)
    finite = np.isfinite(imu).all(axis=(1, 2)) & np.isfinite(slam).all(axis=(1, 2))
    covered &= finite
    if covered.sum() < 2 or covered.mean() < settings['min_coverage']:
        raise ValueError('Insufficient common head IMU and SLAM coverage')
    trajectory = adapter.load(folder / 'orbslam3/slam_trajectory.pt')
    clock = trajectory['utc_ns'].numpy()
    boundaries = np.isin(np.arange(len(clock)), trajectory.get('atlas_stitch', {}).get('reset_frames', []))
    if 'map_id' in trajectory:
        boundaries[1:] |= np.diff(trajectory['map_id'].numpy()) != 0
    maps = boundaries.cumsum()[adapter.nearest(clock, ticks)]
    cuts = np.r_[False, (np.diff(maps) != 0) | (np.diff(ticks) > 50000000)]
    correction, angle = gravity_correction(imu, slam, covered, cuts)
    window = max(1, round(settings['lowpass_window_s'] * config.FPS))
    reference = correction @ slam if apply_gravity else slam
    aligned, diagnostics = drift.estimate_drift_correction(imu, reference, covered, seconds, window=window)
    observations['R_head'] = torch.from_numpy(aligned.astype('f'))
    time = torch.from_numpy(seconds.astype('f'))
    observations['conf_h'] = temporal_so3_confidence(observations['R_head'], observations['mask_h'].float(),
        time, jump_reference_deg=config.NOISE_JUMP_REFERENCE_DEG)
    for side in (('l', 'r') if apply_gravity else ()):
        key = 'R_hand_' + side
        mask = observations['mask_' + side]
        observed = (mask.numpy() > .5) & (angle > 15.)
        if not observed.any():
            continue
        wrist = observations[key]
        before = temporal_so3_confidence(wrist, mask, time, jump_reference_deg=60.)
        wrist[observed] = torch.from_numpy((correction[observed] @ wrist.numpy()[observed]).astype('f'))
        after = temporal_so3_confidence(wrist, mask, time, jump_reference_deg=60.)
        observations['conf_' + side] *= torch.minimum(after / before.clamp_min(1.e-8), torch.ones_like(after))
    torch.save(observations, path)
    summary = dict(schema_version=1, processor='fusion.align_observations',
        correction='shared_gravity_then_drift' if apply_gravity else 'drift_only',
        slam_method=settings['slam_method'], lip_frames=len(ticks), slam_reference_frames=int(covered.sum()),
        slam_coverage=float(tracked.mean()), lowpass_window_frames=window, diagnostics=diagnostics,
        gravity_deg_p95=float(np.percentile(angle[covered], 95)), adjusted=int((angle > 15.).sum()) if apply_gravity else 0,
        utc_gap_ms=dict(p50=float(np.median(gap[covered])/1.e6),p95=float(np.percentile(gap[covered],95)/1.e6)))
    (folder/'head_imu_slam_drift_align.json').write_text(json.dumps(summary, allow_nan=False, indent=2))
    print('gravity guard', summary['adjusted'], 'of', len(ticks), 'p95', summary['gravity_deg_p95'], flush=True)
    return covered & (angle > 15.)


def guarded_fusion(folder):
    align_observations(folder, apply_gravity=True)
    fuse_recording.main()
    result = adapter.load(folder / 'fused_pre_ik.pt')
    for key in ('base_local', 'fused_local'):
        if key not in result or not torch.is_tensor(result[key]) or result[key].ndim != 4:
            raise ValueError(f'Invalid fusion output: {key}')
        if not torch.isfinite(result[key]).all():
            raise ValueError(f'Non-finite fusion output: {key}')
    if (result['base_local'].shape != result['fused_local'].shape
            or result['base_local'].shape[0] < 1 or result['base_local'].shape[1] < 1
            or result['base_local'].shape[-2:] != (3, 3)):
        raise ValueError('Unexpected pelvis fusion output shape')
    cosine = (result['base_local'][:, 0, 1] * result['fused_local'][:, 0, 1]).sum(-1).numpy()
    tilt = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
    if not np.isfinite(tilt).all():
        raise ValueError('Non-finite pelvis deviation')
    path = folder / 'head_imu_slam_drift_align.json'
    report = json.loads(path.read_text())
    report.update(initial_pelvis_max_deg=float(tilt.max()), gravity_retry=False,
                  gravity_guard='diagnostic_only', gravity_guard_triggered=False)
    path.write_text(json.dumps(report, allow_nan=False, indent=2))


def observations():
    raw = Path(os.environ['RAW_ROOT']) / os.environ['S']
    rows, prefix = load_frames_synced(raw, apply_pipeline_window=False)
    clock = torch.tensor([int(row['utc_ns']) for row in rows], dtype=torch.int64)
    original = adapter.load

    def load(path):
        value = original(path)
        if path.name != 'slam_trajectory.pt':
            return value
        count = len(value['utc_ns'])
        assert count > prefix and torch.equal(value['utc_ns'], clock[:count])
        assert torch.equal(value['video_frame_offset'], torch.arange(count))
        assert value['pose_source'] != 'online_checkpoint'
        gap = len(clock) - count
        if gap:
            value['utc_ns'] = clock
            value['tracking_state'] = torch.cat([value['tracking_state'], torch.zeros(gap, dtype=torch.long)])
            value['camera_world'] = torch.cat([value['camera_world'], torch.eye(4).expand(gap, -1, -1)])
        return value

    adapter.load = load
    try:
        adapter.make()
    finally:
        adapter.load = original
    link = np.load(adapter.P/'vidi_link.npz')
    assert len(link['idx']) == len(original(adapter.P/'timestamps_utc_ns_lip.pt'))


if __name__ == '__main__':
    torch.set_num_threads(2)
    observations()
    head_imu_process.main()
    refine_mount(adapter.P, Path(head_imu_process.RUN['session_dir']))
    guarded_fusion(adapter.P)
    path = adapter.P/'fused.pt'
    fused = adapter.load(path)
    fused['source']['fingers'] = 'vidihand2_mano_hand_pose'
    torch.save(fused, path)
