import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import anchor
import prepare
from sensors import observations


def rebuild(mesh, model, rest, hand):
    started = time.monotonic()
    source = prepare.FOLDER
    raw = anchor.RAW / source.name
    clock = anchor.load(source / 'timestamps_utc_ns_lip.pt').numpy()
    utc = clock[(clock >= hand['utc'][0]) & (clock <= hand['utc'][-1])]
    if len(utc) < 8 or np.any(abs(np.diff(utc) - 33333333) > 1):
        raise ValueError('Insufficient or irregular 30 Hz timeline')
    _, valid = anchor.camera_clock(utc, np.eye(4))
    if not (valid[2:] & valid[1:-1] & valid[:-2]).any():
        raise ValueError('No continuous SLAM triplet')
    meta = json.loads((source / 'imu_metadata.json').read_text())
    gaps, rates, stats = observations(raw / 'imu_samples.jsonl', meta, utc)
    sensor_time = anchor.load(source / 'timestamps_utc_ns.pt').numpy()
    rows = np.searchsorted(sensor_time, utc)
    np.testing.assert_array_equal(sensor_time[rows], utc)
    calibrated = anchor.load(source / 'rot.pt').numpy()[rows]
    if calibrated.shape != (len(utc), 10, 3, 3) or not np.isfinite(calibrated).all():
        raise ValueError('Incompatible calibrated IMU')
    measurements = anchor.inertial(utc)
    track, _, _ = anchor.align(mesh, rest, hand, measurements=measurements, defer_mesh=True)
    joints = prepare.adjust(track, hand, mesh)
    if not (track['edge'][1:] & track['edge'][:-1]).any():
        raise ValueError('No continuous tracked triplet')
    track['transl'] = track['root_translation'] - rest[0]
    anchor.pack(track)
    feet, track['sole_y_v93'], track['anchor_hits'] = anchor.mesh_data(mesh, track)
    relative_height = track['camera_world'][:, 1, 3] - track['sole_y_v93'].min(1)
    before = track['camera_world'].copy()
    acceleration, _, covered = measurements
    head_up = (before[:, 1, :3] * acceleration).sum(1)
    head_up[~covered] = np.nan
    initial = track['pose_matrices'].copy()
    base = anchor.support(track, feet, joints, mesh, model)
    base.update(support_seconds=time.monotonic() - started, gap_seconds=gaps, imu_speed=rates,
                leg_sensor=calibrated[:, 5:], relative_height=relative_height, before_support=before,
                fused_pose=initial, head_up=head_up)
    return base, stats


def main(stage, output):
    torch.set_num_threads(2)
    model, mesh, rest = anchor.skeleton()
    hand = anchor.get()
    if stage == 'prepare':
        track, stats = rebuild(mesh, model, rest, hand)
        name = 'base'
    else:
        from contact import improve
        with np.load(output.parent / 'prepare/base.npz') as data:
            track = dict(data)
        np.testing.assert_allclose(track['betas'], mesh.beta.numpy().ravel(), atol=1e-7)
        stats = improve(track, mesh, model, rest, hand, stage == 'final')
        name = 'smplh'
    valid = track['tracking_valid']
    missed = (track['gap_seconds'][:, 5:7] > .2).all(1) & valid
    status = 'PARTIAL' if not valid.all() else 'SUCCESS'
    if status == 'SUCCESS' and (missed.any() or not track['visible'].any() or stats.get('fallback')):
        status = 'DEGRADED'
    stats.update(status=status, valid=int(valid.sum()), total=len(valid), both_missing=int(missed.sum()),
                 all_missing=int(((track['gap_seconds'] > .2).all(1) & valid).sum()),
                 visible=int(track['visible'].sum()))
    np.savez(output / (name + '.npz'), **track)
    (output / 'status.json').write_text(json.dumps(stats, allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
