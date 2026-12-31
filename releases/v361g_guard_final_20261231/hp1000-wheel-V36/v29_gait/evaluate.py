import json
from pathlib import Path
import sys

import numpy as np

import anchor
from motion import blocks
from score import norm, skin, summary
from sensors import runs


REFERENCE = Path('/data/jiajun/runs/humanplus-wheel_20261224/hp1000-wheel/v27_motion')
DEV = ('160259', '171642')
REVIEW = ('165405', '141331', '115027')


def measure(track, mesh, model, fixed=None):
    joints, feet = skin(track, mesh, model)
    valid = track['tracking_valid']
    height = feet[:, :, 1]
    near = height < .03
    speed = norm(np.diff(feet[:, :, ::2], axis=0)) * 30000
    chosen = track['edge'][:, None] & near[1:]
    jerk, acc = [], []
    for block in blocks(track):
        series = joints[block]
        if len(series) >= 8:
            average = sum(series[offset:offset+len(series)-4] for offset in range(5)) / 5
            jerk.append(norm(np.diff(average, 3, axis=0)).ravel() * 27000)
        if len(series) >= 3:
            acc.append(norm(np.diff(series, 2, axis=0)).ravel() * 900)
    samples = [np.concatenate(jerk), np.concatenate(acc), np.maximum(0, -height[valid]).ravel() * 1000,
               ~near[valid].any(1), speed[chosen]]
    if fixed is None:
        fixed = chosen
    return samples, chosen, speed[fixed], joints, feet


def stationary(feet, track):
    drift = []
    for block in blocks(track):
        for side in range(2):
            quiet = (track['imu_speed'][block, 5 + side] < .25) & (track['imu_speed'][block, 7 + side] < .35)
            for start, stop in runs(quiet):
                if stop - start >= 9:
                    center = feet[block][start:stop, 24 * side:24 * (side + 1), ::2].mean(1)
                    drift.append(norm(center - center[0]).max() * 1000)
    return np.array(drift)


def report(run, stage, keys):
    model, mesh, _ = anchor.skeleton()
    grouped = {}
    for key in keys:
        session, = run.glob('session_*_' + key)
        baseline = REFERENCE / ('candidate/processed' if stage == 'final' else 'processed') / session.name
        paths = [baseline / ('result/smplh.npz' if stage == 'final' else 'base.npz'), session / stage / 'smplh.npz']
        old, new = [dict(np.load(path)) for path in paths]
        for field in ['timestamps_utc_ns', 'tracking_valid', 'edge', 'betas', 'head_camera', 'native_camera']:
            np.testing.assert_array_equal(old[field], new[field])
        for field in ['root_translation', 'camera_world']:
            def horizontal(track):
                return track[field][:, ::2] if field == 'root_translation' else track[field][:, :3:2, 3]
            np.testing.assert_array_equal(horizontal(new), horizontal(old))
        gap = (new['gap_seconds'][1:, 5:7] > .2).all(1)
        fixed = None
        for label, track in zip(('v27', stage), (old, new)):
            values, chosen, paired, joints, feet = measure(track, mesh, model, fixed)
            if fixed is None:
                fixed = chosen
                previous = joints
            subset = np.repeat(gap, fixed.sum(1))
            valid = track['tracking_valid']
            wrists = norm(joints[valid, 20:22] - previous[valid, 20:22]) * 1000
            for group in [key, 'development' if key in DEV else 'review', 'all']:
                grouped.setdefault(group, {}).setdefault(label, []).append((values, paired, paired[subset],
                    paired[~subset], stationary(feet, new), wrists.ravel()))
    result = {}
    for group, methods in grouped.items():
        result[group] = {}
        for label, rows in methods.items():
            items, *extras = zip(*rows)
            paired, gap, other, drift, wrists = map(np.concatenate, extras)
            result[group][label] = dict(summary(items), fixed_mm_s=paired.mean(), gap_pairs=len(gap),
                fixed_gap_mm_s=gap.mean() if len(gap) else None, fixed_other_mm_s=other.mean() if len(other) else None,
                quiet_intervals=len(drift), quiet_excursion_p95_mm=np.percentile(drift, 95) if len(drift) else None,
                wrist_change_p95_mm=np.percentile(wrists, 95))
    return result


if __name__ == '__main__':
    run = Path(sys.argv[1])
    stage = sys.argv[2]
    result = report(run, stage, sys.argv[3:] or DEV + REVIEW)
    text = json.dumps(result, indent=2, allow_nan=False)
    with (run / (stage + '_' + str(len(result)) + '.json')).open('x') as stream:
        stream.write(text)
    print(json.dumps(result['all'], indent=2))
