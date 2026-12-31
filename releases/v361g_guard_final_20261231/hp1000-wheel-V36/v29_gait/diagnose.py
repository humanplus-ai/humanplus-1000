import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import anchor
import body
from evaluate import DEV, REVIEW, REFERENCE
from motion import blocks
from score import skin, norm
from sensors import events, runs


def ankles(pose, mesh):
    local = pose.copy()
    local[:, 0] = np.eye(3)
    return body.forward(local, np.zeros((len(local), 3)), mesh.offset, mesh.parent)[1][:, 7:9]


def imu_prior(sensor):
    shank, thigh, pelvis = sensor[:, :2], sensor[:, 2:4], sensor[:, 4:5]
    hip = pelvis.swapaxes(-1, -2) @ thigh
    knee = thigh.swapaxes(-1, -2) @ shank
    return anchor.project(anchor.smooth(np.concatenate((hip, knee), 1).astype(float), 1.6))


def masked(track, mesh, start, stop):
    indices = [1, 2, 4, 5]
    region = slice(start - 1, stop + 1)
    local = track['initial_local'][region].astype(float)
    endpoints = local[[0, -1]][:, indices]
    sensor = imu_prior(track['leg_sensor'][region])
    bias = body.vectors(endpoints @ sensor[[0, -1]].swapaxes(-1, -2))
    weight = np.linspace(0., 1., len(local))[:, None, None]
    corrected = body.matrices((1 - weight) * bias[0] + weight * bias[1]) @ sensor
    angle = body.vectors(endpoints[1] @ endpoints[0].swapaxes(-1, -2))
    linear = body.matrices(weight * angle) @ endpoints[0]
    truth = ankles(local, mesh)[1:-1]
    result = {}
    for label, rotations in [('freeze', endpoints[0]), ('interpolate', linear), ('imu', corrected)]:
        trial = np.tile(np.eye(3), (len(local), 24, 1, 1))
        trial[:, indices] = rotations
        error = norm(ankles(trial, mesh)[1:-1] - truth) * 1000
        result[label] = float(error.mean())
    return result


def head_events(signal):
    if not np.isfinite(signal).all():
        return np.array([], int)
    return find_peaks(gaussian_filter1d(signal, 1.4), prominence=.55, distance=10)[0]


def analyse(track, mesh, model, time):
    _, feet = skin(track, mesh, model)
    lip = ankles(track['initial_local'], mesh)
    root = track['root_translation'][:, ::2]
    raw = track['native_camera'][:, :3:2, 3]
    leveled = track['before_support'][:, 1, 3]
    relative = track['relative_height']
    both = (track['gap_seconds'][:, 5:7] > .2).all(1)
    windows, gaps, masks = [], [], []
    signal = np.full((len(root), 6), np.nan)
    slip = norm(np.diff(feet[:, :, ::2], axis=0)) * 30000
    for block in blocks(track):
        observed = events(track['imu_speed'][block])
        peaks = [(index + block.start, side) for index, side in observed]
        for left, right in runs(both[block]):
            start, stop = int(left + block.start), int(right + block.start)
            if stop - start < 8:
                continue
            section = slice(start, stop)
            near = feet[start + 1:stop, :, 1] < .03
            head = head_events(track['head_up'][section])
            gaps.append(dict(start=start, stop=stop, seconds=float(time[start]), duration=(stop-start)/30,
                root_m=float(norm(root[stop-1]-root[start])), slam_m=float(norm(raw[stop-1]-raw[start])),
                head_peaks=head.tolist(), slip=float(slip[start:stop-1][near].mean()) if near.any() else None))
        for start in range(block.start, block.stop - 29, 30):
            stop = start + 30
            section = slice(start, stop)
            travel = root[stop-1] - root[start]
            slam = norm(raw[stop-1] - raw[start])
            local = norm(np.ptp(lip[section], axis=0)).max()
            near = feet[start+1:stop, :, 1] < .03
            speed = slip[start:stop-1][near].mean() if near.any() else 0.
            sides = [side for index, side in peaks if start <= index < stop]
            alternating = len(set(sides)) == 2
            missing = both[section].mean()
            category = 'normal'
            if slam > .25 and norm(travel) > .20 and speed > 150:
                category = 'missing' if missing >= .5 else 'mixed' if missing else 'alternating' if alternating else 'uncertain'
            windows.append(dict(start=start, seconds=float(time[start]), category=category,
                slip=float(speed), lip_range_m=float(local), slam_m=float(slam), pelvis_m=float(norm(travel)),
                peaks=sides, gap_share=float(missing), camera_dy=float(leveled[stop-1]-leveled[start]),
                posture_dy=float(relative[stop-1]-relative[start])))
        for length in (30, 60, 90):
            for start in range(block.start + 1, block.stop - length - 1, length):
                stop = start + length
                if (track['gap_seconds'][start-1:stop+1, 5:] > .08).any():
                    continue
                path = root[start:stop]
                travel = norm(path[-1] - path[0])
                if travel < length / 30 * .35 or travel < .8 * norm(np.diff(path, axis=0)).sum():
                    continue
                masks.append(dict(start=start, length=length, **masked(track, mesh, start, stop)))
        if block.stop - block.start >= 4:
            direction = np.gradient(anchor.smooth(root[block], 6.), axis=0)
            direction /= np.maximum(norm(direction)[:, None], 1e-7)
            for column, field in enumerate(['initial_local', 'fused_pose', 'pose_matrices']):
                pose = track[field][block].astype(float).copy()
                pose[:, 0] = track['pose_matrices'][block, 0]
                joints = body.forward(pose, track['root_translation'][block], mesh.offset, mesh.parent)[1]
                signal[block, column] = ((joints[:, 7, ::2] - joints[:, 8, ::2]) * direction).sum(1)
            signal[block, 3:5] = track['imu_speed'][block, 5:7]
            signal[block, 5] = leveled[block] - relative[block]
    return dict(windows=windows, gaps=gaps, masks=masks), signal


def main(run):
    model, mesh, _ = anchor.skeleton()
    details = {}
    for key in DEV + REVIEW:
        session, = run.glob('session_*_' + key)
        track = dict(np.load(session / 'prepare/base.npz'))
        time = np.array(json.loads((REFERENCE / 'quality' / (key + '.json')).read_text())['utc_ms'])[track['video_frame_index']] / 1000
        details[key], curves = analyse(track, mesh, model, time)
        with (session / 'diagnostics.npz').open('xb') as stream:
            np.savez(stream, seconds=time, curves=curves, edge=track['edge'])
    groups = {}
    for label, keys in [('development', DEV), ('review', REVIEW), ('all', DEV + REVIEW)]:
        windows = [item for key in keys for item in details[key]['windows']]
        severe = [item for item in windows if item['category'] != 'normal']
        rising = [item for item in windows if item['camera_dy'] > .08 and item['posture_dy'] > .08]
        stats = dict(windows=len(windows), severe=len(severe), both_rising=len(rising))
        for category in ('missing', 'mixed', 'alternating', 'uncertain'):
            selected = [item for item in severe if item['category'] == category]
            stats[category] = dict(count=len(selected), lip_static=sum(item['lip_range_m'] < .08 for item in selected))
        for length in (30, 60, 90):
            masked_rows = [row for key in keys for row in details[key]['masks'] if row['length'] == length]
            if masked_rows:
                stats[str(length)] = dict(count=len(masked_rows), **{method: float(np.mean([row[method] for row in masked_rows]))
                    for method in ('freeze', 'interpolate', 'imu')})
        groups[label] = stats
    with (run / 'diagnostics.json').open('x') as stream:
        json.dump(dict(groups=groups, details=details), stream, indent=2, allow_nan=False)
    print(json.dumps(groups, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
