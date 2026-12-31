import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'v25_joint'
SESSIONS = ('160259', '171642', '165405', '141331', '115027')
LENGTHS = (6, 15, 30, 60, 150)


def skeleton():
    with gzip.open(ROOT / 'v24_raw5/fresh/panel/rig.gz') as stream:
        assert int.from_bytes(stream.read(4), 'little') == 1
        parents = np.frombuffer(stream.read(52 * 4), '<i4')
        rest = np.frombuffer(stream.read(52 * 12), '<f4').reshape(52, 3)
    return parents, rest.astype(float)


def read_session(key):
    folder, = (SOURCE / 'calibrated').glob('session_*_' + key)
    with np.load(folder / 'base.npz') as base:
        pose = base['initial_local'][:, :22].astype(float)
        mount = base['board_head_camera']
        rows = base['video_frame_index']
        valid = base['tracking_valid']
        ticks = base['timestamps_utc_ns']
    meta = json.loads((SOURCE / f'quality/{key}.json').read_text())
    np.testing.assert_array_equal(rows, meta['vi'])
    np.testing.assert_array_equal(valid, meta['valid'])
    assert np.all(np.diff(rows) > 0) and np.allclose(np.diff(ticks) / 1e9, 1 / 30, atol=1e-5)
    count = meta['n']
    with gzip.open(SOURCE / f'quality/{key}_inspect.gz') as stream:
        stream.seek(count * 12 + len(rows) * (3 * 12 + 3 * 16) * 4)
        points = np.frombuffer(stream.read(count * 252), '<i2').reshape(count, 2, 21, 3)
        flags = np.frombuffer(stream.read(count * 3), 'u1').reshape(count, 3)
        visible = np.frombuffer(stream.read(), 'u1').reshape(len(rows), 2).astype(bool)
    visible &= flags[rows, :2].astype(bool) & valid[:, None]
    blocks = np.cumsum(flags[:, 2])[rows]
    return meta['group'], rows, pose, mount, points[rows] / 2000., visible, blocks, valid


def forward(pose, parents, rest):
    rotation = np.empty_like(pose)
    position = np.zeros(pose.shape[:2] + (3,))
    rotation[:, 0] = pose[:, 0]
    for joint in range(1, 22):
        parent = parents[joint]
        rotation[:, joint] = rotation[:, parent] @ pose[:, joint]
        position[:, joint] = position[:, parent] + rotation[:, parent] @ (rest[joint] - rest[parent])
    return rotation, position


def transpose(matrix):
    return matrix.swapaxes(-2, -1)


def rotate(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def local_tracks(side, rotation, position, mount, points, rest):
    chest = transpose(rotation[:, 9])
    shoulder = position[:, 16 + side]
    wrist = 20 + side
    camera = rotation[:, 15] @ mount[:3, :3]
    origin = position[:, 15] + rotation[:, 15] @ mount[:3, 3]
    reference = rotate(chest, origin + rotate(camera, points[:, 0]) - shoulder)
    prior = rotate(chest, position[:, wrist] - shoulder)
    roots = np.arange(22 + side * 15, 37 + side * 15, 3)
    template = rest[roots] - rest[wrist]
    fingers = points[:, 1:16:3] - points[:, :1]
    left, _, right = np.linalg.svd(transpose(fingers) @ template)
    left[:, :, -1] *= np.linalg.det(left @ right)[:, None]
    palm = chest @ camera @ left @ right
    return prior, chest @ rotation[:, wrist], reference, palm


def runs(mask, blocks):
    indices = np.flatnonzero(mask)
    cuts = np.flatnonzero((np.diff(indices) != 1) | (np.diff(blocks[indices]) != 0)) + 1
    return [part for part in np.split(indices, cuts) if len(part)]


def windows(segments, length):
    starts = [np.arange(part[0], part[-1] - length, length + 2) for part in segments]
    if not starts:
        return np.empty((0, length + 2), dtype=int)
    return np.concatenate(starts)[:, None] + np.arange(length + 2)


def interpolate(initial, initial_rot, ends, end_rot, weight, residual):
    if residual:
        ends = ends - initial[:, [0, -1]]
        end_rot = transpose(initial_rot[:, [0, -1]]) @ end_rot
    position = ends[:, :1] + weight * (ends[:, 1:] - ends[:, :1])
    delta = Rotation.from_matrix(transpose(end_rot[:, 0]) @ end_rot[:, 1]).as_rotvec()
    step = Rotation.from_rotvec((weight * delta[:, None]).reshape(-1, 3)).as_matrix()
    rotation = end_rot[:, :1] @ step.reshape(initial_rot.shape)
    if residual:
        position = initial + position
        rotation = initial_rot @ rotation
    return position, rotation


def trend_predictions(initial, initial_rot, ends, end_rot, weight):
    direct, direct_rot = interpolate(initial, initial_rot, ends, end_rot, weight, False)
    trend = gaussian_filter1d(initial, 2., axis=1, mode='nearest')
    filtered = gaussian_filter1d(initial_rot, 2., axis=1, mode='nearest')
    left, _, right = np.linalg.svd(filtered)
    left[..., -1] *= np.linalg.det(left @ right)[..., None]
    full, full_rot = interpolate(trend, left @ right, ends, end_rot, weight, True)
    yield 'trend_full', full, full_rot
    relative = transpose(direct_rot) @ full_rot
    vectors = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
    half = Rotation.from_rotvec(.5 * vectors).as_matrix().reshape(relative.shape)
    yield 'trend_half', (direct + full) / 2, direct_rot @ half


def predictions(initial, initial_rot, ends, end_rot, trend):
    fraction = np.linspace(0., 1., initial.shape[1])[None, :, None]
    if trend:
        yield from trend_predictions(initial, initial_rot, ends, end_rot, fraction)
        return
    for shape, weight in [('linear', fraction), ('smooth', fraction**2 * (3 - 2 * fraction))]:
        for residual in (False, True):
            method = ('residual_' if residual else 'direct_') + shape
            yield method, *interpolate(initial, initial_rot, ends, end_rot, weight, residual)


def evaluate(tracks, indices, trend):
    initial, initial_rot, reference, palm = tracks
    anchors = indices[:, [0, -1]]
    candidates = predictions(initial[indices], initial_rot[indices], reference[anchors], palm[anchors], trend)
    for method, prediction, orientation in candidates:
        np.testing.assert_allclose(prediction[:, [0, -1]], reference[anchors], atol=1e-6)
        np.testing.assert_allclose(orientation[:, [0, -1]], palm[anchors], atol=2e-5)
        difference = (prediction - reference[indices]) * 1000
        error = np.linalg.norm(difference[:, 1:-1], axis=-1)
        boundary = np.linalg.norm(np.diff(difference, axis=1)[:, [0, -1]], axis=-1)
        relative = transpose(orientation[:, 1:-1]) @ palm[indices[:, 1:-1]]
        angle = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude())
        yield method, error, angle.reshape(error.shape), boundary


def summary(records, group, duration, method):
    selected = [record for record in records if record[2] == duration and record[3] == method
                and group in ('all', record[0], record[1])]
    if not selected:
        return
    errors, angles, edges = [np.concatenate(values) for values in list(zip(*selected))[4:]]
    stats = dict(group=group, seconds=duration / 30, method=method, gaps=len(errors), frames=errors.size)
    for name, values in [('wrist_mm', errors), ('palm_deg', angles), ('edge_step_error_mm', edges)]:
        for percentile in (50, 95):
            stats[f'{name}_p{percentile}'] = round(float(np.percentile(values, percentile)), 3)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trend', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    parents, rest = skeleton()
    records = []
    for key in SESSIONS:
        group, _, pose, mount, points, visible, blocks, valid = read_session(key)
        rotation, position = forward(pose, parents, rest)
        for side in range(2):
            tracks = local_tracks(side, rotation, position, mount, points[:, side], rest)
            segments = runs(visible[:, side], blocks)
            for duration in LENGTHS:
                indices = windows(segments, duration)
                if not len(indices):
                    continue
                assert visible[indices, side].all() and valid[indices].all()
                assert not np.diff(blocks[indices], axis=1).any()
                for result in evaluate(tracks, indices, args.trend):
                    records.append((key, group, duration, *result))
    groups = ('all', 'development', 'review', *SESSIONS)
    methods = sorted({record[3] for record in records})
    results = [summary(records, group, duration, method) for group in groups
               for duration in LENGTHS for method in methods]
    filename = 'trend.csv' if args.trend else 'metrics.csv'
    output = args.output or Path(__file__).parent / filename
    with output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result for result in results if result)


if __name__ == '__main__':
    main()
