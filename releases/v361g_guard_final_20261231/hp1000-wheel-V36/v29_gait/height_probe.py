import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from batch import BUNDLE
from evaluate import DEV, REVIEW
from motion import blocks


def plane_height(depth, rays, rotation):
    points = (rays * depth[::8, ::8, None]).reshape(-1, 3) @ rotation.T
    points = points[np.isfinite(points).all(1) & (points[:, 1] < -.65) & (points[:, 1] > -2.15)]
    if len(points) < 280:
        return np.nan
    edges = np.arange(.55, 2.26, .02)
    counts = np.histogram(-points[:, 1], edges)[0]
    peaks = find_peaks(gaussian_filter1d(counts.astype(float), 1.5), height=35, prominence=18)[0]
    for peak in peaks[::-1]:
        height = edges[peak] + .01
        selected = points[abs(points[:, 1] + height) < .055]
        if len(selected) < 280:
            continue
        coords = selected[:, ::2]
        spread = np.sqrt(np.linalg.eigvalsh(np.cov(coords.T)))
        if spread[0] < .13 or spread[1] < .28:
            continue
        return float(-np.median(selected[:, 1]))
    return np.nan


def estimate(series, known):
    weight = known.astype(float)
    values = np.where(known, series, 0.)
    for _ in range(4):
        mass = gaussian_filter1d(weight, 5., mode='constant')
        bias = gaussian_filter1d(weight * values, 5., mode='constant') / np.maximum(mass, 1.e-9)
        weight = known / np.hypot(1., (values - bias) / .08)
    return np.where(mass > .08, bias, np.nan)


def probe(session):
    track = dict(np.load(session / 'final/smplh.npz'))
    folder = BUNDLE / 'v24_raw5/fresh/processed' / session.name
    intrinsic = np.array(json.loads((folder / 'stereo_calibration.json').read_text())['rectification']['camera_matrix'])
    path = folder / 'release/depth_full_float32.h5'
    utc = np.load(str(path) + '.utc.npy')
    filled = np.load(str(path) + '.filled.npy')
    vertical, horizontal = np.mgrid[:600:8, :960:8]
    rays = np.stack((horizontal, vertical, np.ones_like(horizontal)), -1) @ np.linalg.inv(intrinsic).T
    rows = []
    with h5py.File(path) as source:
        if source.attrs['unit'] != 'm' or source['depth'].shape[1:] != (600, 960):
            raise ValueError('Expected rectified metre depth at 960x600')
        for block in blocks(track):
            indices = np.arange(block.start, block.stop, 15)
            heights = np.full(len(indices), np.nan)
            for slot, index in enumerate(indices):
                video = track['video_frame_index'][index]
                if not filled[video] or abs(utc[video] - track['timestamps_utc_ns'][index]) > 20000000:
                    continue
                heights[slot] = plane_height(source['depth'][video], rays, track['before_support'][index, :3, :3])
            camera = track['before_support'][indices, 1, 3]
            body_height = track['relative_height'][indices]
            missing = (track['gap_seconds'][indices, 5:] > .2).any(1)
            known = np.isfinite(heights) & (np.arange(len(indices)) % 2 == 0)
            bias = estimate(camera - heights, known)
            held = np.isfinite(bias) & np.isfinite(heights) & ~known
            corrected = camera - bias
            weight = np.where(missing, .8, .35) / np.hypot(1., (corrected - body_height) / .15)
            fused = body_height + weight * (corrected - body_height)
            rows.append(np.column_stack((indices, heights, camera, body_height, corrected, fused, held, missing)))
    return np.concatenate(rows)


def report(rows):
    held = rows[:, 6].astype(bool)
    result = dict(sampled=len(rows), planes=int(np.isfinite(rows[:, 1]).sum()), held=int(held.sum()))
    for column, label in enumerate(('leveled', 'posture', 'drift', 'fusion'), 2):
        error = abs(rows[held, column] - rows[held, 1]) * 1000
        result[label] = np.percentile(error, [50, 95]).tolist() if len(error) else None
    return result


def main(run):
    measurements = {}
    for key in DEV + REVIEW:
        session, = run.glob('session_*_' + key)
        measurements[key] = probe(session)
        print(key, report(measurements[key]), flush=True)
    groups = {key: report(value) for key, value in measurements.items()}
    for label, keys in [('development', DEV), ('review', REVIEW), ('all', DEV + REVIEW)]:
        groups[label] = report(np.concatenate([measurements[key] for key in keys]))
    with (run / 'height.npz').open('xb') as stream:
        np.savez(stream, **measurements)
    with (run / 'height.json').open('x') as stream:
        json.dump(groups, stream, indent=2, allow_nan=False)
    print(groups['all'])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
