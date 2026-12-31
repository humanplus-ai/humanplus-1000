import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import body
import refine_stance

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ['W'])
MODEL = HERE.parent / 'support/model.zip'
LIBRARY = RAW / 'v94_stance/tmp/collision.so'
DEV = ('160259', '171642')
CHECK = ('165405', '141331', '115027')
KEYS = DEV + CHECK
torch.set_num_threads(2)


def baseline(key):
    return RAW / f'v95_atlas/tmp/{key}_baseline.npz'


def update_pose(track, pose):
    out = dict(track, pose_matrices=pose)
    for field in ['poses', 'smplh_poses']:
        out[field] = track[field].copy()
    for joint in np.flatnonzero((pose != track['pose_matrices']).any((0, 2, 3))):
        active = (pose[:, joint] != track['pose_matrices'][:, joint]).any((1, 2))
        angles = body.vectors(pose[active, joint].astype(float))
        for field in ['poses', 'smplh_poses']:
            out[field][active, 3*joint:3*joint+3] = angles
    out['body_pose'] = out['poses'][:, 3:]
    out['global_orient'] = out['poses'][:, :3]
    return out


def prepare(key):
    with np.load(baseline(key)) as data:
        track = {field: data[field] for field in data if not field.endswith('_v94')}
    cache_dir = RAW / 'v93_contact/tmp'
    variant = 'anchor' if (cache_dir / f'{key}_anchor.npz').exists() else 'guard'
    with np.load(cache_dir / f'{key}_{variant}.npz') as cache:
        source = update_pose(track, cache['p'])
        assert np.allclose(cache['h'], track['sole_y_v93'], atol=1e-6)
        with np.load(cache_dir / f'{key}_V9.3.npz') as published:
            np.testing.assert_allclose(cache['F'], published['F'], atol=2e-6, rtol=0)
    profile = json.loads((RAW.parent / 'runtime/data/data_process/smpl_beta_profiles.json').read_text())
    assert np.allclose(source['betas'][:10], profile['profiles']['male_171']['betas'])
    refine_stance.validate(source)
    path = HERE / f'common/{key}.npz'
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **source)
    print(key, 'common', hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


def benchmark(label, method, keys=KEYS, library=LIBRARY):
    folder = HERE / label
    folder.mkdir(exist_ok=False)
    timings = {}
    for key in keys:
        start = perf_counter()
        with np.load(HERE / f'common/{key}.npz') as data:
            track = dict(data)
        refine_stance.validate(track)
        model = body.load_model(MODEL, str(track['model_sha256']))
        mesh = body.Mesh(model, track['betas'], library)
        ready = perf_counter()
        result = method(track, mesh, model)
        solved = perf_counter()
        np.savez_compressed(folder / f'{key}.npz', **result)
        stop = perf_counter()
        timings[key] = dict(read=ready-start, solve=solved-ready, write=stop-solved, seconds=stop-start,
                            valid=int(track['tracking_valid'].sum()), frames=len(track['poses']))
        print(label, key, timings[key], flush=True)
        if label.startswith('ref'):
            with np.load(baseline(key)) as saved:
                for field in ['pose_matrices', 'hand_pose_matrices', 'root_translation', 'tracking_valid', 'camera_world']:
                    np.testing.assert_allclose(result[field], saved[field], atol=2e-6, rtol=0)
    (folder / 'timing.json').write_text(json.dumps(timings, indent=2))
    print(label, 'seconds', sum(row['seconds'] for row in timings.values()), flush=True)


def original(track, mesh, model):
    return refine_stance.refine(track, mesh)


if __name__ == '__main__':
    for key in KEYS:
        prepare(key)
    benchmark('ref1', original)
