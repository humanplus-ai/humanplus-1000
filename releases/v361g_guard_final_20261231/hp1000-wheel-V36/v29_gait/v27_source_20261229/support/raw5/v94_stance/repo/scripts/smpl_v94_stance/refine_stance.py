"""Apply the V9.4 stance refinement to one 30 Hz Y-up SMPL-H track."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from body import forward, leg_ik, load_model, Mesh, vectors
from stance import norm, proposals

LEGS = [1, 2, 4, 5, 7, 8]


def validate(z):
    p = z['pose_matrices']
    n = len(p)
    if not n or p.shape != (n, 24, 3, 3) or z['hand_pose_matrices'].shape != (n, 2, 15, 3, 3):
        raise ValueError('Expected 24 body matrices and two sets of 15 finger matrices')
    if z['tracking_valid'].shape != (n,) or z['tracking_valid'].dtype != np.bool_:
        raise ValueError('Expected one boolean tracking flag per pose')
    if str(z['coordinate_up']) != 'Y' or str(z['units']) != 'm':
        raise ValueError('Only Y-up motions in metres are supported')
    if (z['timestamps_utc_ns'].shape != (n,) or
            np.any(abs(np.diff(z['timestamps_utc_ns'].astype(np.int64))-33333333) > 1)):
        raise ValueError('Input must be a uniform 30 Hz pose sequence')
    for key, shape in [('betas', (16,)), ('root_translation', (n, 3)), ('poses', (n, 72)),
                       ('body_pose', (n, 69)), ('smplh_poses', (n, 156))]:
        if z[key].shape != shape or not np.isfinite(z[key]).all():
            raise ValueError('Invalid field: '+key)
    for arr in (p, z['hand_pose_matrices']):
        if not np.isfinite(arr).all():
            raise ValueError('Non-finite rotations')
    if 'ankle_delta_v94' in z:
        raise ValueError('Already processed by V9.4')


def angular_step(p):
    return np.rad2deg(norm(vectors(p[:-1, LEGS].astype(float).swapaxes(-2,-1)
                                   @ p[1:, LEGS]))).max(axis=1)


def refine(z, mesh):
    p0 = z['pose_matrices']
    n = len(p0)
    valid = z['tracking_valid']
    root = z['root_translation'].astype(float)
    world, joints = forward(p0, root, mesh.offset, mesh.parent)
    buffers = (np.empty((n,48,3)), np.empty((n,2)), np.empty((n,3), bool))
    mesh.evaluate(z, p0, np.arange(n), buffers)
    foot, floor, hits = buffers
    old_hits, old_floor = hits.copy(), floor.copy()
    motion, yaw, confidence = proposals(foot, joints, valid)
    rejected = np.zeros(n, bool)
    gain = np.ones(n)
    previous = p0
    step_limit = np.maximum(9., angular_step(p0)+.001)
    for iteration in range(20):
        p = leg_ik(p0, world, joints, motion*gain[:,None,None], yaw*gain[:,None])
        changed = np.flatnonzero(np.any(p != previous, axis=(1,2,3)))
        mesh.evaluate(z, p, changed, buffers)
        collision = (hits & ~old_hits).any(axis=1)
        deep = (floor < np.minimum(old_floor, -.000099)).any(axis=1)
        step = (angular_step(p) > step_limit) & valid[1:] & valid[:-1]
        bad = collision | deep
        bad[1:] |= step
        bad[:-1] |= step
        if not bad.any():
            break
        rejected |= bad
        # Smooth the transition back to the original pose at both edges.
        f = np.clip((distance_transform_edt(~rejected)-1)/7, 0., 1.)
        gain = f*f*(3-2*f)
        previous = p
    else:
        raise RuntimeError('Could not satisfy the safety checks')
    if not np.array_equal(p[~valid], p0[~valid]):
        raise RuntimeError('Tracking gap changed')
    _, after = forward(p, root, mesh.offset, mesh.parent)
    dx = after[:, 7:9]-joints[:, 7:9]
    out = dict(z, pose_matrices=p, sole_y_v94=floor, ankle_delta_v94=dx,
               foot_yaw_v94=yaw*gain[:, None], stance_confidence_v94=confidence,
               correction_gain_v94=gain)
    for field in ['poses', 'body_pose', 'smplh_poses']:
        out[field] = z[field].copy()
    for j in LEGS:
        i = np.flatnonzero((p[:, j] != p0[:, j]).any((1, 2)))
        if len(i):
            angles = vectors(p[i, j].astype(float))
            for key in ['poses', 'smplh_poses']:
                out[key][i, 3*j:3*j+3] = angles
            out['body_pose'][i, 3*j-3:3*j] = angles
    print(f'poses={n} reverted_centres={rejected.sum()} passes={iteration+1} '
          f'max_ankle_mm={1000*norm(dx).max():.3f}', flush=True)
    return out


def process(source, dest, model, library):
    start = time.perf_counter()
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(source, allow_pickle=False) as data:
        z = dict(data)
    validate(z)
    mesh = Mesh(load_model(model, str(z['model_sha256'])), z['betas'], library)
    out = refine(z, mesh)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as f:
        np.savez_compressed(f, **out)
    print(f'{source.name} -> {dest.name} in {time.perf_counter()-start:.2f} s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('input', 'output', 'model', 'collision'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    process(args.input, args.output, args.model, args.collision)
