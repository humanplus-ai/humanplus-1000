import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, minimum_filter1d

import body
from bench import benchmark, HERE, update_pose
from refine_stance import LEGS, angular_step
from stance import fit


def smooth_path(velocity, weight, center, bending, prior):
    size = len(center)
    edge = weight + prior
    band = np.zeros((3, size))
    band[0] = 1
    band[0, 1:] += edge
    band[0, :-1] += edge
    band[1, :-1] = -edge
    rhs = np.zeros_like(center)
    rhs[:-1] += weight[:, None] * velocity
    rhs[1:] -= weight[:, None] * velocity
    curvature = np.diff(center, 2, axis=0)
    for offset, factor in enumerate((1, -2, 1)):
        region = slice(offset, size - 2 + offset)
        band[0, region] += factor**2 * bending
        rhs[region] -= factor * bending * curvature
    band[1, :-2] -= 2 * bending
    band[1, 1:-1] -= 2 * bending
    band[2, :-2] = bending
    return solveh_banded(band, rhs, lower=True)


def solve(feet, joints, strength=1600., bending=100., prior=5., limit=.025):
    velocity = np.diff(feet[:, :, ::2], axis=0)
    height = feet[:, :, 1]
    close = np.clip((.035 - np.maximum(height[1:], height[:-1])) / .012, 0, 1)
    speed = np.linalg.norm(velocity.reshape(len(velocity), 2, 24, 2).mean(2), axis=2)
    trusted = np.clip((.016 - gaussian_filter1d(speed, 1.2, axis=0)) / .012, 0, 1)
    support = close * np.repeat(trusted, 24, axis=1)
    support /= np.maximum(8., support.sum(1, keepdims=True))
    center = joints[:, :16, ::2].mean(1)
    shift = np.zeros_like(center)
    for iteration in range(5):
        residual = np.linalg.norm(velocity + np.diff(shift, axis=0)[:, None], axis=2)
        weights = support * (.0006 / np.hypot(residual, .00025))
        mass = weights.sum(1)
        target = np.einsum('nki,nk->ni', velocity, weights) / np.maximum(mass[:, None], 1e-12)
        shift = smooth_path(target, strength * mass, center, bending, prior)
        shift *= np.minimum(1., limit / np.maximum(np.linalg.norm(shift, axis=1, keepdims=True), 1.e-12))
    return shift


def translate(track, feet, joints, **kwargs):
    valid = track['tracking_valid']
    delta = np.zeros_like(track['root_translation'], dtype=float)
    delta[valid, 1] = -track['sole_y_v93'][valid].min(1)
    feet = feet + delta[:, None]
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    for start, stop in boundaries:
        if stop - start >= 3:
            delta[start:stop, ::2] = solve(feet[start:stop], joints[start:stop], **kwargs)
    root = (track['root_translation'] + delta).astype(track['root_translation'].dtype)
    delta = root.astype(float) - track['root_translation']
    camera = track['camera_world'].copy()
    camera[:, :3, 3] += delta
    return dict(track, root_translation=root, transl=(track['transl'] + delta).astype(track['transl'].dtype),
                camera_world=camera, shift_v23=delta, sole_y_v23=track['sole_y_v93'] + delta[:, 1:2])


def swings(feet, floor, valid):
    rise = np.zeros_like(floor)
    for start, stop in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
        if stop - start < 8:
            continue
        segment = slice(start, stop)
        center = feet[segment, :, ::2].reshape(-1, 2, 24, 2).mean(2)
        speed = np.linalg.norm(np.gradient(center, axis=0), axis=2) * 30
        speed = gaussian_filter1d(speed, 1.5, axis=0)
        height = floor[segment] - floor[segment].min(1, keepdims=True)
        moving = np.clip((speed - .15) / .75, 0., 1.)
        planted = np.clip((.42 - speed[:, ::-1]) / .34, 0., 1.)
        clearance = .055 * moving * planted
        lift = np.clip(clearance - height, 0., .034)
        rise[segment] = gaussian_filter1d(lift, 1.8, axis=0, mode='constant')
    return rise


def smooth_swing(candidate, feet, valid, sigma):
    filtered = candidate.copy()
    for start, stop in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
        if stop - start < 8:
            continue
        segment = slice(start, stop)
        center = feet[segment, :, ::2].reshape(-1, 2, 24, 2).mean(2)
        speed = np.linalg.norm(np.gradient(center, axis=0), axis=2) * 30
        weight = gaussian_filter1d(np.clip(speed / .45, 0., 1.), 2., axis=0)
        matrices = candidate[segment, LEGS].astype(float)
        mean = gaussian_filter1d(matrices, sigma, axis=0, mode='nearest')
        angular = body.vectors(mean @ matrices.swapaxes(-1, -2))
        angular *= np.tile(weight, (1, 3))[:, :, None]
        filtered[segment, LEGS] = body.matrices(angular) @ matrices
    return filtered


def stance(feet, joints, valid):
    move = np.zeros((len(valid), 2, 3))
    yaw = np.zeros((len(valid), 2))
    confidence = np.zeros_like(yaw)
    for start, stop in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
        if stop - start < 8:
            continue
        segment = slice(start, stop)
        for side in (0, 1):
            ankle = joints[segment, 7 + side]
            foot = feet[segment, 24 * side:24 * (side + 1)]
            offset, turn, support = fit(foot, ankle, strength=2100., cap=.022, gate=.016)
            lever = (ankle - joints[segment, 1 + side])[:, ::2]
            along = (lever * offset).sum(1)
            squared = (offset**2).sum(1)
            reach = (np.sqrt(along**2 + squared * .00045) - along) / np.maximum(squared, 1.e-15)
            reach = np.where(squared < 1.e-14, 1., np.clip(reach, 0., 1.))
            gain = np.minimum(reach, gaussian_filter1d(minimum_filter1d(reach, 3), 1.))
            move[segment, side, ::2] = offset * gain[:, None]
            yaw[segment, side] = turn
            confidence[start+1:stop, side] = support
    return move, yaw, confidence


def refine(track, mesh, model, sigma=1.25):
    pose = track['pose_matrices']
    valid = track['tracking_valid']
    size = len(valid)
    world, joints = body.forward(pose, track['root_translation'], mesh.offset, mesh.parent)
    feet = np.empty((size, 48, 3))
    floor = np.empty((size, 2))
    hits = np.zeros((size, 3), bool)
    buffers = feet, floor, hits
    mesh.evaluate(track, pose, np.arange(size), buffers)
    old_hits = hits.copy()
    base = translate(track, feet, joints, strength=500., bending=500., prior=2., limit=.018)
    shift = base['shift_v23']
    move, yaw, confidence = stance(feet + shift[:, None], joints + shift[:, None], valid)
    move[:, :, 1] = swings(feet, floor, valid)
    target = body.leg_ik(pose, world, joints, move, yaw)
    if sigma:
        target = smooth_swing(target, feet, valid, sigma)
    correction = body.vectors(target[:, LEGS].astype(float) @ pose[:, LEGS].astype(float).swapaxes(-1, -2))
    limit = np.maximum(angular_step(pose) + .001, 9.)
    rejected = np.zeros(size, bool)
    previous = pose
    gain = np.ones(size)
    for iteration in range(20):
        candidate = target.copy()
        fade_ids = np.flatnonzero((gain < 1) & valid)
        if len(fade_ids):
            adjusted = body.matrices(correction[fade_ids] * gain[fade_ids, None, None])
            candidate[fade_ids[:, None], LEGS] = adjusted @ pose[fade_ids[:, None], LEGS]
            candidate[gain == 0] = pose[gain == 0]
        changes = np.flatnonzero((candidate != previous).any((1, 2, 3)))
        mesh.evaluate(track, candidate, changes, buffers)
        bad = (hits & ~old_hits).any(1)
        abrupt = (angular_step(candidate) > limit) & valid[1:] & valid[:-1]
        bad[1:] |= abrupt
        bad[:-1] |= abrupt
        if not bad.any():
            break
        rejected |= bad
        for start, stop in np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2):
            blocked = rejected[start:stop]
            if blocked.any():
                fade = np.clip((distance_transform_edt(~blocked) - 1) / 7, 0., 1.)
                gain[start:stop] = fade**2 * (3 - 2 * fade)
        previous = candidate
    else:
        raise RuntimeError('Unresolved leg safety checks')
    output = update_pose(base, candidate)
    root = output['root_translation']
    root[valid, 1] = track['root_translation'][valid, 1] - floor[valid].min(1)
    delta = root.astype(float) - track['root_translation']
    output['shift_v23'] = delta
    output['transl'] = (track['transl'] + delta).astype(track['transl'].dtype)
    output['camera_world'][:, :3, 3] = track['camera_world'][:, :3, 3] + delta
    output['sole_y_v23'] = floor + delta[:, 1:2]
    output['gain_v23'] = gain
    output['confidence_v23'] = confidence
    print('guarded', rejected.sum(), 'passes', iteration + 1, flush=True)
    return output


if __name__ == '__main__':
    benchmark('fast1', refine, library=HERE / 'regions.so')
