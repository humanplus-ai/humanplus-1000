import time

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

import anchor
import body
import ground
from motion import blocks
from score import norm, skin


LEGS = [1, 2, 4, 5, 7, 8]


def solve(points, angular, strength, radius):
    velocity = np.diff(points[:, :, ::2], axis=0)
    high = np.maximum(points[1:, :, 1], points[:-1, :, 1])
    close = np.clip((.036 - high) / .024, 0., 1.) ** 2
    weights = close / np.maximum(4., close.sum(1, keepdims=True))
    mean = (velocity * weights[..., None]).sum(1)
    speed = norm(gaussian_filter1d(velocity.mean(1), 1.5, axis=0)) * 30
    observed = np.isfinite(angular)
    rate = gaussian_filter1d(np.where(observed, angular, 0.), 1.5)
    support = 1 / (1 + (speed / .24) ** 4) / (1 + (rate[1:] / 1.2) ** 4)
    support *= observed[1:] & observed[:-1]
    mass = weights.sum(1)
    target = mean / np.maximum(mass[:, None], 1e-8)
    offset = ground.smooth_path(target, strength * mass * support, np.zeros_like(points[:, 0, ::2]), 540., 6.)
    return offset / np.sqrt(1 + (norm(offset)[:, None] / radius) ** 2), support * mass


def candidate(track, mesh, model, strength=1150., radius=.048, sigma=1.35):
    pose = track['pose_matrices'].copy()
    delta = np.zeros((len(pose), 2, 3))
    confidence = np.zeros((len(pose), 2))
    for block in blocks(track):
        if block.stop - block.start < 8 or not sigma:
            continue
        prior = pose[block, LEGS]
        pose[block, LEGS] = anchor.project(anchor.smooth(prior, sigma))
    _, feet = skin(dict(track, pose_matrices=pose), mesh, model)
    for block in blocks(track):
        if block.stop - block.start < 8:
            continue
        for side in range(2):
            points = feet[block, 24 * side:24 * (side + 1)]
            offset, weight = solve(points, track['imu_speed'][block, 5 + side], strength, radius)
            delta[block, side, ::2] = offset
            confidence[block.start + 1:block.stop, side] = weight
    world, joints = body.forward(pose, track['root_translation'], mesh.offset, mesh.parent)
    for side in range(2):
        lever = joints[:, 7 + side] - joints[:, 1 + side]
        change = body.align(lever, lever + delta[:, side])
        thigh = change @ world[:, 1 + side]
        shank = change @ world[:, 4 + side]
        pose[:, 1 + side] = world[:, 0].swapaxes(1, 2) @ thigh
        pose[:, 7 + side] = shank.swapaxes(1, 2) @ world[:, 7 + side]
    original = track['pose_matrices']
    for block in blocks(track):
        missing = (track['gap_seconds'][block, 5:10] > .2).any(1)
        if missing.any():
            fade = np.clip((distance_transform_edt(~missing) - 1) / 8, 0., 1.)
            weight = fade ** 2 * (3 - 2 * fade)
            prior = original[block, LEGS]
            rotation = body.vectors(pose[block, LEGS] @ prior.swapaxes(-1, -2))
            pose[block, LEGS] = body.matrices(rotation * weight[:, None, None]) @ prior
            confidence[block] *= weight[:, None]
    pose[~track['tracking_valid']] = original[~track['tracking_valid']]
    return pose, confidence


def ground_track(track, level, rest):
    valid = track['tracking_valid']
    shift = np.where(valid, -level.min(1), 0.)
    track['root_translation'][:, 1] += shift
    track['camera_world'][:, 1, 3] += shift
    track.update(sole_y=level + shift[:, None], transl=track['root_translation'] - rest[0])
    anchor.pack(track)


def guarded(track, mesh, proposal):
    original = track['pose_matrices']
    limit = np.maximum(9., ground.angular_step(original) + .001)
    buffers = anchor.mesh_data(mesh, track)
    prior = buffers[2].copy()
    pose = proposal.copy()
    delta = body.vectors(pose[:, LEGS] @ original[:, LEGS].swapaxes(-1, -2))
    blocked = np.zeros(len(pose), bool)
    gain = np.ones(len(pose))
    rows = np.flatnonzero(track['tracking_valid'])
    for attempt in range(12):
        mesh.evaluate(track, pose, rows, buffers)
        bad = (buffers[2] & ~prior).any(1)
        abrupt = (ground.angular_step(pose) > limit) & track['edge']
        bad[1:] |= abrupt
        bad[:-1] |= abrupt
        if not bad.any():
            return pose, buffers, gain, False
        blocked |= bad
        previous = gain.copy()
        for block in blocks(track):
            if blocked[block].any():
                fade = np.clip((distance_transform_edt(~blocked[block]) - 1) / 9, 0., 1.)
                gain[block] = fade ** 2 * (3 - 2 * fade)
        rows = np.flatnonzero(previous != gain)
        pose[rows[:, None], LEGS] = body.matrices(delta[rows] * gain[rows, None, None]) @ original[rows[:, None], LEGS]
        pose[gain == 0] = original[gain == 0]
    return original, anchor.mesh_data(mesh, track), np.zeros_like(gain), True


def improve(track, mesh, model, rest, hand, refit):
    started = time.monotonic()
    reference = track['camera_world'].copy()
    root = track['root_translation'].copy()
    proposal, confidence = candidate(track, mesh, model)
    pose, (_, level, hits), gain, fallback = guarded(track, mesh, proposal)
    track.update(pose_matrices=pose, support_pose=pose.copy(), support_hits=hits,
                 contact_confidence=confidence, contact_gain=gain)
    ground_track(track, level, rest)
    support_seconds = time.monotonic() - started
    if refit:
        import fit
        fit.optimize(track, mesh, model, rest, hand, True)
        _, level, hits = anchor.mesh_data(mesh, track)
        ground_track(track, level, rest)
    track.update(final_hits=hits, contact_seconds=support_seconds, fit_seconds=time.monotonic() - started - support_seconds)
    valid = track['tracking_valid']
    np.testing.assert_array_equal(track['root_translation'][:, ::2], root[:, ::2])
    np.testing.assert_array_equal(track['camera_world'][:, :3:2, 3], reference[:, :3:2, 3])
    np.testing.assert_allclose(track['sole_y'][valid].min(1), 0., atol=2e-6)
    world, joints = body.forward(pose, track['root_translation'], mesh.offset, mesh.parent)
    center = joints[:, 15] + world[:, 15] @ track['head_camera'][:3, 3]
    np.testing.assert_allclose(center[valid], track['camera_world'][valid, :3, 3], atol=2e-6)
    return dict(fallback=fallback, guarded=int((gain < 1).sum()), support_s=support_seconds,
                fit_s=track['fit_seconds'], collisions=hits[valid].sum(0).tolist())
