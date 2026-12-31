import time

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt
from scipy.sparse import bsr_matrix, diags, eye, kron

import anchor
import mount_joint_coupled
from contact import ground_track
from motion import blocks


body = anchor.body
norm = anchor.norm


def local(head, vector):
    return np.einsum('ni,nij->nj', vector, head)


def world(head, vector):
    return np.einsum('nij,nj->ni', head, vector)


def geometry(track, mesh, hand):
    pose = track['support_pose'].copy()
    pose[:, 16:22] = track['initial_local'][:, 16:22]
    rotations, joints = body.forward(pose, track['root_translation'], mesh.offset, mesh.parent)
    center = joints[:, 15] + rotations[:, 15] @ track['head_camera'][:3, 3]
    camera = track['camera_world']
    valid = track['tracking_valid']
    np.testing.assert_allclose(center[valid], camera[valid, :3, 3], atol=2e-6, rtol=0)
    seen = track['visible'] & valid[:, None]
    wrist = hand['joints3d_fit'][track['video_frame_index']][:, :, 0]
    if np.any(seen) and not np.isfinite(wrist[seen]).all():
        raise ValueError('Nonfinite ViDiHand wrist observation')
    rays = np.where(seen[..., None], wrist, 0.) @ camera[:, :3, :3].swapaxes(1, 2)
    lengths = norm(mesh.offset[18:20]) + norm(mesh.offset[20:22])
    return center, rays + center[:, None] - joints[:, 16:18], joints[:, 20:22] - joints[:, 16:18], lengths


def solve_block(raw, target, prior, lengths, seen, joint=True):
    count = len(raw)
    usable = np.isfinite(raw).all(1)
    raw = np.where(usable[:, None], raw, 0.)
    trust = usable / (1 + (norm(raw) / .075) ** 4)
    system = diags(1 + 1.7 * trust)
    rhs = 1.7 * trust[:, None] * raw
    if count > 1:
        first = diags([-1., 1.], [0, 1], shape=(count - 1, count))
        speed = np.diff(raw, axis=0)
        match = 24. * (usable[1:] & usable[:-1]) / (1 + (norm(speed) / .016) ** 2)
        system += first.T @ diags(170. + match) @ first
        rhs += first.T @ (match[:, None] * speed)
    if count > 2:
        second = diags([1., -2., 1.], [0, 1, 2], shape=(count - 2, count))
        system += 2400. * second.T @ second
    matrix = kron(system, eye(3), format='csr')
    delta = np.zeros_like(raw, dtype=float)
    for _ in range(10 if joint else 1):
        vector = rhs.copy()
        normal = matrix
        if joint:
            arm = target + delta[:, None]
            distance = norm(arm)
            direction = arm / np.maximum(distance[..., None], 1e-8)
            stretch = distance - lengths + .006
            active = seen & (stretch > 0)
            weight = 5. * active / np.sqrt(1 + (np.maximum(stretch, 0.) / .045) ** 2)
            weight /= 1 + (np.maximum(norm(target) - lengths, 0.) / .22) ** 4
            pull = .16 * seen / np.sqrt(1 + (norm(arm - prior) / .11) ** 2)
            block = np.einsum('nsi,nsj,ns->nij', direction, direction, weight)
            block += pull.sum(1)[:, None, None] * np.eye(3)
            offsets = np.arange(count + 1)
            normal = matrix + bsr_matrix((block, offsets[:-1], offsets), shape=matrix.shape)
            radial = (direction * delta[:, None]).sum(-1) - stretch
            vector += ((weight * radial)[..., None] * direction + pull[..., None] * (prior - target)).sum(1)
        bands = np.zeros((min(7, 3 * count), 3 * count))
        for diagonal in range(len(bands)):
            bands[diagonal, :3 * count - diagonal] = normal.diagonal(-diagonal)
        proposal = solveh_banded(bands, vector.ravel(), lower=True).reshape(-1, 3)
        if not joint or np.max(norm(proposal - delta)) < .00001:
            delta = proposal
            break
        delta += .65 * (proposal - delta)
    return delta / np.sqrt(1 + (norm(delta)[:, None] / .05) ** 2)


def mount(track, info, head):
    center, target, prior, lengths = info
    valid = track['tracking_valid']
    raw = track['native_camera'][:, :3, 3] - center
    target_local, prior_local = target @ head, prior @ head
    offsets = np.zeros_like(center)
    for section in blocks(track):
        if np.unique(track['map_segment'][section]).size != 1:
            raise ValueError('Camera fit crosses a map change')
        offsets[section] = solve_block(local(head[section], raw[section]), target_local[section],
                                       prior_local[section], lengths, track['visible'][section], True)
    delta = world(head, offsets)
    delta[~valid] = 0.
    if not np.isfinite(delta).all() or norm(delta[valid]).max(initial=0.) > .050001:
        raise FloatingPointError('Invalid head-local camera residual')
    return delta


def protect(old, track, mesh):
    valid = old['tracking_valid']
    edge = old['edge']
    buffers = anchor.mesh_data(mesh, track)
    segments = blocks(old)
    reference = old['pose_matrices'][:, 16:22]
    fingers = old['hand_pose_matrices']
    delta = body.vectors(reference.swapaxes(-1, -2) @ track['pose_matrices'][:, 16:22])
    flex = body.vectors(fingers.swapaxes(-1, -2) @ track['hand_pose_matrices'])

    def acceleration(pose):
        joints = body.forward(pose, old['root_translation'], mesh.offset, mesh.parent)[1][:, 18:22]
        return norm(np.diff(joints, 2, axis=0))

    bound = np.maximum(.04, acceleration(old['pose_matrices']) + .00001)
    gain = valid.astype(float)
    blocked = np.zeros_like(valid)
    for attempt in range(16):
        bad = valid & buffers[2][:, 0] & ~old['final_hits'][:, 0]
        abrupt = edge[1:] & edge[:-1] & (acceleration(track['pose_matrices']) > bound).any(1)
        for offset in range(3):
            bad[offset:offset + len(abrupt)] |= abrupt
        if not bad.any():
            track['arm_gain'] = gain
            return buffers
        blocked |= bad
        previous = gain.copy()
        for block in segments:
            if blocked[block].any():
                distance = distance_transform_edt(~blocked[block])
                weight = np.clip((distance - min(attempt, 4)) / 12., 0., 1.)
                gain[block] = weight ** 2 * (3 - 2 * weight)
        rows = np.flatnonzero(gain != previous)
        if not rows.size:
            return None
        pose = track['pose_matrices']
        digits = track['hand_pose_matrices']
        pose[rows, 16:22] = reference[rows] @ body.matrices(delta[rows] * gain[rows, None, None])
        digits[rows] = fingers[rows] @ body.matrices(flex[rows] * gain[rows, None, None, None])
        retained = valid & (gain == 0)
        pose[retained, 16:22] = reference[retained]
        digits[retained] = fingers[retained]
        mesh.evaluate(track, pose, rows, buffers)
    return None


def refine(old, initial, mesh, model, rest, hand, stats):
    started = time.monotonic()
    track = dict(old, pose_matrices=old['support_pose'].copy(), **initial)
    ground_track(track, anchor.mesh_data(mesh, track)[1], rest)
    info = geometry(track, mesh, hand)
    head = body.forward(track['pose_matrices'], track['root_translation'], mesh.offset, mesh.parent)[0][:, 15]
    delta = mount(track, info, head)
    track['camera_world'][:, :3, 3] += delta
    extra = mount_joint_coupled.optimize(
        track, mesh, model, rest, hand, head, local(head, delta))
    correction = world(head, extra)
    track['camera_world'][:, :3, 3] += correction
    delta += correction
    if not np.isfinite(delta).all() or norm(delta).max() > .050001:
        raise FloatingPointError('Invalid joint camera residual')
    buffers = protect(old, track, mesh)
    if buffers is None:
        stats.update(mount_joint='GUARD_FALLBACK', fallback=True)
        stats['fit_s'] = old['fit_seconds'] = old['fit_seconds'] + time.monotonic() - started
        return old
    _, sole, hits = buffers
    gain = track['arm_gain']
    track['camera_world'][:, :3, 3] -= (1 - gain[:, None]) * delta
    ground_track(track, sole, rest)
    rotations, joints = body.forward(track['pose_matrices'], track['root_translation'], mesh.offset, mesh.parent)
    center = joints[:, 15] + rotations[:, 15] @ track['head_camera'][:3, 3]
    shift = delta * gain[:, None]
    valid = track['tracking_valid']
    np.testing.assert_allclose((track['camera_world'][:, :3, 3] - center)[valid], shift[valid], atol=2e-6, rtol=0)
    np.testing.assert_allclose(track['sole_y'][valid].min(1), 0., atol=2e-6)
    np.testing.assert_array_equal(track['pose_matrices'][:, :16], old['pose_matrices'][:, :16])
    np.testing.assert_array_equal(track['root_translation'][:, ::2], old['root_translation'][:, ::2])
    np.testing.assert_array_equal(track['camera_world'][:, :3, :3], old['camera_world'][:, :3, :3])
    if (valid & hits[:, 0] & ~old['final_hits'][:, 0]).any():
        raise RuntimeError('Mount-joint introduced an arm collision')
    track.update(final_hits=hits, camera_delta=shift, camera_delta_local=local(head, shift),
                 camera_delta_fit=delta, smpl_center=center,
                 mount_joint_seconds=time.monotonic() - started)
    track['fit_seconds'] += track['mount_joint_seconds']
    stats.update(mount_joint='APPLIED', mount_joint_s=track['mount_joint_seconds'], fit_s=track['fit_seconds'],
                 camera_delta_mm_p95=float(np.percentile(norm(shift[valid]) * 1000, 95)),
                 arm_guarded=int(((gain < 1) & valid).sum()), collisions=hits[valid].sum(0).tolist())
    return track
