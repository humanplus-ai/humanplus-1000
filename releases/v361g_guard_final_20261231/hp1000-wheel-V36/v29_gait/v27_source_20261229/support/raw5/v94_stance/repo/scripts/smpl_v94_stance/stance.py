"""Bounded yaw and planar slip correction for a single continuous 30 Hz track."""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, minimum_filter1d


def norm(x):
    return np.linalg.norm(x, axis=-1)


def integrate(speed, weight, vel_prior, accel_prior):
    """Least squares on a path with a velocity cost and a bending penalty."""
    n = len(speed) + 1
    edge = weight + vel_prior
    ab = np.zeros((3, n))
    ab[0] = 1
    ab[0, 1:] += edge
    ab[0, :-1] += edge
    ab[1, :-1] = -edge
    for i, factor in enumerate((1, 4, 1)):
        ab[0, i:i+n-2] += factor * accel_prior
    ab[1, :-2] -= 2 * accel_prior
    ab[1, 1:-1] -= 2 * accel_prior
    ab[2, :-2] = accel_prior
    rhs = np.zeros((n, speed.shape[1]))
    rhs[:-1] += weight[:, None] * speed
    rhs[1:] -= weight[:, None] * speed
    return solveh_banded(ab, rhs, lower=True)


def xz_rotate(points, angle):
    c, s = np.cos(angle[:, None]), np.sin(angle[:, None])
    x, z = points[..., 0], points[..., 1]
    return np.stack((x*c + z*s, z*c - x*s), axis=-1)


def fit(foot, ankle, strength=700., yaw_limit=4., cap=.014, gate=.014):
    """Return ankle XZ deltas (metres), world yaw (radians), edge confidence."""
    xz = foot[:, :, (0, 2)]
    h = foot[:, :, 1]
    delta = np.diff(xz, axis=0)
    # Motion evidence and proximity must persist across both ends of an edge.
    low = np.clip((.034 - np.maximum(h[:-1], h[1:])) / .010, 0., 1.)
    speed = norm(delta.mean(axis=1))
    rolling = gaussian_filter1d(speed, 1.1)
    conf = np.clip((gate - rolling) / (.75*gate), 0., 1.)
    conf *= np.clip(low.sum(1) / 6, 0., 1.)
    weight = low / np.maximum(low.sum(1, keepdims=True), 1.)
    mid = (xz[:-1] + xz[1:]) * .5
    centered = mid - (mid * weight[..., None]).sum(axis=1, keepdims=True)
    tangent = centered[..., ::-1] * [1., -1.]
    radius2 = (norm(tangent)**2 * weight).sum(1)
    omega = (np.sum(delta*tangent, axis=2) * weight).sum(1) / (radius2 + .00005)
    yaw = integrate(omega[:, None], strength*conf*radius2/.006, 5., 22.)[:, 0]
    yaw = np.clip(yaw, -np.deg2rad(yaw_limit), np.deg2rad(yaw_limit))
    relative = xz - ankle[:, None, (0, 2)]
    adjusted = xz + xz_rotate(relative, yaw) - relative
    vel = np.diff(adjusted, axis=0)
    q = np.zeros((len(foot), 2))
    for _ in range(5):
        mag = norm(vel + np.diff(q, axis=0)[:, None])
        robust = weight * (.0005 / np.hypot(mag, .00012))
        mass = robust.sum(1)
        target = (vel * robust[..., None]).sum(1) / np.maximum(mass[:, None], 1.e-10)
        q = integrate(target, strength*conf*mass, 2., 16.)
        q *= np.minimum(1., cap/np.maximum(norm(q), 1.e-10))[:, None]
    return q, yaw, conf


def proposals(feet, joints, valid):
    """Never mix sides, or fit across a tracking gap. No contact labels needed."""
    move = np.zeros((len(valid), 2, 3))
    turn = np.zeros((len(valid), 2))
    confidence = np.zeros_like(turn)
    edges = np.diff(np.r_[False, valid, False].astype(int))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if stop - start < 8:
            continue
        seg = slice(start, stop)
        fade = np.ones(stop - start)
        if start > 0:
            fade[:6] = np.linspace(0, 1, 6)
        if stop < len(valid):
            fade[-6:] = np.minimum(fade[-6:], np.linspace(1, 0, 6))
        for b in range(2):
            ankle = joints[seg, 7+b]
            q, yaw, score = fit(feet[seg, b*24:b*24+24], ankle)
            # At a straight knee, avoid requests that cannot preserve ankle height.
            leg = ankle - joints[seg, 1+b]
            xz = leg[:, [0, 2]]
            along = (xz*q).sum(1)
            sq = (q*q).sum(1)
            reach = np.clip((np.sqrt(along**2 + sq*.00045) - along) /
                            np.maximum(sq, 1.e-15), 0., 1.)
            reach[sq < 1.e-14] = 1.
            gain = minimum_filter1d(reach, size=3)
            q *= np.minimum(reach, gaussian_filter1d(gain, 1.))[:, None]
            move[seg, b, :][:, [0, 2]] = q * fade[:, None]
            turn[seg, b] = yaw * fade
            confidence[start+1:stop, b] = score
    return move, turn, confidence
