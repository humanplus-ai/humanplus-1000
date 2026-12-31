"""SMPL-H forward kinematics, skinning and mesh checks, CPU only."""
import ctypes
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from smplx.lbs import lbs

from stance import norm


def matrices(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape[:-1]+(3, 3))


def vectors(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-2]+(3,))


def unit(a):
    return a / np.maximum(norm(a)[:, None], 1.e-12)


def align(a, b):
    u, v = unit(a), unit(b)
    axis = np.cross(u, v)
    angle = np.arctan2(norm(axis), (u*v).sum(1))
    return matrices(unit(axis)*angle[:, None])


def forward(p, root, offsets, parent):
    world = p[:, :22].astype(float)
    joints = np.empty((len(p), 22, 3))
    joints[:, 0] = root
    for i in range(1, 22):
        par = parent[i]
        world[:, i] = world[:, par] @ world[:, i]
        joints[:, i] = joints[:, par] + world[:, par] @ offsets[i]
    return world, joints


def leg_ik(p, world, joints, move, yaw):
    """Two-bone IK with a retained bend plane and a world-space yaw target."""
    out = p.copy()
    for side in (0, 1):
        ix = np.flatnonzero((norm(move[:, side]) > 2.e-7) | (yaw[:, side] != 0))
        if not len(ix):
            continue
        h, k, a = (joints[ix, i+side] for i in (1, 4, 7))
        u, v = norm(k-h), norm(a-k)
        target = a + move[ix, side] - h
        axis = unit(target)
        def flex(length):
            return np.arccos(np.clip((length**2-u*u-v*v)/(2*u*v), -1., 1.))
        initial = flex(norm(a-h))
        bend = np.clip(flex(norm(target)), np.maximum(initial-.20, np.minimum(initial, .075)),
                       np.minimum(initial+.23, np.maximum(initial, 2.55)))
        length = np.sqrt(u*u+v*v+2*u*v*np.cos(bend))
        along = (length**2+u*u-v*v)/(2*length)
        normal = unit(np.cross(k-h, a-k))
        pole = unit(np.cross(axis, normal))
        knee = h + along[:, None]*axis + np.sqrt(np.maximum(0, u*u-along**2))[:, None]*pole
        ankle = h + length[:, None]*axis
        thigh = align(k-h, knee-h) @ world[ix, 1+side]
        shank = align(a-k, ankle-knee) @ world[ix, 4+side]
        foot = matrices(yaw[ix, side, None]*[0., 1., 0.]) @ world[ix, 7+side]
        out[ix, 1+side] = np.linalg.solve(world[ix, 0], thigh)
        out[ix, 4+side] = np.linalg.solve(thigh, shank)
        out[ix, 7+side] = np.linalg.solve(shank, foot)
    return out


def load_model(path, digest):
    raw = Path(path).read_bytes()
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            raw = archive.read('male/model.npz')
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Model digest differs from motion metadata')
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return {k: data[k] for k in ('v_template', 'shapedirs', 'posedirs', 'weights',
                                      'J_regressor', 'f', 'kintree_table')}


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


class Mesh:
    def __init__(self, model, beta, library):
        self.rest = np.ascontiguousarray(model['v_template'], dtype='d')
        self.faces = np.ascontiguousarray(model['f'], dtype='i')
        w = model['weights']
        if (self.rest.shape != (6890, 3) or w.shape != (6890, 52) or
                self.faces.shape != (13776, 3) or self.faces.min() < 0 or
                self.faces.max() >= len(w)):
            raise ValueError('Expected standard SMPL-H topology')
        self.parent = model['kintree_table'][0].astype(np.int64)
        self.parent[0] = -1
        self.beta = tensor(beta).reshape(1, 16)
        self.args = [tensor(self.rest), tensor(model['shapedirs']),
                     tensor(model['posedirs'].reshape(-1, 459).T),
                     tensor(model['J_regressor']), torch.tensor(self.parent), tensor(w)]
        v = self.rest + model['shapedirs'] @ beta
        j = model['J_regressor'] @ v
        self.offset = j-j[self.parent]
        self.offset[0] = 0
        self.feet, self.sample = [], []
        for ankle, toe in ((7, 10), (8, 11)):
            ids = np.flatnonzero(np.isin(w.argmax(1), [ankle, toe]))
            self.feet.append(ids)
            proj = (v[ids]-j[ankle]) @ (j[toe]-j[ankle])
            for mask in (proj <= np.median(proj), proj > np.median(proj)):
                region = ids[mask]
                self.sample.extend(region[np.argsort(v[region, 1])[:12]])
        self.sample = np.asarray(self.sample)
        major = w[self.faces].sum(1).argmax(1)
        groups = ([1,4,7,10], [2,5,8,11], [16], [17], [18], [19],
                  [20,*range(22,37)], [21,*range(37,52)])
        self.labels = np.zeros(len(major), dtype='i')
        for label, ids in enumerate(groups, 1):
            self.labels[np.isin(major, ids)] = label
        self.run = ctypes.CDLL(str(library.resolve())).run
        ptr, num = ctypes.c_void_p, ctypes.c_int
        self.run.argtypes = [ptr, ptr, ptr, num, ptr, num, num, ptr]
        self.run.restype = None
        self.geometry = None

    def flags(self, vertices):
        x = np.ascontiguousarray(vertices, dtype='d')
        if x.shape[1:] != self.rest.shape or not np.isfinite(x).all():
            raise ValueError('Invalid mesh')
        h = np.zeros((len(x), 9, 9), dtype='i')
        self.run(self.rest.ctypes.data, self.faces.ctypes.data, self.labels.ctypes.data,
                 len(self.faces), x.ctypes.data, len(self.rest), len(x), h.ctypes.data)
        arm = h[:, :3, 5:9].sum((1, 2))
        for a in (3, 5, 7):
            for b in (4, 6, 8):
                arm += h[:, min(a, b), max(a, b)]
        return np.stack((arm, h[:, 1, 2], h[:, 0, 1:3].sum(1)), axis=1) > 0

    @torch.no_grad()
    def evaluate(self, z, p, indices, buffers):
        points, floor, hits = buffers
        if self.geometry is None or len(self.geometry[0]) != len(p):
            self.geometry = (np.full((len(p), 52, 3, 3), np.nan, dtype=np.float32),
                             np.empty((len(p), len(self.sample), 3), dtype=np.float32),
                             np.empty((len(p), 2), dtype=np.float32), np.empty((len(p), 3), dtype=bool))
        rotations, local_points, local_floor, local_hits = self.geometry
        for start in range(0, len(indices), 90):
            rows = indices[start:start+90]
            sequence = tensor(np.concatenate((p[rows, :22], z['hand_pose_matrices'][rows].reshape(-1,30,3,3)), 1))
            if not np.array_equal(rotations[rows], sequence.numpy()):
                vertices, joints = lbs(self.beta.expand(len(rows), -1), sequence, *self.args, pose2rot=False)
                relative = (vertices-joints[:, :1]).numpy()
                local_hits[rows] = self.flags(relative)
                local_points[rows] = relative[:, self.sample]
                for side, ids in enumerate(self.feet):
                    local_floor[rows, side] = relative[:, ids, 1].min(1)
                rotations[rows] = sequence.numpy()
            root = z['root_translation'][rows].astype(float)
            hits[rows] = local_hits[rows]
            points[rows] = local_points[rows] + root[:, None]
            floor[rows] = local_floor[rows] + root[:, 1:2]
