import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from native import ROOT, PROJECT, SESSIONS, KEYS

TIPS = np.array([[2746, 2319, 2445, 2556, 2673], [6191, 5782, 5905, 6016, 6133]])
CASES = {'113310': 151.99, '172032': 158.95, '142256': 42.77}


def read(path):
    return gzip.decompress(path.read_bytes())


def norm(array):
    return np.linalg.norm(array, axis=-1)


def rig():
    buf = read(PROJECT / 'anthro176/web/assets/base.gz')
    offset = 0

    def take(dtype, count):
        nonlocal offset
        array = np.frombuffer(buf, dtype, count, offset)
        offset += array.nbytes
        return array

    count = int(take('<u4', 1)[0])
    parents = take('<i4', 52)
    joints = take('<f4', 156).reshape(-1, 3)
    base = take('<f4', 20670).reshape(-1, 3)
    weights = take('<f4', 6890*8).reshape(-1, 8)
    bones = take('u1', 6890*8).reshape(-1, 8)
    take('<u2', 13776*3)
    sizes = take('<u4', count*2).reshape(-1, 2)
    pairs = [(take('<u2', int(rows)), take('<u2', int(cols))) for rows, cols in sizes]
    feet = [np.flatnonzero(np.isin(bones[:, 0], [7+side, 10+side])) for side in range(2)]
    ids = np.concatenate((TIPS.ravel(), *feet))
    selected = (3*ids[:, None]+np.arange(3)).ravel()
    blends = np.zeros((459, len(selected)), np.float32)
    for rows, cols in pairs:
        block = take('<i2', len(rows)*len(cols)).reshape(len(rows), -1)
        _, source, dest = np.intersect1d(rows, selected, return_indices=True)
        blends[np.ix_(cols, dest)] = block[source].T * 5e-7
    assert offset == len(buf)
    return parents, joints, base[ids], weights[ids], bones[ids], blends, len(feet[0])


def geometry(root, pose, model):
    parents, rest, template, weights, bones, blends, left_count = model
    rotation = np.empty_like(pose)
    position = np.empty(pose.shape[:2]+(3,), np.float32)
    rotation[:, 0] = pose[:, 0]
    position[:, 0] = root
    for joint in range(1, 52):
        parent = parents[joint]
        rotation[:, joint] = rotation[:, parent] @ pose[:, joint]
        position[:, joint] = position[:, parent] + rotation[:, parent] @ (rest[joint] - rest[parent])
    shift = position - np.einsum('nbij,bj->nbi', rotation, rest)
    delta = pose[:, 1:] - np.eye(3, dtype=np.float32)
    verts = template + (delta.reshape(len(root), -1) @ blends).reshape(len(root), -1, 3)
    skin = np.zeros_like(verts)
    for joint in np.unique(bones):
        idx, slot = np.where((bones == joint) & (weights > 0))
        skin[:, idx] += (verts[:, idx] @ rotation[:, joint].transpose(0, 2, 1) + shift[:, joint, None]) * weights[idx, slot, None]
    hands = np.concatenate([position[:, 20:22, None], position[:, 22:].reshape(-1, 2, 15, 3),
                            skin[:, :10].reshape(-1, 2, 5, 3)], axis=2)
    soles = []
    for foot in (skin[:, 10:10+left_count], skin[:, 10+left_count:]):
        soles.append(foot[np.arange(len(root)), foot[:, :, 1].argmin(1)])
    return position[:, :22], hands, np.stack(soles, 1), rotation[:, 15]


def decode(session, tag='balanced'):
    key, count = session['id'], session['n']
    data = read(ROOT.parent / f'v17_motion/web/assets/{key}_all.gz')
    stride = 428*count + ((count+3)//4)*4
    tracks = session['detail']['order']
    assert len(data) == stride*len(tracks)
    offset = list(tracks).index(tag)*stride
    root = np.frombuffer(data, '<f4', 3*count, offset).reshape(-1, 3)
    quat = np.frombuffer(data, '<i2', 208*count, offset+12*count).reshape(count, 52, 4).copy()
    if tracks[tag]:
        parent = list(tracks).index(tracks[tag])*stride
        quat += np.frombuffer(data, '<i2', 208*count, parent+12*count).reshape(count, 52, 4)
    return root, quat.cumsum(0, dtype=np.int16)


def project(points, ref):
    raw = points @ ref['rotL']
    pixels = cv2.fisheye.projectPoints(raw.astype(float).reshape(-1, 1, 3), np.zeros(3),
                                       np.zeros(3), ref['K'], ref['D'])[0].reshape(*raw.shape[:-1], 2)
    pixels[raw[..., 2] <= .035] = np.nan
    return pixels


def extract(session, model):
    key, count = session['id'], session['n']
    view = read(ROOT.parent / f'v12_general/web/assets/{key}_view.gz')
    time = np.frombuffer(view, '<f8', count)
    frame = np.frombuffer(view, '<i4', count, 56*count)
    valid = np.frombuffer(view, 'u1', count, 60*count).astype(bool)
    assert np.all(np.diff(frame) == 1) and valid.sum() == session['nok']
    source = read(ROOT.parent / f'v14_anchor/web/assets/{key}_camset.gz')
    camera = np.frombuffer(source, '<f4', count*48).reshape(4, count, 3, 4)[-1]
    ref = dict(np.load(PROJECT / f'clean11/results/{key}/reference.npz'))
    root, quat = decode(session)
    chunks = []
    for start in range(0, count, 256):
        subset = slice(start, start+256)
        local = Rotation.from_quat(quat[subset].reshape(-1, 4)).as_matrix().reshape(-1, 52, 3, 3)
        chunks.append(geometry(root[subset], local.astype('f'), model))
    joints, hands, feet, head = [np.concatenate(part) for part in zip(*chunks)]
    raw = read(PROJECT / f'stage_review/web/assets/{key}_man.xyz.gz')
    target = np.frombuffer(raw, '<i2').reshape(count, 2, 21, 3).cumsum(0, dtype=np.int16)/2000.
    visible = ref['good'].astype(bool) & valid[:, None]
    assert np.max(abs(target[:, :, 0][visible] - ref['obs'][visible])) < .00026
    predicted = (hands - camera[:, None, None, :, 3]) @ camera[:, None, :, :3]
    shoulder = (joints[:, 16:18]-camera[:, None, :, 3]) @ camera[:, :, :3]
    head_gap = norm(joints[:, 15]+head@ref['M'][:3, 3]-camera[:, :, 3])
    depth = np.load(PROJECT / f'full/tmp/{key}_depth.npz')
    model_height = depth['h'][frame]
    planes = depth['planes']
    mesh_id = np.full(count, -1, dtype=int)
    for number, mesh in enumerate(session['meshes']):
        if mesh['name']:
            mesh_id[mesh['start']:mesh['end']] = number
    store = ROOT / 'evidence'
    store.mkdir(exist_ok=True)
    np.savez_compressed(store / f'{key}.npz', time=time, frame=frame, valid=valid, camera=camera,
                        root=root, feet=feet, shoulder=shoulder, head_gap=head_gap, mesh_id=mesh_id,
                        visible=visible, predicted=predicted, target=target.astype('f'),
                        model_height=model_height, planes=planes)
    if key in CASES:
        index = np.argmin(abs(time-CASES[key]))
        print(key, index, frame[index]+1, 'feet', feet[index], 'root', root[index], 'camera', camera[index, :, 3],
              'head gap', head_gap[index], 'prior', model_height[index])
        print('shoulder', shoulder[index], 'wrist', predicted[index, :, 0], 'obs', target[index, :, 0],
              'reach', norm(shoulder[index]-target[index, :, 0]), 'length',
              norm(joints[index, 16:18]-joints[index, 18:20])+norm(joints[index, 20:22]-joints[index, 18:20]))
        for label, values in [('3D mm', norm(predicted-target)*1000),
                              ('pixels', norm(project(predicted, ref)-project(target, ref)))]:
            print(label, 'wrist', values[index, :, 0], 'hand', values[index].mean(1))
    print('verified', key, valid.sum(), ((feet[:, :, 1].min(1)>.10)&valid).sum(), flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    body = rig()
    for item in sorted(SESSIONS['sessions'], key=lambda row: row['id'] not in CASES):
        extract(item, body)
