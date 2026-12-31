import gzip
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


work = Path(os.environ['W'])
archive = work / 'v94_stance'
cache = Path('cache/panel')
keys = ['160259', '171642', '165405', '141331', '115027']


def motion(body, roots, fingers=None):
    count = len(body)
    if fingers is None:
        fingers = np.broadcast_to(np.eye(3), (count, 30, 3, 3))
    matrices = np.concatenate((body[:, :22], fingers.reshape(count, 30, 3, 3)), axis=1)
    quaternion = Rotation.from_matrix(matrices.reshape(-1, 3, 3).astype(float)).as_quat().reshape(count, 52, 4)
    dots = (quaternion[1:] * quaternion[:-1]).sum(axis=2)
    quaternion[1:] *= np.cumprod(np.where(dots < 0, -1, 1), axis=0)[..., None]
    packed = np.rint(quaternion * 32767).astype('<i2')
    delta = np.diff(packed, axis=0, prepend=np.zeros_like(packed[:1])).astype('<i2')
    assert np.array_equal(delta.cumsum(axis=0, dtype='<i2'), packed)
    return gzip.compress(roots.astype('<f4').tobytes() + delta.tobytes(), 2, mtime=0)


def prepare(key):
    old = json.loads((archive / 'qa' / f'{key}.json').read_text())
    current = np.load(f'release/{key}.npz')
    original = np.load(f'ref1/{key}.npz')
    initial = np.load(f'initial_graph/{key}.npz')
    indices = current['source_pose_indices']
    assert np.array_equal(initial['utc'][indices], current['timestamps_utc_ns'])
    for field in ['timestamps_utc_ns', 'video_frame_index', 'tracking_valid', 'betas', 'source_pose_indices']:
        assert np.array_equal(original[field], current[field])
    assert np.array_equal(old['vi'], current['video_frame_index'])
    assert np.array_equal(old['valid'], current['tracking_valid'])
    assert np.all(np.diff(old['vi']) > 0)
    for label, result in [('ref', original), ('new', current)]:
        packet = motion(result['pose_matrices'], result['root_translation'], result['hand_pose_matrices'])
        (cache / f'{key}_{label}.gz').write_bytes(packet)
    packet = motion(initial['aligned'][indices], np.zeros((len(indices), 3)))
    (cache / f'{key}_init.gz').write_bytes(packet)
    source, = (work / 'processed').glob(f'session_*_{key}/release/depth_full_float32.h5')
    utc = np.load(str(source) + '.utc.npy')
    filled = np.load(str(source) + '.filled.npy')
    assert np.allclose(np.array(old['ms'][old['prefix']:]), (utc - utc[0]) / 1e6, atol=.006, rtol=0)
    rows = current['video_frame_index'] - old['prefix']
    offset = (utc[rows] - current['timestamps_utc_ns']) / 1e6
    assert np.max(abs(offset)) < 17
    start, stop = int(rows[0]), int(rows[-1]) + 1
    available = []
    with h5py.File(source) as handle, gzip.open(cache / f'{key}_depth.gz', 'wb', compresslevel=2) as output:
        dataset = handle['depth']
        assert handle.attrs['unit'] == 'm' and dataset.shape == (len(utc), 600, 960)
        for index in range(start, stop):
            values = dataset[index][3::6, 3::6]
            valid = np.isfinite(values) & (values > 0) & (values <= 5.1) & filled[index]
            codes = np.where(valid, np.maximum(1, np.rint(values * 50)), 0).astype('u1')
            available.append(int(valid.any()))
            output.write(codes.tobytes())
    mesh = old['variants']['V9.4']['mesh']
    info = {field: old[field] for field in ['id', 'name', 'n', 'vi', 'valid', 'allfeet', 'feet']}
    info.update(mesh=mesh, vertices=old['maps'][mesh], depth=available, offset=offset.round(2).tolist(),
                ref=(1000 * original['sole_y_v94']).round(1).tolist(), new=(1000 * current['sole_y_v23']).round(1).tolist())
    (cache / f'{key}.json').write_text(json.dumps(info, ensure_ascii=False, allow_nan=False))
    print(key, 'depth', sum(available), '/', len(available), 'max offset ms', abs(offset).max(), flush=True)


if __name__ == '__main__':
    cache.mkdir(parents=True, exist_ok=True)
    for session in keys:
        prepare(session)
