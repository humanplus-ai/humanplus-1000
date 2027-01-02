import ast
import hashlib
import sys
from pathlib import Path

import numpy as np


root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
body = root / 'hp1000-wheel-V36'


def verify_manifest(manifest, count):
    entries = set()
    for line in manifest.read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        path = (manifest.parent / name).resolve()
        if manifest.parent.resolve() not in path.parents or path in entries:
            raise ValueError(f'Invalid or duplicate entry: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
        entries.add(path)
    if len(entries) != count:
        raise ValueError(f'Expected {count} entries in {manifest}, got {len(entries)}')
    return entries


inner = verify_manifest(body / 'SHA256SUMS', 89)
outer = verify_manifest(root / 'adapted.sha256', 124)
if not inner.union({(body / 'SHA256SUMS').resolve()}) <= outer:
    raise ValueError('Outer manifest does not cover inner payload and manifest')
print('PASS World payload checksums: inner 89, outer 124')
for name in ('adaptive.py', 'native.py', 'nas_front.py', 'session_parameters.py', 'env.sh',
             'v27_nas_front.py', 'visual.py', 'v15/slam_pipeline/orb_slam3_pipeline/vi_imu_stream.py',
             'v15/slam_pipeline/orb_slam3_pipeline/vi_board_calibration.py',
             'v15/slam_pipeline/orb_slam3_pipeline/slam_stereo.py', 'v15/data/data_process/camera_calibration.py'):
    if (root / 'code' / name).read_bytes() != (body / 'v36_release/adapter' / name).read_bytes():
        raise ValueError('Adapter mismatch: ' + name)
print('PASS session and VI adapter mirrors')


imu_path = body / 'v29_gait/v27_source_20261229/support/raw5/smpl_opt_v3/engine/data/data_process/head_imu.py'
fusion_path = body / 'v36_release/adapter/fusion.py'
code_fusion_path = root / 'code/fusion.py'
scene_path = body / 'v31_batch/scene_map.py'
wheel_path = body / 'v36_release/wheel36.py'
package_path = body / 'v36_release/package.py'
assert all(path.is_file() for path in (imu_path, fusion_path, code_fusion_path, scene_path, wheel_path, package_path))


def extract(path, names):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'np': np, '_UP_SMPL': np.array([0., 1., 0.])}
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


source = imu_path.read_bytes()
namespace = extract(imu_path, ['_so3_exp', '_rotation_between'])
source_acceleration = np.array([0., 0., 9.77])
target_acceleration = np.array([0., 9.81, 0.])
before = source_acceleration.copy()
namespace['_rotation_between'](source_acceleration, target_acceleration)
np.testing.assert_array_equal(source_acceleration, before)
source_acceleration.setflags(write=False)
target_acceleration.setflags(write=False)
namespace['_rotation_between'](source_acceleration, target_acceleration)
assert b'gravity_m_s2 = float(np.linalg.norm(calibration_acceleration))' in source
assert b'"gravity_m_s2": gravity_m_s2' in source
print('PASS head IMU input immutability and gravity magnitude preservation')


fusion_source = fusion_path.read_text(encoding='utf-8')
assert fusion_source == code_fusion_path.read_text(encoding='utf-8')
assert 'def refine_mount(folder, raw, *, apply=False):' in fusion_source
assert 'align_observations(folder, apply_gravity=True)' in fusion_source
assert 'align_observations(folder, apply_gravity=False, original=original)' not in fusion_source
assert 'gravity_guard=\'diagnostic_only\'' in fusion_source
assert 'copy.deepcopy(original)' in fusion_source
assert 'np.isfinite(imu).all(axis=(1, 2))' in fusion_source
assert 'gravity_retry=False' in fusion_source
print('PASS baseline fusion path, deep-copy protection and finite-value guards')


scene_source = scene_path.read_text(encoding='utf-8')
assert 'Invalid map source frame index' in scene_source
assert 'Map frame outside formal depth clock' in scene_source
assert 'RuntimeError' in scene_source
print('PASS scene-map index validation and failure isolation')


wheel_source = wheel_path.read_text(encoding='utf-8')
assert 'if script.is_file():' in wheel_source
assert "'slam_keyframe_table.txt'" in wheel_source
assert "'slam_map_points_detail.txt'" in wheel_source
assert 'scene_map.py' in wheel_source and 'adapter/fusion.py' in wheel_source
package_source = package_path.read_text(encoding='utf-8')
assert 'profile36.py model36.py' in package_source
print('PASS cache provenance and package completeness')
