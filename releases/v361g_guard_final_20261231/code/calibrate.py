import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.optimize import least_squares
from data.data_process import stereo_calibration as stereo


def repair(folder):
    archive = folder / 'rejected_stereo'
    archive.mkdir()
    for name in ['stereo_calibration.json', 'stereo_calibration_selfcheck.json', 'stereo_corners_cache.npz', 'orbslam3/6.yaml']:
        shutil.copy2(folder / name, archive)
    document = json.loads((archive / 'stereo_calibration.json').read_text())
    extra = document['extrinsics']
    baseline = extra['baseline_m']
    intrinsic = document['intrinsics']
    cameras = [(np.array(intrinsic[eye]['camera_matrix']), np.array(intrinsic[eye]['distortion'])) for eye in ('left', 'right')]
    cache = dict(np.load(archive / 'stereo_corners_cache.npz'))
    corners, image_size, _ = stereo._corners_from_cache(cache)
    half = document['slam']['left_half']
    left, right = corners[half], corners[1-half]
    points = stereo.BoardSpec().object_points().astype(float).reshape(-1, 1, 3)
    frames = sorted(left.keys() & right.keys())
    source, target, flips = [], [], []
    for frame in frames:
        good, axis, center = cv2.fisheye.solvePnP(points, left[frame].astype(float), *cameras[0])
        if not good:
            continue
        source.append(points[:, 0] @ cv2.Rodrigues(axis)[0].T + center.ravel())
        direct = np.median(np.linalg.norm(left[frame]-right[frame], axis=-1))
        reverse = np.median(np.linalg.norm(left[frame]-right[frame][::-1], axis=-1))
        if reverse < .5 * direct:
            right[frame][:] = right[frame][::-1].copy()
            flips.append(frame)
        target.append(right[frame])
    source = np.concatenate(source).reshape(-1, 1, 3)
    target = np.concatenate(target)

    def vector(params):
        direction = np.r_[-1., params[3:]]
        return baseline * direction / np.linalg.norm(direction)

    def residual(params):
        return (cv2.fisheye.projectPoints(source, params[:3], vector(params), *cameras[1])[0] - target).ravel()

    rotation = cv2.Rodrigues(np.array(extra['rotation']))[0].ravel()
    shift = np.array(extra['translation_m'])
    solution = least_squares(residual, np.r_[rotation, shift[1:]/-shift[0]], loss='soft_l1', f_scale=.4)
    if not solution.success:
        raise RuntimeError(solution.message)
    rotation = cv2.Rodrigues(solution.x[:3])[0]
    shift = vector(solution.x)
    transform = stereo.transform(rotation, shift)
    extra.update(rotation=rotation.tolist(), translation_m=shift.tolist(), T_right_left=transform.tolist(),
                 T_c1_c2_orbslam3=stereo.inverse_transform(transform).tolist(), method='fixed_length_robust_right_reprojection',
                 baseline_tilt_from_optical_plane_deg=float(np.degrees(np.arctan2(abs(shift[2]), abs(shift[0])))),
                 rms_reprojection_px=float(np.sqrt(np.mean(solution.fun**2))), views=len(frames), reversed_right=flips)
    document.pop('disagreement_stereo_calibrate_vs_pnp', None)
    width, height = document['slam']['input_size']
    document['rectification'] = stereo.rectification_report(*cameras, rotation, shift, image_size, (width,height),
        document['rectification']['horizontal_fov_deg'], left, right, frames)
    np.savez(folder / 'stereo_corners_cache.npz', **cache)
    print(extra, flush=True)
    saved = stereo._save_stereo_document(document, folder, slam_settings_id=6, slam_settings_dir=folder/'orbslam3',
                                         slam_new_width=width, slam_new_height=height, slam_fps=30)
    stereo.enforce_epipolar_selfcheck(Path(document['session_dir']), folder, saved, view_stride=4)


if __name__ == '__main__':
    repair(Path(os.environ['T']))
