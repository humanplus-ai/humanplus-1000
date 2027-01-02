import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

if __name__ == '__main__':
    import adaptive
    engine = adaptive.runtime()

from data.data_process import stereo_calibration as stereo
from slam_pipeline.orb_slam3_pipeline import slam_stereo, vi_board_calibration


def dense_corners(session_dir,output_dir,*,board):
    sparse = output_dir/'stereo_corners_cache.npz'
    folder = output_dir/'orbslam3/vi_calibration/dense'
    folder.mkdir()
    archive = folder/sparse.name
    shutil.copyfile(sparse,archive)
    count = len(stereo.load_calibration_frame_utc(session_dir))
    with np.load(archive) as initial:
        stride = int(initial['view_stride'])
        assert 'wanted_frames' in initial
    stereo.load_or_detect_corners(session_dir,folder,board,set(range(count)),count,stride)
    with np.load(archive) as completed:
        assert set(completed['wanted_frames'])==set(range(count))
    return archive


def validate_native(track, meta):
    atlas = track['atlas_stitch']
    labels = track['map_id']
    groups = torch.unique(labels[labels >= 0]).tolist()
    if (not meta['vi']['rotation_time_checked'] or not track['native_diagnostics'][-1, 1:4].bool().all()
            or not groups or groups != meta['vi']['final_map_ids'] or atlas != meta['atlas_stitch']):
        raise ValueError('Inconsistent final VI diagnostics')
    if len(groups) == 1 and atlas['policy'] == 'native_final_single_map':
        return
    valid = torch.where(track['tracking_state'] == 2)[0]
    active = labels[valid]
    resets = valid[1:][active[1:] != active[:-1]].tolist()
    if (len(groups) < 2 or not len(valid) or (active < 0).any() or atlas['policy'] != 'native_final_segmented'
            or atlas.get('global_registration') is not False or resets != atlas['reset_frames']
            or len(resets) != atlas['n_resets'] or not any(w.get('code') == 'disconnected_native_maps'
                for w in meta['vi'].get('validation_warnings', []))):
        raise ValueError('Inconsistent segmented VI diagnostics')
    for group in torch.unique(active).tolist():
        transform = np.asarray(atlas['map_transforms'][str(group)])
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1.)):
            raise ValueError('Invalid native map transform')


def run():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    raw = Path(os.environ['RAW_ROOT']) / os.environ['S']
    target = Path(os.environ['T'])
    folder = target / 'orbslam3'
    profile = folder / 'slam_vi_profile.json'
    report = folder / 'vi_calibration/calibration_report.json'
    if any(folder.glob('slam_trajectory*')) or (folder / 'slam_metadata.json').exists():
        raise FileExistsError(folder)
    try:
        if os.environ['STEP'] == 'dense':
            raise ValueError('Retry failed validation on dense board observations')
        vi_board_calibration.calibrate_vi_board(raw, target)
    except ValueError:
        if not report.exists() or not json.loads(report.read_text()).get('repeatability', {}).get('failed_checks'):
            raise
        shutil.copyfile(report, report.with_name('stride4.json'))
        vi_board_calibration.ensure_stereo_corners_cache = dense_corners
        vi_board_calibration.calibrate_vi_board(raw, target)
    os.environ['EGOGARMENT_ORB_VI_PROFILE'] = str(profile)
    slam_stereo.run_slam_track_segment(raw, target, settings_id=6, max_frames=0, frame_stride=1,
        show_viewer=False, progress_every=200, include_calibration_prefix=True, checkpoint_every=600,
        sensor='imu_stereo', vi_profile_path=profile, vi_translation='midpoint')
    meta = json.loads((folder / 'slam_metadata.json').read_text())
    track = torch.load(folder / 'slam_trajectory.pt', map_location='cpu', weights_only=False)
    assert meta['sensor'] == 'ORB_SLAM3 IMU_STEREO' and meta['vi']['rotation_time_checked']
    assert track['pose_source'] == 'shutdown_reference_keyframes'
    validate_native(track, meta)


if __name__ == '__main__':
    slam_stereo._WORKSPACE = engine
    run()
