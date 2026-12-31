import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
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
    assert track['atlas_stitch']['policy'] == 'native_final_single_map'
    assert track['native_diagnostics'][-1, 1:4].bool().all()
    maps = track['map_id']
    assert len(torch.unique(maps[maps >= 0])) == 1


if __name__ == '__main__':
    run()
