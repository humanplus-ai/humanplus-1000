import argparse
import json
import os
from pathlib import Path
import shutil
from functools import partial

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SESSIONS = json.loads((ROOT.parent / 'v17_motion/web/qa/meta.json').read_text())
KEYS = SESSIONS['dev'] + SESSIONS['other']


def track(key):
    name = 'session_20261221_' + key
    source = PROJECT / 'full/processed' / name
    raw = Path(os.environ['EGOGARMENT_SESSIONS_ROOT']) / name
    dest = ROOT / 'processed' / name
    output = dest / 'orbslam3'
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob('slam_trajectory*')) or (output / 'slam_metadata.json').exists():
        raise FileExistsError(f'Refusing to overwrite tracking: {dest}')
    os.environ.update(EGOGARMENT_SESSION_CAPTURE=name, EGOGARMENT_SESSION_PROCESSED=name)
    from slam_pipeline.orb_slam3_pipeline import slam_stereo, vi_board_calibration
    import cv2
    import torch
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    for filename in ['stereo.mkv', 'imu.csv', 'frames.csv']:
        if not (raw / filename).is_file():
            raise FileNotFoundError(raw / filename)
    stereo = json.loads((source / 'stereo_calibration.json').read_text())
    settings = output / '6.yaml'
    shutil.copyfile(source / 'orbslam3/6.yaml', settings)
    stereo['slam']['settings_path'] = str(settings)
    (dest / 'stereo_calibration.json').write_text(json.dumps(stereo, indent=2))
    profile = output / 'slam_vi_profile.json'
    if not profile.exists():
        report = output / 'vi_calibration/calibration_report.json'
        sparse = report.with_name('stride4.json')
        if not report.exists():
            try:
                vi_board_calibration.calibrate_vi_board(raw, dest)
            except ValueError:
                if not report.exists():
                    raise
        if not profile.exists():
            if json.loads(report.read_text()).get('repeatability', {}).get('failed_checks') != ['half_rotation_repeatability']:
                raise ValueError(f'Calibration rejected: {report}')
            if sparse.exists():
                raise ValueError(f'Dense calibration already attempted: {report}')
            shutil.copyfile(report, sparse)
            vi_board_calibration.ensure_stereo_corners_cache = partial(
                vi_board_calibration.ensure_stereo_corners_cache, view_stride=1)
            vi_board_calibration.calibrate_vi_board(raw, dest)
    os.environ['EGOGARMENT_ORB_VI_PROFILE'] = str(profile)
    slam_stereo.run_slam_track_segment(
        raw, dest, settings_id=6, max_frames=0, frame_stride=1, show_viewer=False,
        progress_every=200, include_calibration_prefix=True, checkpoint_every=200,
        sensor='imu_stereo', vi_profile_path=profile, vi_translation='midpoint')
    meta = json.loads((output / 'slam_metadata.json').read_text())
    if meta['sensor'] != 'ORB_SLAM3 IMU_STEREO' or not meta['vi']['rotation_time_checked']:
        raise RuntimeError('Native VI check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key', choices=KEYS)
    track(parser.parse_args().key)
