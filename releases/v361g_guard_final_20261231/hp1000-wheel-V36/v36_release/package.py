import hashlib
import os
from pathlib import Path
import sys
import zipfile


BASE = Path(__file__).resolve().parents[1]
V24 = BASE / 'v36_release/adapter'
BUNDLE = BASE / 'v29_gait/v27_source_20261229'


def sources():
    groups = {
        BASE / 'v36_release': 'frontend.py body_worker.py wheel36.py setup.sh regression.py check_adaptive.py package.py README.md',
        BASE / 'v32_quality': 'upstream.py batch32.py worker.py height.py profile36.py model36.py',
        BASE / 'v31_batch': 'process.py audit.py batch31.py scene_map.py',
        BASE / 'v29_gait': 'worker.sh batch.py contact.py diagnose.py evaluate.py height_probe.py rebuild.py sensors.py',
        BUNDLE: '''v27_motion/env.sh v27_motion/fit.py v27_motion/motion.py v27_motion/prepare.py
            v27_motion/mount_joint.py v27_motion/mount_joint_coupled.py
            v25_joint/anchor.py v25_joint/hands.py v24_raw5/run.py v24_raw5/solve.py v24_raw5/score.py
            v24_raw5/joint_index/pack.py v23_blue5_hiphi/bench.py v23_blue5_hiphi/ground.py
            v23_blue5_hiphi/panel_assets.py v23_blue5_hiphi/regions.cpp v18_panel/ablate.py
            v18_vi/evidence.py v18_vi/native.py v17_motion/web/qa/meta.json hand_residual_pilot/pilot.py''',
        BUNDLE / 'support/raw5': '''v94_stance/repo/scripts/smpl_v94_stance/body.py
            v94_stance/repo/scripts/smpl_v94_stance/refine_stance.py v94_stance/repo/scripts/smpl_v94_stance/stance.py
            v94_stance/repo/scripts/smpl_v82_pair/support/hand_ik_v3/src/collision.cpp vidi_ik_v8/src/observations_v8.py''',
        BUNDLE / 'support/raw5/smpl_opt_v3/engine': '''data/__init__.py data/data_process/__init__.py
            data/data_process/head_imu.py data/data_process/smpl_beta_profiles.json EgoGarment/__init__.py
            EgoGarment/stage_a/__init__.py EgoGarment/stage_a/config.py EgoGarment/stage_a/model.py
            EgoGarment/stage_a/noise.py EgoGarment/stage_a/so3.py''',
        V24: '''env.sh step.sh calibrate.py native.py visual.py fusion.py predict.py nas_front.py v27_nas_front.py
            v27_gpu.py adaptive.py session_parameters.py scripts/__init__.py scripts/calibrate_0912_device.py''',
        V24 / 'v15/data/data_process': '''calibration_mjpeg.py camera_calibration.py hand_eye_layout.py
            hand_rectification.py stereo_calibration.py stereo_calibration_selfcheck.py stereo_parameter_selection.py
            stereo_scale_log.py''',
        V24 / 'v15/slam_pipeline/orb_slam3_pipeline': '''vi_board_calibration.py vi_slam_settings.py
            slam_stereo.py vi_imu_stream.py prefetch.py''',
    }
    for folder, names in groups.items():
        for name in names.split():
            path = folder / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**20:
                raise ValueError(path)
            dest = path.relative_to(BASE)
            yield dest.as_posix(), path.read_bytes()


def build(target):
    items = dict(sources())
    manifest = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name, data in sorted(items.items()))
    items['SHA256SUMS'] = manifest.encode()
    with zipfile.ZipFile(target, 'x') as archive:
        for name, data in sorted(items.items()):
            archive.writestr(zipfile.ZipInfo('hp1000-wheel-V36/' + name), data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() or target.stat().st_size > 500 * 2**20:
            raise ValueError('Invalid archive')
    print(target, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    os.umask(0o077)
    build(Path(sys.argv[1]))
