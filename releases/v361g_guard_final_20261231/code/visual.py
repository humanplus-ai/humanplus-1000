import os
from pathlib import Path
import json

from slam_pipeline.orb_slam3_pipeline import slam_stereo


target = Path(os.environ['T'])
folder = target / 'orbslam3'
raw = Path(os.environ['RAW_ROOT']) / target.name
if (folder/'slam_trajectory.pt').exists() or (folder/'slam_trajectory_checkpoint.pt').exists():
    raise FileExistsError('Isolate rejected inertial tracking before visual rerun')
slam_stereo.run_slam_track_segment(raw, target, settings_id=6, max_frames=0, frame_stride=1,
    show_viewer=False, progress_every=200, include_calibration_prefix=True, checkpoint_every=600,
    sensor='stereo')
assert json.loads((folder/'slam_metadata.json').read_text())['sensor'] == 'ORB_SLAM3 STEREO'
