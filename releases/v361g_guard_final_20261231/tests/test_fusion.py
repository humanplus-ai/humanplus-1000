import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


class FusionContract(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        source = Path(__file__).resolve().parents[1] / 'code/fusion.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        names = {'gravity_correction', 'align_observations', 'guarded_fusion'}
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        identity = torch.eye(3).repeat(3, 1, 1)
        ticks = torch.arange(3) * 33333333
        self.observations = {'R_head': identity.clone(), 'mask_h': torch.ones(3)}
        for side in ('l', 'r'):
            self.observations['R_hand_' + side] = identity.clone()
            self.observations['mask_' + side] = torch.ones(3)
            self.observations['conf_' + side] = torch.ones(3)
        self.result = {'base_local': identity[:, None], 'fused_local': identity[:, None].clone()}
        inputs = {'observations.pt': self.observations, 'timestamps_utc_ns_lip.pt': ticks,
                  'slam_trajectory.pt': {'utc_ns': ticks}, 'fused_pre_ik.pt': self.result}
        self.slam = identity.double().numpy()
        self.stage = Mock()
        drift = SimpleNamespace(
            RUN=dict(slam_method='synthetic', max_time_gap_ms=50, min_coverage=.5, lowpass_window_s=1),
            slam_head_orientation=lambda *args, **kwargs: (self.slam, np.ones(3, bool), np.zeros(3)),
            estimate_drift_correction=lambda imu, reference, *args, **kwargs: (reference, {}))
        namespace = dict(globals(), head_imu_slam_drift_align=drift, fuse_recording=self.stage,
                         config=SimpleNamespace(FPS=30, NOISE_JUMP_REFERENCE_DEG=60),
                         adapter=SimpleNamespace(load=lambda path: inputs[path.name],
                                                 nearest=lambda clock, query: np.arange(len(query))),
                         temporal_so3_confidence=lambda rotation, mask, *args, **kwargs: mask)
        exec(compile(tree, str(source), 'exec'), namespace)
        self.align = Mock(wraps=namespace['align_observations'])
        namespace['align_observations'] = self.align
        self.fuse = namespace['guarded_fusion']

    def check_pass(self, gravity, pelvis, correction):
        self.slam[:] = Rotation.from_euler('x', gravity, degrees=True).as_matrix()
        self.result['fused_local'][:, 0] = torch.tensor(Rotation.from_euler('x', pelvis, degrees=True).as_matrix())
        self.fuse(self.folder)
        self.align.assert_called_once_with(self.folder, apply_gravity=True)
        self.stage.main.assert_called_once_with()
        report = json.loads((self.folder / 'head_imu_slam_drift_align.json').read_text())
        self.assertEqual(report['correction'], 'shared_gravity_then_drift')
        self.assertEqual(report['gravity_guard'], 'diagnostic_only')
        self.assertIs(report['gravity_retry'], False)
        self.assertIs(report['gravity_guard_triggered'], False)
        self.assertAlmostEqual(report['initial_pelvis_max_deg'], pelvis, places=3)
        expected = Rotation.from_euler('x', -correction, degrees=True).as_matrix()
        for side in ('l', 'r'):
            np.testing.assert_allclose(self.observations['R_hand_' + side][1].numpy(), expected, atol=1e-6)

    def test_low_angle(self):
        self.check_pass(10, 0, 0)

    def test_half_gain(self):
        self.check_pass(25, 0, 12.5)

    def test_both_thresholds_exceeded_no_retry(self):
        self.check_pass(60, 70, 60)

    def test_bad_shape(self):
        self.result['fused_local'] = torch.ones(3, 1, 3, 2)
        with self.assertRaisesRegex(ValueError, 'shape'):
            self.fuse(self.folder)

    def test_nonfinite_fusion(self):
        self.result['fused_local'][0, 0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Non-finite fusion'):
            self.fuse(self.folder)

    def test_insufficient_common_coverage(self):
        self.observations['mask_h'][1:] = 0
        with self.assertRaisesRegex(ValueError, 'Insufficient common'):
            self.fuse(self.folder)
        self.stage.main.assert_not_called()


if __name__ == '__main__':
    unittest.main()
