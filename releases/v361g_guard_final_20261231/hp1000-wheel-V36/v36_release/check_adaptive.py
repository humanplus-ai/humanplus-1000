from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'adapter'))
import adaptive


class Routes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.target = Path(temp.name)
        self.raw = self.target / 'session_20260101_000000'
        self.orb = self.target / 'orbslam3'
        self.orb.mkdir()
        self.settings = self.orb / '6.yaml'
        self.settings.write_text('calibration')
        self.calibration = self.target / 'stereo_calibration.json'
        selection = self.target / 'stereo_selection.json'
        adaptive.write(selection, dict(session=self.raw.name, winner='parameter'))
        adaptive.write(self.calibration, dict(slam=dict(left_half=0), selection=dict(winner='parameter')))
        adaptive.write(self.target / 'geometry.json', dict(session=self.raw.name, revision=adaptive.REVISION,
            winner='parameter', left=0, settings_sha256=adaptive.digest(self.settings),
            selection_sha256=adaptive.digest(selection), calibration_sha256=adaptive.digest(self.calibration)))
        self.calls = []

    def run_route(self, codes, warnings=None):
        def worker(command):
            mode = command[-1]
            self.calls.append(mode)
            self.assertEqual(list(self.orb.iterdir()), [self.settings])
            code = codes[len(self.calls)-1]
            if code == 42:
                adaptive.write(self.orb / 'rejection.json', dict(session=self.raw.name, reason='VI rejected'))
                (self.orb / 'slam_trajectory_checkpoint.pt').touch()
            if not code:
                sensor = 'ORB_SLAM3 IMU_STEREO' if mode == 'vi' else 'ORB_SLAM3 STEREO'
                adaptive.write(self.orb / 'slam_metadata.json', dict(sensor=sensor,
                    vi=dict(validation_warnings=warnings or []) if mode == 'vi' else None,
                    frames=dict(formal_segment=20, tracked=19, written=20)))
            return subprocess.CompletedProcess(command, code)

        with patch.object(adaptive.subprocess, 'run', worker), redirect_stdout(io.StringIO()):
            adaptive.track(self.raw, self.target)
        return adaptive.read(self.orb / 'route.json')

    def test_success(self):
        self.assertEqual(self.run_route([0])['method'], 'vi')
        self.assertEqual(self.calls, ['vi'])

    def test_warning(self):
        self.assertEqual(self.run_route([0], [dict(code='half_rotation_repeatability')])['method'], 'warning_vi')

    def test_fresh_visual(self):
        route = self.run_route([42, 0])
        self.assertEqual(self.calls, ['vi', 'visual'])
        self.assertEqual(route['method'], 'visual')
        self.assertEqual(route['attempts'][0]['reason'], 'VI rejected')
        self.assertTrue((self.target / 'rejected_vi/slam_trajectory_checkpoint.pt').exists())
        self.assertFalse((self.orb / 'slam_trajectory_checkpoint.pt').exists())

    def test_no_second_retry(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_route([42, 1])
        self.assertEqual(self.calls, ['vi', 'visual'])
        self.assertFalse((self.orb / 'route.json').exists())

    def test_crash(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_route([-11])
        self.assertEqual(self.calls, ['vi'])
        self.assertFalse(adaptive.recoverable(RuntimeError('Video decode failure')))
        self.assertFalse(adaptive.recoverable(ValueError('Conflicting IMU samples at identical timestamps')))
        self.assertTrue(adaptive.recoverable(RuntimeError('Native VI did not finish IMU initialization and BA2; diagnostics retained')))

    def test_wrong_layout(self):
        receipt = self.target / 'geometry.json'
        adaptive.write(receipt, dict(adaptive.read(receipt), left=1))
        with self.assertRaisesRegex(ValueError, 'Geometry'):
            self.run_route([0])
        self.assertFalse(self.calls)

    def test_changed_settings(self):
        self.settings.write_text('other calibration')
        with self.assertRaisesRegex(ValueError, 'Geometry'):
            self.run_route([0])
        self.assertFalse(self.calls)


class Frontend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        adaptive.runtime()

    def test_gates(self):
        from slam_pipeline.orb_slam3_pipeline.vi_board_calibration import _session_gate
        key = 'half_rotation_repeatability'
        for angle, extra, expected in [(1.2, [], []), (1.2, ['half_time_repeatability'], ['half_time_repeatability']),
                                       (1.2, ['held_out_rotation'], ['held_out_rotation']), (float('nan'), [], [key])]:
            blocking, warnings = _session_gate(dict(rotation_between_halves_deg=angle, failed_checks=[key] + extra))
            self.assertEqual(blocking, expected)
            self.assertEqual(bool(warnings), key not in expected)

    def test_selection(self):
        from data.data_process import stereo_parameter_selection as selection
        from scripts import calibrate_0912_device
        self.assertEqual(Path(calibrate_0912_device.__file__).resolve().parent, adaptive.V15.parent / 'scripts')
        train, held = selection.split_frames(list(range(240)))
        self.assertLess(max(train), min(held))
        with self.assertRaises(ValueError):
            selection.split_frames([])

    def test_prefetch(self):
        from slam_pipeline.orb_slam3_pipeline.prefetch import prefetch_pairs
        closed = []

        def frames():
            try:
                yield from range(100)
                raise ValueError('decode failure')
            finally:
                closed.append(True)

        with redirect_stdout(io.StringIO()):
            self.assertEqual(list(prefetch_pairs(index for index in range(0))), [])
            self.assertEqual(list(prefetch_pairs(index for index in range(50))), list(range(50)))
            with self.assertRaisesRegex(ValueError, 'decode failure'):
                list(prefetch_pairs(frames()))
            pairs = prefetch_pairs(frames())
            next(pairs)
            pairs.close()
        self.assertEqual(len(closed), 2)


if __name__ == '__main__':
    unittest.main()
