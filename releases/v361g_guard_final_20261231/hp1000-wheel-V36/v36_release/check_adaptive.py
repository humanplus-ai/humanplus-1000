from contextlib import redirect_stdout
import io
import os
import numpy as np
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'adapter'))
import adaptive


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        adaptive.runtime()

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

    def run_route(self, codes, warnings=None, sensor='ORB_SLAM3 IMU_STEREO'):
        def worker(command):
            mode = command[-1]
            self.calls.append(mode)
            self.assertEqual(list(self.orb.iterdir()), [self.settings])
            code = codes[len(self.calls)-1]
            if code == 42:
                adaptive.write(self.orb / 'rejection.json', dict(session=self.raw.name, reason='VI rejected'))
                (self.orb / 'slam_trajectory_checkpoint.pt').touch()
            if not code:
                adaptive.write(self.orb / 'slam_metadata.json', dict(sensor=sensor,
                    vi=dict(rotation_time_checked=True, validation_warnings=warnings or []),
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

    def test_rejection_preserves_diagnostics_without_visual(self):
        with self.assertRaisesRegex(RuntimeError, 'VI rejected'):
            self.run_route([42])
        self.assertEqual(self.calls, ['vi'])
        self.assertEqual(adaptive.read(self.orb / 'vi_failure.json')['reason'], 'VI rejected')
        self.assertTrue((self.orb / 'slam_trajectory_checkpoint.pt').exists())
        self.assertFalse((self.orb / 'route.json').exists())

    def test_wrong_sensor(self):
        with self.assertRaisesRegex(ValueError, 'validated stereo VI'):
            self.run_route([0], sensor='ORB_SLAM3 STEREO')
        self.assertFalse((self.orb / 'route.json').exists())

    def test_precheck(self):
        clock = np.arange(100, dtype=np.int64) * 33_333_333
        ticks = np.arange(680, dtype=np.int64) * 5_000_000
        adaptive.precheck_imu(self.raw, self.target, clock, 20, np.delete(ticks, 240))
        self.assertEqual(adaptive.read(self.target / 'vi_precheck.json')['gap_count'], 1)
        adaptive.precheck_imu(self.raw, self.target, clock, 20, np.delete(ticks, [650, 651]))
        adaptive.precheck_imu(self.raw, self.target, clock, 20, np.delete(ticks, range(240, 259)))
        adaptive.precheck_imu(self.raw, self.target, clock, 20, np.delete(ticks, range(240, 260)))
        adaptive.precheck_imu(self.raw, self.target, clock, 20, np.delete(ticks, range(35, 55)))
        report = adaptive.read(self.target / 'vi_precheck.json')
        self.assertEqual(report['gaps_over_100ms'], 1)
        self.assertIsNone(report['reason'])
        self.assertFalse((self.target / 'vi_exclusion.json').exists())
        with self.assertRaisesRegex(ValueError, 'calibration IMU'):
            adaptive.precheck_imu(self.raw, self.target, clock, 20, ticks[110:])

    def test_cached_vi_gate(self):
        from wheel36 import require_vi
        sensor = 'ORB_SLAM3 IMU_STEREO'
        audit = dict(interpolated_samples=0, excluded_tail_frames=0)
        slam = dict(sensor=sensor, vi=dict(rotation_time_checked=True, final_map_ids=[0], input_audit=audit),
                    atlas_stitch=dict(policy='native_final_single_map'))
        route = dict(sensor=sensor, method='vi', warnings=[], policy='vi_only', excluded_tail_frames=0,
                     attempts=[dict(mode='vi', code=0)])
        require_vi(slam, route)
        for bad in [dict(slam, sensor='ORB_SLAM3 STEREO'), dict(slam, online_checkpoint=True),
                    dict(slam, vi=None), dict(slam, vi=dict(rotation_time_checked=True, final_map_ids=[0, 1]))]:
            with self.assertRaises(ValueError):
                require_vi(bad, route)
        with self.assertRaises(ValueError):
            require_vi(slam, dict(route, method='visual'))
        with self.assertRaises(ValueError):
            require_vi(slam, dict(route, policy='auto'))
        with self.assertRaises(ValueError):
            require_vi(slam, dict(route, attempts=[dict(mode='visual', code=0)]))

    def test_imu_warning_required(self):
        from wheel36 import require_vi
        from slam_pipeline.orb_slam3_pipeline.vi_imu_stream import IMUFrameStream
        times = np.delete(np.arange(-30, 300) / 300, 90)
        values = np.stack([times]*3, axis=1)
        stream = IMUFrameStream(times, values, values, np.arange(25)/30, frequency_hz=300)
        self.assertEqual(stream.warning['interpolated_samples'], 1)
        route = self.run_route([0], [stream.warning])
        self.assertEqual(route['method'], 'warning_vi')
        slam = adaptive.read(self.orb / 'slam_metadata.json')
        slam.update(atlas_stitch=dict(policy='native_final_single_map'))
        slam['vi'].update(final_map_ids=[0], input_audit=stream.audit)
        require_vi(slam, route)
        maps = dict(code='disconnected_native_maps', global_registration=False, resets=3)
        slam['vi'].update(final_map_ids=[0, 1, 2, 3], validation_warnings=[stream.warning, maps])
        slam['atlas_stitch'] = dict(policy='native_final_segmented', global_registration=False, n_resets=3)
        route.update(warnings=[stream.warning, maps])
        require_vi(slam, route)
        with self.assertRaises(ValueError):
            require_vi(dict(slam, atlas_stitch=dict(slam['atlas_stitch'], global_registration=True)), route)
        slam['vi']['validation_warnings'] = [stream.warning]
        with self.assertRaises(ValueError):
            require_vi(slam, dict(route, warnings=[stream.warning]))
        slam['vi']['validation_warnings'] = []
        with self.assertRaisesRegex(ValueError, 'IMU warning'):
            require_vi(slam, dict(route, method='vi', warnings=[]))

    def test_crash(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_route([-11])
        self.assertEqual(self.calls, ['vi'])
        self.assertEqual(adaptive.read(self.orb / 'vi_failure.json')['code'], -11)
        self.assertFalse((self.orb / 'route.json').exists())
        self.assertFalse(adaptive.recoverable(RuntimeError('Video decode failure')))
        self.assertFalse(adaptive.recoverable(ValueError('Conflicting IMU samples at identical timestamps')))
        self.assertTrue(adaptive.recoverable(RuntimeError('Native VI did not finish IMU initialization and BA2; diagnostics retained')))

    def test_worker_error(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_route([1])
        self.assertEqual(self.calls, ['vi'])
        self.assertFalse((self.orb / 'route.json').exists())

    def test_termination(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_route([-15])
        self.assertEqual(self.calls, ['vi'])
        self.assertFalse(adaptive.recoverable(RuntimeError('Video decode failure')))
        self.assertFalse(adaptive.recoverable(ValueError('Conflicting IMU samples at identical timestamps')))
        self.assertTrue(adaptive.recoverable(RuntimeError('Native VI did not finish IMU initialization and BA2; diagnostics retained')))

    def test_shell_cancellation(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_route([130])
        self.assertEqual(self.calls, ['vi'])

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

    def test_interpolation(self):
        from slam_pipeline.orb_slam3_pipeline.vi_imu_stream import IMUFrameStream
        times = np.arange(-30, 300, dtype=float) / 300
        values = np.stack([times]*3, axis=1)
        keep = np.ones(len(times), dtype=bool)
        keep[50:69] = False
        stream = IMUFrameStream(times[keep], values[keep], values[keep], np.arange(25)/30, frequency_hz=300)
        self.assertEqual(stream.audit['interpolated_samples'], 19)
        np.testing.assert_allclose(stream.times, times, atol=1e-12)
        for stamp in np.arange(25)/30:
            self.assertGreaterEqual(len(stream.take(stamp)), 2)
        keep[50:90] = False
        keep[100] = False
        stream = IMUFrameStream(times[keep], values[keep], -values[keep], np.arange(25)/30, frequency_hz=300)
        self.assertEqual(stream.warning['gap_count'], 2)
        self.assertEqual(stream.warning['gaps_over_100ms'], 1)
        self.assertEqual(stream.warning['interpolated_samples'], 41)
        np.testing.assert_allclose(stream.samples, np.column_stack([values, -values, times]), atol=1e-12)

    def test_duplicate_and_frequency_warnings(self):
        from slam_pipeline.orb_slam3_pipeline.vi_imu_stream import IMUFrameStream
        times = np.insert(np.arange(-30, 300) / 300, 30, 0.)
        values = np.stack([times, times**2, np.sin(times)], axis=1)
        stream = IMUFrameStream(times, values, -values, np.arange(25)/30, frequency_hz=280)
        self.assertEqual(stream.warning['duplicate_samples_removed'], 1)
        self.assertTrue(stream.warning['frequency_warning'])
        np.testing.assert_array_equal(stream.samples[:, :3], np.delete(values, 30, axis=0))
        with self.assertRaisesRegex(ValueError, 'frequency'):
            IMUFrameStream(times, values, -values, np.arange(25)/30, frequency_hz=200)
        values[30, 1] += 1.
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            IMUFrameStream(times, values, -values, np.arange(25)/30, frequency_hz=300)

    def test_coverage(self):
        from slam_pipeline.orb_slam3_pipeline.vi_imu_stream import IMUFrameStream
        times = np.arange(-30, 300) / 300
        values = np.stack([times]*3, axis=1)
        clean = IMUFrameStream(times, values, values, np.arange(30)/30, frequency_hz=300)
        self.assertIsNone(clean.warning)
        tail = IMUFrameStream(times, values, values, np.arange(31)/30, frequency_hz=300)
        self.assertEqual(tail.warning['excluded_tail_frames'], 1)
        self.assertEqual(tail.warning['interpolated_samples'], 0)
        with self.assertRaisesRegex(ValueError, 'cover'):
            IMUFrameStream(times, values, values, np.arange(32)/30, frequency_hz=300)
        with self.assertRaisesRegex(ValueError, 'before'):
            IMUFrameStream(times[30:], values[30:], values[30:], np.arange(30)/30, frequency_hz=300)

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
