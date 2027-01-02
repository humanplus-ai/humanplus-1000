import ast
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'code'))
import adaptive
from session_parameters import BoardReview, legacy_binding, resolve_board, restore_shape


class BoardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.table = self.folder / 'LSequence.csv'
        self.job = dict(record='LSEQ_000000000001', relative='261101/Pi1/session_20261101_000000')
        self.raw = self.folder / self.job['relative']
        self.pattern = dict(inner_cols=11, inner_rows=8, square_size_m=.05)
        self.document = dict(board=self.pattern, record_id=self.job['record'], session_path=self.job['relative'])
        environment = patch.dict(os.environ, HP_LSEQUENCE_CSV=str(self.table))
        environment.start()
        self.addCleanup(environment.stop)

    def resolve(self):
        return resolve_board(self.raw, self.job, self.document, {})

    def test_floor_ignores_wall(self):
        self.pattern.update(placement='floor', heel_midpoint_board_center_distance_m=.93,
                            heel_midpoint_wall_distance_m=2., first_inner_corner_height_m=0.)
        profile = self.resolve()['profile']
        self.assertNotIn('heel_midpoint_wall_distance_m', profile)
        self.assertEqual(profile['heel_midpoint_board_center_distance_m'], .93)

    def test_vertical_ignores_center(self):
        self.pattern.update(placement='vertical', heel_midpoint_wall_distance_m=1.5,
                            heel_midpoint_board_center_distance_m=.7, first_inner_corner_height_m=.41)
        result = self.resolve()
        self.assertEqual(result['setup'], 'small_vertical_1_5m')
        self.assertNotIn('heel_midpoint_board_center_distance_m', result['profile'])
        self.assertEqual(result['profile']['first_inner_corner_height_m'], .41)

    def test_pending_big_board(self):
        self.document.update(status='default_pending_review', board=dict(inner_cols=7, inner_rows=5,
                             square_size_m=.103, placement='vertical', heel_midpoint_wall_distance_m=2.))
        self.assertIn('board_pending_review', self.resolve()['warnings'])
        self.assertEqual(self.resolve()['setup'], 'big_vertical_2m')

    def test_exact_csv_and_duplicate(self):
        header = '记录ID,摆放方式,站立距离_m,脚跟中点量至,单格边长_mm\n'
        row = self.job['record'] + ',平放,0.7,棋盘中心,50\n'
        self.table.write_text(header + row, encoding='utf-8-sig')
        self.assertEqual(self.resolve()['setup'], 'small_floor_70cm')
        self.table.write_text(header + row + row)
        with self.assertRaisesRegex(ValueError, 'one matching'):
            self.resolve()
        self.table.write_text(header + row.replace(',50', ',103'))
        with self.assertRaisesRegex(ValueError, 'geometry'):
            self.resolve()

    def test_no_guess_or_identity_substitution(self):
        self.table.write_text('记录ID,摆放方式,站立距离_m\n' + self.job['record'] + ',,0.7\n')
        self.pattern.update(heel_midpoint_wall_distance_m=2., heel_midpoint_board_center_distance_m=.7)
        with self.assertRaisesRegex(ValueError, 'Unconfirmed'):
            self.resolve()
        self.document['record_id'] = 'LSEQ_000000000002'
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.resolve()

    def test_shape_object_hash(self):
        self.table.touch()
        (self.raw / 'Parameter').mkdir(parents=True)
        data = json.dumps(dict(record_id=self.job['record'], betas=[0.]*10)).encode()
        digest = hashlib.sha256(data).hexdigest()
        (self.folder / 'bindings.json').write_text(json.dumps(dict(records={self.job['record']: dict(sha256=digest)})))
        shape = self.folder / 'objects' / digest / 'Parameter/smpl_body_shape.json'
        shape.parent.mkdir(parents=True)
        shape.write_bytes(data + b' ')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            restore_shape(self.raw, self.job)
        shape.write_bytes(data)
        restore_shape(self.raw, self.job)
        self.assertEqual((self.raw / 'Parameter/smpl_body_shape.json').read_bytes(), data)

    def test_reference_and_no_implicit_wall(self):
        self.job.update(board='大')
        self.document['board'] = dict(inner_cols=7, inner_rows=5, square_size_m=.103)
        with self.assertRaises(BoardReview):
            self.resolve()
        self.document['board'].update(placement='vertical', heel_midpoint_wall_distance_m=2.)
        self.document.update(distance_reference='heel_midpoint_board_center')
        with self.assertRaisesRegex(BoardReview, 'reference'):
            self.resolve()

    def test_queue_isolation(self):
        with patch.object(sys, 'path', sys.path.copy()):
            process = runpy.run_path(str(root / 'dispatch.py'))['process']
        (self.folder / 'locks').mkdir()
        args = SimpleNamespace(inputs=self.folder, output=self.folder / 'results', run_id='test')
        def attempt(job, folder, work, options):
            if job['record'] == 'unconfirmed':
                raise BoardReview('Missing placement')
            if job['record'] == 'failed':
                raise RuntimeError('Neither tracking route succeeded')
            return 'DEGRADED'
        with patch.dict(process.__globals__, ROOT=self.folder, verify=lambda job, folder: None, execute=attempt):
            results = [process(dict(record=key, review='unsupported_board'), args)['status']
                       for key in ('unconfirmed', 'failed', 'usable')]
            self.assertEqual(results, ['REVIEW', 'BLOCKED', 'DEGRADED'])
            self.assertEqual(process(dict(record='conflict', review='participant_conflict'), args)['status'], 'REVIEW')
        self.assertEqual(list(args.output.rglob('completed.json')), [args.output / 'usable/test/completed.json'])

    def test_full_relative_key_and_no_s_sequence_substitution(self):
        record = 'LSEQ_' + hashlib.sha256(self.job['relative'].encode()).hexdigest()[:12]
        self.table.write_text('记录ID,摆放方式,站立距离_m\n' + record + ',地面,0.93\n')
        result = legacy_binding(self.folder / 'L-Sequence' / self.job['relative'], {}, dict(board=self.pattern), {})
        self.assertEqual(result['record'], record)
        with self.assertRaises(BoardReview):
            legacy_binding(self.folder / 'S-Sequence' / self.job['relative'], dict(record_id=record),
                           dict(board=self.pattern), {})

    def test_record_configuration(self):
        sys.path.insert(0, str(root / 'hp1000-wheel-V36/v32_quality'))
        self.addCleanup(sys.path.pop, 0)
        os.environ.update(CODE=str(self.folder), PILOT=str(self.folder / 'pilot'), PAIR=str(self.folder),
                          HP_CAPTURE_ROOT=str(self.folder))
        import stage
        from data.data_process import config, frames_synced, stereo_calibration
        self.pattern.update(placement='floor', heel_midpoint_board_center_distance_m=.93,
                            first_inner_corner_height_m=0.)
        self.job.update(left=0, review='unsupported_board', gender='male', seconds=1.)
        parameter = self.raw / 'Parameter'
        parameter.mkdir(parents=True)
        work = self.folder / 'work'
        work.mkdir()
        (self.folder / 'archive').mkdir()
        (self.folder / 'archive/allowlist.json').write_text(json.dumps({self.job['record']: self.job['relative']}))
        (self.raw / 'stereo.mkv').touch()
        asset = self.folder / 'engine/data/assets/SMPL_male.pkl'
        asset.parent.mkdir(parents=True)
        asset.write_bytes(b'synthetic')
        shape = dict(model_asset=asset.name, model_sha256=stage.digest(asset), betas=[0.] * 10)
        (parameter / 'smpl_body_shape.json').write_text(json.dumps(shape))
        eyes = dict(left_half=0, right_half=1)
        stereo = dict(slam=eyes, eye_layout=eyes, board={}, rectification={})
        (parameter / 'stereo_calibration.json').write_text(json.dumps(stereo))
        (parameter / 'calibration_board.json').write_text(json.dumps(self.document))
        (parameter / 'rectification_maps_Q.npz').touch()
        spec = dict(record_id=self.job['record'], session_path=self.job['relative'], parameter_status='ready',
                    device_label=self.raw.parent.name, files_sha256={path.name: stage.digest(path) for path in parameter.iterdir()})
        (parameter / 'reconstruction_parameters.json').write_text(json.dumps(spec))
        rows = [dict(utc_ns=0), dict(utc_ns=1000000000)]
        with patch.object(frames_synced, 'load_frames_synced', return_value=(rows, 1)), \
                patch.object(stereo_calibration, 'emit_slam_settings') as emit:
            stage.configure(self.job, work, 'prepare')
        binding = adaptive.read(work / 'board_binding.json')
        self.assertEqual(binding, json.loads(os.environ['HP_BOARD_BINDING']))
        self.assertEqual(emit.call_args.args[0]['board'], binding['profile'])
        self.assertEqual(config.BOARD_HEEL_MIDPOINT_BOARD_CENTER_DISTANCE_M, .93)
        self.assertEqual(config.BOARD_PLACEMENT, 'floor')
        self.assertEqual(stage.bind(self.job, work, False)[3], binding['setup'])
        (work / 'board_binding.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'binding changed'):
            stage.bind(self.job, work, False)


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        adaptive.runtime()
        from slam_pipeline.orb_slam3_pipeline import slam_stereo
        import native
        cls.slam = slam_stereo
        cls.native = native

    def test_tracking_delivers_repaired_samples_and_preserves_warnings(self):
        from data.data_process import hand_eye_layout
        ticks = np.arange(4, dtype=np.int64) * 33_333_333
        times = np.delete(np.arange(-30, 60) / 300., [35, 36])
        values = np.stack([times, times * 2, times * 3], axis=1)
        wrapper = Mock()
        wrapper.track_imu_stereo.return_value = (torch.eye(4), 2, 50)
        wrapper.get_tracking_diagnostics.return_value = np.zeros(13)
        profile = dict(time_offset_s=0., noise=dict(frequency_hz=300), translation_choice='midpoint',
                       validation_warnings=[dict(code='calibration_imu')])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'orbslam3').mkdir()
            config = dict(load_stereo_layout=Mock(return_value=dict(slam=dict(input_size=[960, 600]))),
                          build_rectification_maps=Mock(return_value=(None,) * 6),
                          load_frames_synced=Mock(return_value=(list(range(4)), 1)),
                          load_formal_frames=Mock(return_value=(list(range(4)), ticks)),
                          resolve_vi_profile=Mock(return_value=profile),
                          load_imu_for_slam=Mock(return_value=(times, values, -values)),
                          emit_vi_slam_settings=Mock(return_value=folder / '6.yaml'),
                          require_current_native_library=Mock(), _save_checkpoint=Mock(),
                          iterate_stereo_pairs=Mock(return_value=((index, None, None) for index in range(4))),
                          _write_final_products=Mock(side_effect=lambda **kwargs: kwargs))
            with patch.multiple(self.slam, **config), patch.object(hand_eye_layout, 'physical_left_half', return_value=0), \
                    patch.dict(sys.modules, wrapper=SimpleNamespace(SLAM=wrapper)), patch.object(sys, 'path', sys.path.copy()):
                options = dict(settings_id=6, max_frames=0, frame_stride=1, show_viewer=False,
                               progress_every=0, include_calibration_prefix=True)
                with self.assertRaisesRegex(ValueError, 'VI-only'):
                    self.slam.run_slam_track_segment(folder, folder, sensor='stereo', **options)
                result = self.slam.run_slam_track_segment(folder, folder, **options)
        wrapper.init_imu_stereo.assert_called_once()
        wrapper.init_stereo.assert_not_called()
        self.assertEqual(wrapper.track_imu_stereo.call_count, len(ticks))
        batches = np.concatenate([call.args[-1] for call in wrapper.track_imu_stereo.call_args_list])
        np.testing.assert_allclose(batches[:, 6], np.arange(-30, 31) / 300., atol=1e-12)
        self.assertEqual(result['imu_audit']['interpolated_samples'], 2)
        self.assertEqual([item['code'] for item in result['vi_profile']['validation_warnings']],
                         ['calibration_imu', 'imu_review'])

    def test_single_unchanged(self):
        poses = np.tile(np.eye(4), (3, 1, 1))
        result, stats = self.slam.native_segments(poses, np.full(3, 2), np.full(3, 8))
        np.testing.assert_array_equal(poses, result)
        self.assertEqual(stats['policy'], 'native_final_single_map')

    def test_revisit_and_loss(self):
        poses = np.tile(np.eye(4), (6, 1, 1))
        poses[:, 0, 3] = [2., 3., 0., 50., 51., 5.]
        labels = np.array([1, 1, -1, 3, 3, 1])
        states = np.array([2, 2, 4, 2, 2, 2])
        result, stats = self.slam.native_segments(poses, states, labels)
        np.testing.assert_allclose(result[:, 0, 3], [2., 3., 0., 3., 4., 5.])
        self.assertEqual(stats['reset_frames'], [3, 5])
        with self.assertRaisesRegex(RuntimeError, 'no usable'):
            self.slam.native_segments(poses, np.full(6, 4), labels)

    def test_local_rotation_and_translation(self):
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[2, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
        poses[:, :3, 3] = [[0., 0., 0.], [1., 2., 3.], [-10., 1., 4.], [-9., 3., 6.]]
        result, stats = self.slam.native_segments(poses, np.full(4, 2), np.array([6, 6, 9, 9]))
        np.testing.assert_allclose(result[1], result[2])
        np.testing.assert_allclose(np.linalg.inv(result[2]) @ result[3], np.linalg.inv(poses[2]) @ poses[3])
        self.assertEqual(stats['reset_frames'], [2])

    def test_full_length_four_map_export(self):
        count = 83625
        ticks = np.arange(count, dtype=np.int64)
        clock = ticks / 30.
        groups = ticks // 21000
        raw = np.zeros((count, 9))
        raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 8] = clock, groups, ticks % 21000 * .001, 1.
        diagnostics = np.zeros((count, 13))
        diagnostics[:, 1:4] = 1.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'orbslam3').mkdir()
            np.savetxt(folder / self.slam._NATIVE_FRAMES_NAME, raw, fmt='%.9f')
            with patch.object(self.slam, 'stereo_geometry_signature', return_value='synthetic'), \
                    patch.object(self.slam, 'legacy_xz_enabled', return_value=False):
                self.slam._write_final_products(session_dir=folder, output_dir=folder,
                    document=dict(extrinsics=dict(baseline_m=.06)), layout={}, input_size=(960, 600),
                    left_half=0, include_calib=True, calibration_count=30, indices=range(count), count=count,
                    frame_stride=1, utc=np.rint(clock * 1e9).astype('int64'), seconds=clock,
                    offsets=list(range(count)), poses_tcw=[np.eye(4)] * count, states=[2] * count,
                    inliers=[50] * count, elapsed=1., slam_cls=None, restarts=0,
                    vi_profile=dict(rotation_time_checked=True), diagnostics=diagnostics)
            meta = adaptive.read(folder / self.slam._METADATA_NAME)
            track = torch.load(folder / self.slam._TRAJECTORY_NAME, weights_only=False, map_location='cpu')
            self.native.validate_native(track, meta)
            self.assertEqual(meta['frames']['written'], count)
            self.assertEqual(meta['vi']['final_map_ids'], [0, 1, 2, 3])
            self.assertEqual(meta['atlas_stitch']['reset_frames'], [21000, 42000, 63000])
            self.assertEqual(meta['vi']['validation_warnings'][0]['code'], 'disconnected_native_maps')
            self.assertFalse(meta['atlas_stitch']['global_registration'])
            np.testing.assert_array_equal(track['map_id'].numpy(), groups)
            source = root / 'hp1000-wheel-V36/v31_batch/process.py'
            tree = ast.parse(source.read_text())
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                         and node.name in ('timeline', 'boundary_mask')]
            anchor = SimpleNamespace(ORB=folder / 'orbslam3', load=lambda path: track,
                                     nearest=lambda source, times: np.searchsorted(source, times))
            scope = dict(anchor=anchor, np=np, json=json)
            exec(compile(tree, str(source), 'exec'), scope)
            timeline, prefix, cuts = scope['timeline']()
            self.assertEqual(prefix, 30)
            excluded = scope['boundary_mask'](timeline, cuts, timeline, np.ones(count, bool))
            np.testing.assert_array_equal(np.flatnonzero(excluded), [21000, 42000, 63000])
            np.testing.assert_allclose(np.diff(track['camera_world'][:, 0, 3].numpy()),
                                       (np.diff(groups) == 0) * .001, atol=1e-9)
            meta['vi']['validation_warnings'] = []
            with self.assertRaisesRegex(ValueError, 'segmented VI'):
                self.native.validate_native(track, meta)


if __name__ == '__main__':
    unittest.main()
