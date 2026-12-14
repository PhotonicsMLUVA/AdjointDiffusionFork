import contextlib
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import schedule_sweep as sweep
from guided_diffusion.eta_schedules import build_schedule, guided_step_count, validate_schedule


# A subprocess fixture exercises orchestration and artifact checks without
# pretending to run a model or Meep. These synthetic outputs are tests only.
FAKE_SAMPLER = r'''
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser()
for key in ['log_dir', 'eta_file', 'manual_class_id', 'seed', 'nx', 'ny', 'gpu_id']:
    p.add_argument('--' + key)
a, _ = p.parse_known_args()
root = Path(a.log_dir)
assert Path.cwd() == root
assert a.gpu_id == '0'
assert os.environ['WANDB_MODE'] == 'offline'
assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 1
assert Path(a.eta_file).is_file()
if os.environ.get('SWEEP_TEST_SLEEP'):
    time.sleep(5)
if os.environ.get('SWEEP_TEST_FAIL_ONCE'):
    sentinel = root.parent / 'failed_once'
    if not sentinel.exists():
        sentinel.write_text('yes')
        sys.exit(7)
schedule = Path(a.eta_file).stem
seed = int(a.seed)
fom = 0.8 + seed * 0.01 + (0.05 if schedule == 'middle-cut' else 0)
(root / 'results').mkdir()
with (root / 'results/eval_results.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['fom', 'T1', 'T2', 'ratio_1', 'R', 'loss'])
    writer.writerow([fom, fom * 0.6, fom * 0.4, 0.6, 0.05, 0.95 - fom])
if not os.environ.get('SWEEP_TEST_MISSING_ARTIFACT'):
    np.save(root / 'final.npy', np.zeros((int(a.nx), int(a.ny))))
'''


class ScheduleTests(unittest.TestCase):
    def test_matches_existing_notebook_arrays(self):
        files = {
            'constant': 'const_eta1.0_tr60.npy',
            'middle-cut': 'const-middle-start_eta1.0_t025_t175_tr60.npy',
            'alternating': 'const-alternating_eta1.0_T1_tr60.npy',
        }
        for name, filename in files.items():
            with self.subTest(schedule=name):
                np.testing.assert_array_equal(build_schedule(name, 60), np.load(sweep.ROOT / 'eta_schedules' / filename))

    def test_cut_boundaries_and_sampling_direction(self):
        np.testing.assert_array_equal(build_schedule('middle-cut', 5), [1, 0, 0, 1, 1])
        np.testing.assert_array_equal(build_schedule('alternating', 6, period=2), [1, 1, 0, 0, 1, 1])
        self.assertEqual(guided_step_count([1, 0, 0]), 1)
        self.assertEqual(guided_step_count([0, 0, 1]), 0)  # t=0 is not a guidance update

    def test_guidance_counts_follow_sampler_conditions(self):
        self.assertEqual(guided_step_count(build_schedule('constant', 60)), 59)
        self.assertEqual(guided_step_count(build_schedule('middle-cut', 60)), 29)
        self.assertEqual(guided_step_count(build_schedule('alternating', 60)), 30)
        self.assertEqual(guided_step_count([1] * 5, inter_rate=2), 2)
        self.assertEqual(guided_step_count([1] * 5, stoptime=0.5), 2)
        self.assertEqual(guided_step_count([0] * 5), 0)

    def test_invalid_schedules(self):
        for values in ([], [[1]], [float('nan')], [float('inf')], [-1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_schedule(values)
        for kwargs in ({'steps': 1}, {'steps': 3.5}, {'eta': -1}, {'eta': float('nan')},
                       {'cut_start': 0.75, 'cut_end': 0.25}, {'period': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_schedule('constant', **dict({'steps': 5}, **kwargs))
        with self.assertRaises(ValueError):
            guided_step_count([1, 1], inter_rate=0)


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = self.root / 'checkpoint with spaces.pt'
        self.model.write_bytes(b'test-only checkpoint placeholder')
        self.script = self.root / 'fake_sampler.py'
        self.script.write_text(FAKE_SAMPLER)

    def args(self, *extra):
        return sweep.create_argparser().parse_args([
            '--model-path', str(self.model), '--output-dir', str(self.root / 'results'),
            '--nx', '8', '--ny', '8', *extra])

    def run_plan(self, plan, resume=False, timeout=0):
        with contextlib.redirect_stdout(io.StringIO()):
            return sweep.run_sweep(plan, ['2', '7'], resume=resume, timeout=timeout, worker_script=self.script)

    def test_grid_uses_matched_seeds_and_sigma_mapping(self):
        plan = sweep.build_plan(self.args())
        self.assertEqual(len(plan['jobs']), 27)
        self.assertEqual(len({job['id'] for job in plan['jobs']}), 27)
        for schedule in ('constant', 'middle-cut', 'alternating'):
            for class_id, sigma in ((0, 2), (1, 5), (2, 8)):
                group = [j for j in plan['jobs'] if j['schedule'] == schedule and j['class_id'] == class_id]
                self.assertEqual({j['seed'] for j in group}, {0, 1, 2})
                self.assertEqual({j['sigma'] for j in group}, {sigma})

    def test_invalid_grid_is_rejected(self):
        for flags in (['--seeds', '-1'], ['--seeds', '0', '0'], ['--steps', '1001'],
                      ['--nx', '63'], ['--threads-per-job', '0'], ['--timeout', 'nan']):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                sweep.build_plan(self.args(*flags))

    def test_dry_run_does_not_need_checkpoint_or_create_output(self):
        self.model.unlink()
        result = subprocess.run([sys.executable, str(sweep.ROOT / 'schedule_sweep.py'),
                                 '--model-path', str(self.model), '--output-dir', str(self.root / 'plan-only'),
                                 '--dry-run'], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)['jobs']), 27)
        self.assertFalse((self.root / 'plan-only').exists())

    def test_gpu_selection_preserves_allocations(self):
        with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '2,7'}):
            self.assertEqual(sweep.select_gpus(None), ['2', '7'])
            self.assertEqual(sweep.select_gpus(['7']), ['7'])
            with self.assertRaises(ValueError):
                sweep.select_gpus(['0'])
        with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}):
            with self.assertRaises(ValueError):
                sweep.select_gpus(None)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(sweep.select_gpus(None), ['0'])
            with self.assertRaises(ValueError):
                sweep.select_gpus(['0', '0'])

    def test_missing_checkpoint_fails_before_imports_or_writes(self):
        self.model.unlink()
        plan = sweep.build_plan(self.args())
        with self.assertRaisesRegex(ValueError, 'checkpoint is missing'):
            sweep.preflight(plan, ['0'], 1)
        self.assertFalse(Path(plan['output_dir']).exists())

    def test_success_collection_and_resume(self):
        plan = sweep.build_plan(self.args('--schedules', 'constant', 'middle-cut', '--class-ids', '0', '--seeds', '4', '5'))
        self.assertEqual(self.run_plan(plan), 0)
        root = Path(plan['output_dir'])
        with (root / 'summary.csv').open() as stream:
            summaries = list(csv.DictReader(stream))
        self.assertEqual([int(row['n_completed']) for row in summaries], [2, 2])
        self.assertAlmostEqual(float(summaries[0]['fom_mean']), 0.845)
        self.assertAlmostEqual(float(summaries[0]['fom_sd']), np.std([0.84, 0.85], ddof=1))
        with (root / 'paired_comparisons.csv').open() as stream:
            comparisons = list(csv.DictReader(stream))
        self.assertEqual(int(comparisons[0]['n']), 2)
        self.assertAlmostEqual(float(comparisons[0]['mean']), 0.05)
        self.assertEqual(self.run_plan(plan, resume=True), 0)
        self.assertEqual(len(list(root.glob('jobs/*/attempts/0001'))), 4)
        self.assertEqual(len(list(root.glob('jobs/*/attempts/0002'))), 0)
        self.model.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(sweep.main(['--output-dir', str(root), '--collect-only']), 0)

    def test_failed_jobs_retry_in_fresh_directories(self):
        plan = sweep.build_plan(self.args('--schedules', 'constant', '--class-ids', '0', '--seeds', '0'))
        with mock.patch.dict(os.environ, {'SWEEP_TEST_FAIL_ONCE': '1'}):
            self.assertEqual(self.run_plan(plan), 1)
            self.assertIsNone(sweep.completed_metrics(plan, plan['jobs'][0]))
            self.assertEqual(self.run_plan(plan, resume=True), 0)
        job_dir = Path(plan['output_dir']) / 'jobs' / plan['jobs'][0]['id']
        status = sweep.read_json(job_dir / 'status.json')
        self.assertEqual(status['attempt'], 2)
        self.assertTrue((job_dir / 'attempts/0001/process.log').exists())
        self.assertTrue((job_dir / 'attempts/0002/final.npy').exists())

    def test_exit_zero_without_artifacts_is_failure(self):
        plan = sweep.build_plan(self.args('--schedules', 'constant', '--class-ids', '0', '--seeds', '0'))
        with mock.patch.dict(os.environ, {'SWEEP_TEST_MISSING_ARTIFACT': '1'}):
            self.assertEqual(self.run_plan(plan), 1)
        status = sweep.read_json(Path(plan['output_dir']) / 'jobs' / plan['jobs'][0]['id'] / 'status.json')
        self.assertEqual(status['state'], 'failed')
        self.assertEqual(status['returncode'], 0)

    def test_corrupt_completed_output_is_retried(self):
        plan = sweep.build_plan(self.args('--schedules', 'constant', '--class-ids', '0', '--seeds', '0'))
        self.assertEqual(self.run_plan(plan), 0)
        job_dir = Path(plan['output_dir']) / 'jobs' / plan['jobs'][0]['id']
        (job_dir / 'attempts/0001/final.npy').write_bytes(b'broken')
        self.assertIsNone(sweep.completed_metrics(plan, plan['jobs'][0]))
        self.assertEqual(self.run_plan(plan, resume=True), 0)
        self.assertEqual(sweep.read_json(job_dir / 'status.json')['attempt'], 2)

    def test_resume_rejects_changed_checkpoint_or_settings(self):
        args = self.args('--schedules', 'constant', '--class-ids', '0', '--seeds', '0')
        plan = sweep.build_plan(args)
        self.assertEqual(self.run_plan(plan), 0)
        with self.assertRaisesRegex(ValueError, 'use --resume'):
            self.run_plan(plan)
        self.model.write_bytes(b'different checkpoint')
        with self.assertRaisesRegex(ValueError, 'resume manifest differs'):
            self.run_plan(sweep.build_plan(args), resume=True)

    def test_timeout_records_failure(self):
        plan = sweep.build_plan(self.args('--schedules', 'constant', '--class-ids', '0', '--seeds', '0'))
        with mock.patch.dict(os.environ, {'SWEEP_TEST_SLEEP': '1'}):
            self.assertEqual(self.run_plan(plan, timeout=0.1), 1)
        status = sweep.read_json(Path(plan['output_dir']) / 'jobs' / plan['jobs'][0]['id'] / 'status.json')
        self.assertEqual(status['state'], 'failed')
        self.assertIn('exceeded', status['error'])

    def test_lock_prevents_concurrent_launches(self):
        root = self.root / 'locked'
        with sweep.sweep_lock(root):
            with self.assertRaisesRegex(ValueError, 'another sweep'):
                with sweep.sweep_lock(root):
                    self.fail('lock should have blocked a second launch')

    def test_nonempty_unrelated_directory_is_preserved(self):
        plan = sweep.build_plan(self.args())
        root = Path(plan['output_dir'])
        root.mkdir()
        (root / 'important.txt').write_text('keep')
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            self.run_plan(plan, resume=True)
        self.assertEqual((root / 'important.txt').read_text(), 'keep')

    def test_no_uncertainty_is_reported_from_one_observation(self):
        self.assertEqual(sweep.describe([1]), {'n': 1, 'mean': 1, 'sd': None, 'sem': None})
        self.assertEqual(sweep.describe([float('nan')])['n'], 0)


class DistributedDeviceTests(unittest.TestCase):
    def test_setup_preserves_explicit_cuda_mask(self):
        torch = types.ModuleType('torch')
        distributed = types.ModuleType('torch.distributed')
        distributed.is_initialized = lambda: False
        distributed.init_process_group = mock.Mock()
        torch.distributed = distributed
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        comm = types.SimpleNamespace(Get_rank=lambda: 0, rank=0, size=1, bcast=lambda value, **kwargs: value)
        mpi = types.ModuleType('mpi4py')
        mpi.MPI = types.SimpleNamespace(COMM_WORLD=comm)
        modules = {'torch': torch, 'torch.distributed': distributed, 'mpi4py': mpi,
                   'blobfile': types.ModuleType('blobfile')}
        with mock.patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location('test_dist_util', sweep.ROOT / 'guided_diffusion/dist_util.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        with mock.patch.object(module, '_find_free_port', return_value=29501):
            for mask in ('7', 'GPU-test-uuid', ''):
                with self.subTest(mask=mask), mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': mask}):
                    module.setup_dist()
                    self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], mask)
            with mock.patch.dict(os.environ, {}, clear=True):
                module.setup_dist()
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '0')


class SingleDesignContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        sampling = types.ModuleType('image_sample_new')
        logger = types.ModuleType('guided_diffusion.logger')
        logger.configure = mock.Mock()
        with mock.patch.dict(sys.modules, {'image_sample_new': sampling, 'guided_diffusion.logger': logger}):
            spec = importlib.util.spec_from_file_location('test_image_sampler', sweep.ROOT / 'image_sampler.py')
            self.module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.module)
        self.args = types.SimpleNamespace(batch_size=1, num_samples=1, sim_guided=True,
                                          use_ddim=False, nx=64, ny=64, log_dir=str(self.root),
                                          sim_module='synthetic_test_sim', sim_cfg_file='')

    def test_rejects_multiple_designs_and_unsupported_sampling(self):
        for key, value in [('batch_size', 2), ('num_samples', 2), ('sim_guided', False), ('use_ddim', True)]:
            args = types.SimpleNamespace(**vars(self.args))
            setattr(args, key, value)
            with self.subTest(setting=key), self.assertRaises(ValueError):
                self.module.run_single(args)

    def test_rejects_geometry_mismatch_before_sampling(self):
        sim = types.ModuleType('synthetic_test_sim')
        sim.Config = lambda: types.SimpleNamespace(Nx=128, Ny=64)
        with mock.patch.dict(sys.modules, {'synthetic_test_sim': sim}):
            with self.assertRaisesRegex(ValueError, 'must match'):
                self.module.run_single(self.args)


if __name__ == '__main__':
    unittest.main()
