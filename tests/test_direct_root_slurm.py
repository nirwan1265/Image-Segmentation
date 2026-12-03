"""Direct sbatch template checks: mocked GPU launch and one tiny CPU CLI run."""

from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'app'), str(Path(__file__).parent)]
from training_augmentation import options
from test_root_training import fixtures, approve_all


class DirectRootSlurmTests(unittest.TestCase):
    def test_resources_follow_supplied_short_gpu_template(self):
        script = (ROOT/'hpc/train_roots_all_aug.slurm').read_text()
        for directive in ('--partition=gpu_partners', '--qos=short_gpu', '--gres=gpu:rtx_6000_pro:1',
                          '--cpus-per-task=8', '--mem=96G', '--time=01:55:00', '--signal=USR1@120'):
            self.assertIn('#SBATCH '+directive, script)
        self.assertIn('module load cuda', script)
        self.assertIn('srun --kill-on-bad-exit=1', script)
        self.assertNotIn('export CUDA_VISIBLE_DEVICES', script)
        subprocess.run(['bash', '-n', str(ROOT/'hpc/train_roots_all_aug.slurm')], check=True)

    def test_tracked_config_enables_every_type_with_cuda(self):
        config = json.loads((ROOT/'hpc/root_train_all_aug.json').read_text())
        selected = options(config['augmentations'])
        for key in ('horizontal_flip', 'vertical_flip', 'quarter_turns', 'brightness_contrast', 'zoom', 'width'):
            self.assertTrue(getattr(selected, key))
        self.assertEqual(config['device'], 'cuda:0'); self.assertEqual(config['arch'], 'unet_resnet34')
        self.assertEqual(config['steps'], 1000)

    def mock_job(self, parent, allocated=True, fail_probe=False):
        project = parent/'project'; (project/'hpc').mkdir(parents=True)
        shutil.copy(ROOT/'hpc/root_train_all_aug.json', project/'hpc')
        prefix = parent/'prefix'; (prefix/'bin').mkdir(parents=True)
        binary = prefix/'bin/python'
        binary.write_text('#!/bin/sh\necho "python: $* | visible=$CUDA_VISIBLE_DEVICES" >> "$TEST_LOG"\n'
                          'if [ "${FAIL_PROBE:-0}" = 1 ] && [ "$1" = hpc/check_root_gpu.py ]; then exit 7; fi\n')
        binary.chmod(0o755)
        tools = parent/'tools'; tools.mkdir()
        for name in ('module', 'nvidia-smi', 'srun'):
            path = tools/name
            path.write_text('#!/bin/sh\necho "'+name+': $*" >> "$TEST_LOG"\n'+
                            ('shift\nexec "$@"\n' if name == 'srun' else ''))
            path.chmod(0o755)
        env = dict(os.environ, PLANTSEG_ROOT=str(project), PLANTSEG_ENV=str(prefix),
                   PATH=str(tools)+os.pathsep+os.environ['PATH'], TEST_LOG=str(parent/'launch.log'),
                   CUDA_VISIBLE_DEVICES='3', FAIL_PROBE='1' if fail_probe else '0')
        env.pop('SLURM_JOB_ID', None)
        if allocated:env['SLURM_JOB_ID'] = '12345'
        result = subprocess.run(['bash', str(ROOT/'hpc/train_roots_all_aug.slurm')], env=env,
                                capture_output=True, text=True, timeout=15)
        log = (parent/'launch.log').read_text() if (parent/'launch.log').exists() else ''
        return result, log, project

    def test_mock_allocation_runs_preflights_then_training_in_unique_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, log, project = self.mock_job(Path(tmp))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('module: load cuda', log)
            self.assertLess(log.index('hpc/check_root_gpu.py'), log.index('app/root_trainer.py'))
            self.assertLess(log.index('app/root_dataset.py check'), log.index('app/root_trainer.py'))
            self.assertIn('--run-dir '+str(project/'root_runs/all_aug_12345'), log)
            self.assertIn('visible=3', log)

    def test_no_login_node_training_without_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, log, _ = self.mock_job(Path(tmp), allocated=False)
            self.assertEqual(result.returncode, 2); self.assertIn('sbatch', result.stderr)
            self.assertEqual(log, '')

    def test_failed_gpu_preflight_stops_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, log, _ = self.mock_job(Path(tmp), fail_probe=True)
            self.assertEqual(result.returncode, 7)
            self.assertNotIn('app/root_trainer.py', log)

    def test_cli_run_directory_override_is_saved_without_touching_default_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source, work, data = fixtures(root); approve_all(work, data, source)
            config = dict(work=str(work), source_root=str(source), run_dir=str(root/'unused'),
                          steps=1, tile=64, batch=1, preview_every=1, preview_count=1,
                          arch='unet_small', device='cpu', connectivity_weight=0.)
            path = root/'config.json'; path.write_text(json.dumps(config)); run = root/'job_12345'
            result = subprocess.run([sys.executable, str(ROOT/'app/root_trainer.py'), '--config', str(path),
                                     '--run-dir', str(run)], capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root/'unused').exists())
            self.assertEqual(json.loads((run/'config.json').read_text())['run_dir'], str(run))
            self.assertEqual(json.loads((run/'status.json').read_text())['status'], 'completed')


if __name__ == '__main__':unittest.main()
