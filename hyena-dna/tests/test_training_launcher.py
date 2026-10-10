"""Exercise Slurm launcher's setup/failure branches without a GPU or pip installs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
FAKE_PYTHON = '''#!/usr/bin/python3
import json, os, pathlib, sys
args = sys.argv[1:]
if args[:1] == ['-u']:
    args = args[1:]
log = pathlib.Path(os.environ['LAUNCHER_TEST_LOG'])
history = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
source = sys.stdin.read() if args and args[0] == '-' else ''
if args[:2] == ['-m', 'venv']:
    stage = 'create_env'
elif args[:2] == ['-m', 'pip']:
    stage = 'pip'
elif args and args[0] == 'train_hyena_rf.py':
    stage = 'train'
elif 'from torchvision.ops import StochasticDepth' in source:
    stage = 'libraries'
elif 'from importlib.metadata import version' in source:
    stage = 'dependencies'
elif 'CUDA forward/backward check passed' in source:
    stage = 'kernel'
else:
    raise SystemExit('Unrecognized invocation: ' + str(args))
with log.open('a') as handle:
    handle.write(json.dumps({'stage': stage, 'args': args}) + '\\n')
mode = os.environ.get('LAUNCHER_TEST_MODE', 'ready')
if stage == 'create_env':
    target = pathlib.Path(args[2]) / 'bin' / 'python'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(pathlib.Path(__file__).resolve())
if stage == 'libraries' and mode == 'needs_cuda':
    if not any('torch==2.7.1' in event['args'] for event in history):
        raise SystemExit(1)
if stage == 'dependencies' and mode == 'needs_deps':
    if not any(event['stage'] == 'pip' and 'datasets>=4.8,<5' in event['args'] for event in history):
        raise SystemExit(1)
if stage == 'kernel' and mode == 'broken_gpu':
    raise SystemExit(1)
if stage == 'pip' and mode == 'install_failure':
    raise SystemExit(1)
if stage == 'libraries' and mode == 'install_failure':
    raise SystemExit(1)
'''


class TrainingLauncherTests(unittest.TestCase):
    def run_launcher(self, mode='ready', existing=True, explicit=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake = root / 'python3'
            fake.write_text(FAKE_PYTHON)
            fake.chmod(0o755)
            venv = root / 'venv'
            if existing:
                (venv / 'bin').mkdir(parents=True)
                (venv / 'bin' / 'python').symlink_to(fake)
            dataset = root / 'dataset'
            dataset.mkdir()
            (dataset / 'dataset_dict.json').write_text('{}')
            env = os.environ.copy()
            for key in ('HYENA_PYTHON', 'HYENA_VENV', 'TRAIN_CSV', 'TEST_CSV', 'WINDOW'):
                env.pop(key, None)
            env.update(HYENA_DIR=str(REPO), DATASET_DIR=str(dataset),
                       VQVAE_VENV=str(venv), LAUNCHER_TEST_LOG=str(root / 'events'),
                       LAUNCHER_TEST_MODE=mode, PATH=str(root) + ':' + env['PATH'])
            if not existing:
                env['HYENA_VENV'] = str(venv)
            if explicit:
                env['HYENA_PYTHON'] = str(venv / 'bin' / 'python')
            result = subprocess.run(['bash', str(REPO / 'scripts/train_hyena_rf.sh')],
                                    env=env, capture_output=True, text=True)
            events = [json.loads(line) for line in (root / 'events').read_text().splitlines()]
            return result, events

    def test_reuses_vqvae_environment_without_installing(self):
        result, events = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([event['stage'] for event in events], ['libraries', 'dependencies', 'kernel', 'train'])

    def test_creates_missing_environment(self):
        result, events = self.run_launcher(existing=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(events[0]['stage'], 'create_env')
        self.assertEqual(events[-1]['stage'], 'train')

    def test_installs_matching_cuda_packages(self):
        result, events = self.run_launcher(mode='needs_cuda')
        self.assertEqual(result.returncode, 0, result.stderr)
        install = next(event['args'] for event in events if 'torch==2.7.1' in event['args'])
        self.assertIn('torchvision==0.22.1', install)
        self.assertIn('https://download.pytorch.org/whl/cu118', install)
        self.assertEqual(events[-1]['stage'], 'train')

    def test_repairs_dependencies_then_checks_again(self):
        result, events = self.run_launcher(mode='needs_deps', explicit=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([event['stage'] for event in events].count('dependencies'), 2)
        self.assertTrue(any('transformers>=4.40,<5' in event['args'] for event in events))

    def test_gpu_failure_prevents_training(self):
        result, events = self.run_launcher(mode='broken_gpu')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('train', [event['stage'] for event in events])
        self.assertNotIn('pip', [event['stage'] for event in events])

    def test_failed_install_prevents_training(self):
        result, events = self.run_launcher(mode='install_failure')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('train', [event['stage'] for event in events])


if __name__ == '__main__':
    unittest.main()
