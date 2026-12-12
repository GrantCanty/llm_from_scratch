import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import run_sweep


class SweepTests(unittest.TestCase):
    def config(self, directory):
        root = Path(directory)
        for name in ('train', 'val'):
            (root / name).mkdir(exist_ok=True)
        config = dict(data=dict(train_path=str(root / 'train'), val_path=str(root / 'val')),
                      model=dict(n_layers=1), training=dict(num_epochs=1, max_updates=2),
                      batch_size=16, trials=[dict(name='a'), dict(name='b', training=dict(learning_rate=.001))])
        path = root / 'config.json'
        path.write_text(json.dumps(config))
        return path

    def test_dry_run_imports_no_training_dependencies_and_writes_no_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            output = Path(directory) / 'results'
            with patch('run_sweep.run_process', side_effect=AssertionError('must not launch')):
                run_sweep.launch(config, output, 2, dry_run=True)
            self.assertFalse(output.exists())
            # Run help in a fresh interpreter that rejects any Torch/dataset import.
            code = "import sys,runpy; sys.modules['torch']=None; sys.modules['datasets']=None; sys.argv=['run_sweep.py','--help']; runpy.run_path('run_sweep.py',run_name='__main__')"
            result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_two_jobs_overlap_and_keep_outputs_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            output = Path(directory) / 'results'
            barrier = threading.Barrier(2)
            seen = []
            def fake_process(job):
                seen.append(job)
                barrier.wait(timeout=5)
                time.sleep(.02)
                return dict(name=job['name'], status='ok', scored_tokens=100, updates=2, exit_code=0)
            with patch('run_sweep.run_process', side_effect=fake_process):
                summary = run_sweep.launch(config, output, 2)
            self.assertEqual(len(seen), 2)
            self.assertNotEqual(seen[0]['directory'], seen[1]['directory'])
            self.assertEqual(summary['aggregate_wall_tokens_per_second'], 200 / summary['sweep_wall_seconds'])
            self.assertTrue((output / 'summary.csv').exists())
            self.assertEqual(json.loads((output / 'b/config.json').read_text())['training']['learning_rate'], .001)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                run_sweep.launch(config, output, 2)

    def test_real_subprocess_failure_is_reported_and_logged(self):
        with tempfile.TemporaryDirectory() as directory:
            job = dict(name='broken', directory=directory, log=str(Path(directory) / 'trial.log'),
                       env=dict(os.environ), command=[sys.executable, '-c', "print('failure detail'); raise SystemExit(3)"])
            result = run_sweep.run_process(job)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['exit_code'], 3)
            self.assertIn('failure detail', Path(job['log']).read_text())

    def test_duplicate_and_unsafe_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.config(directory)
            config = json.loads(path.read_text())
            for name in ('a', '../outside'):
                config['trials'][1]['name'] = name
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    run_sweep.load_plan(path)
