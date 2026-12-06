from pathlib import Path
import json
import tempfile
import unittest
from ashsim.config import PROJECT, validated, parse_yaml, dump_yaml
from ashsim.io import safe_destination, save_npz, output_times, run, preflight


class OutputTests(unittest.TestCase):
    def test_no_protected_writes(self):
        protected = PROJECT.parent/'external-mssg-project/auto-simulator/main.py'
        with self.assertRaises(ValueError):safe_destination(protected)
        with self.assertRaises(ValueError):save_npz(protected, x=1)
        with self.assertRaises(ValueError):safe_destination(PROJECT/'..'/'mssg_data'/'bad.npz')

    def test_yaml_resolved_round_trip(self):
        cfg = validated({})
        self.assertEqual(parse_yaml(dump_yaml(cfg)), cfg)

    def test_output_times_include_initial_and_final(self):
        self.assertEqual(output_times(25, 10), [0., 10., 20., 25.])
        self.assertEqual(output_times(0, 10), [0.])

    def test_tiny_run_output_and_overwrite_rejection(self):
        with tempfile.TemporaryDirectory(prefix='ashsim-test-', dir=PROJECT/'runs') as tmp:
            case = Path(tmp).name+'_case'
            cfg = validated({'case_name':case, 'duration_s':.2, 'output_interval_s':.1,
                           'domain':{'nx':1, 'ny':1, 'nz':4}, 'output':{'plots':False}})
            target, metadata = run(cfg)
            try:
                self.assertEqual(metadata['status'], 'complete')
                self.assertLess(metadata['max_relative_budget_error'], 1e-12)
                self.assertEqual(len(metadata['snapshots']), 3)
                from ashsim.validation import validate_run
                result = validate_run(target)
                self.assertTrue(result['passed'])
                self.assertEqual(len(result['snapshots_checked']), 3)
                with self.assertRaises(FileExistsError):validate_run(target)
                self.assertTrue((target/'budget.csv').exists())
                before = (target/'metadata.json').read_bytes()
                with self.assertRaises(FileExistsError):run(cfg)
                self.assertEqual((target/'metadata.json').read_bytes(), before)
            finally:
                # Only this test's newly created isolated fixture is removed.
                import shutil
                shutil.rmtree(target)

    def test_estimate_has_positive_limits(self):
        result = preflight(validated({'domain':{'nx':2, 'ny':2, 'nz':4}}))
        self.assertGreater(result['estimate']['estimated_disk_upper_bytes'], 0)
        self.assertGreater(result['estimate']['estimated_memory_upper_bytes'], 0)

    def test_sensitivity_configs_use_each_actual_scheme(self):
        from ashsim.__main__ import sensitivity
        from ashsim.config import load_config
        with tempfile.TemporaryDirectory(prefix='ashsim-sensitivity-', dir=PROJECT/'runs') as tmp:
            result = sensitivity(validated({}), Path(tmp)/'configs')
            cases = [load_config(path) for path in result['written_configs']]
            self.assertEqual(result['count'], 18)
            self.assertEqual(result['jobs_submitted'], 0)
            combinations = {(c['particles']['diameters_um'][0], c['diffusion']['K_h'], c['advection_scheme']) for c in cases}
            self.assertEqual(len(combinations), 18)

    def test_real_grid_run_refuses_login_node_before_creating_outputs(self):
        from unittest.mock import patch
        from ashsim.io import prepare
        import os
        cfg = validated({'case_name':'test_batch_gate_no_output', 'domain':{'nx':1, 'ny':1, 'nz':3}})
        prepared = prepare(cfg)
        cfg['domain']['source'] = 'mssg'
        with patch('ashsim.io.prepare', return_value=prepared), patch.dict(os.environ, clear=False):
            os.environ.pop('PBS_JOBID', None)
            with self.assertRaisesRegex(RuntimeError, 'CPU batch'):run(cfg)
        self.assertFalse((PROJECT/'runs'/cfg['case_name']).exists())

    def test_readback_detects_corrupt_negative_array(self):
        import numpy as np
        from ashsim.validation import validate_run
        with tempfile.TemporaryDirectory(prefix='ashsim-corrupt-', dir=PROJECT/'runs') as tmp:
            cfg = validated({'case_name':Path(tmp).name+'_case', 'duration_s':0,
                           'domain':{'nx':1, 'ny':1, 'nz':2}, 'output':{'plots':False}})
            target, _ = run(cfg)
            try:
                path = target/'snapshot_000000.npz'
                with np.load(path) as d:arrays = {k:d[k] for k in d.files}
                arrays['concentration_kgm3'][0, 0, 0, 0] = -1
                np.savez(path, **arrays)  # Deliberately corrupt this isolated test fixture.
                with self.assertRaisesRegex(ValueError, 'negative'):validate_run(target)
                self.assertFalse((target/'validation.json').exists())
            finally:
                import shutil
                shutil.rmtree(target)
