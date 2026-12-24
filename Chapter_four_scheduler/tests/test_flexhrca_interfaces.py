"""Static, tensor-only, and mocked checks. No case scheduling or training."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from case_benchmark import protocol as p
from case_benchmark.runner import checked_record


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = p.prepare()
        cls.cfg = p.config()

    def test_twenty_cases_and_300_jobs(self):
        report = self.report
        self.assertEqual(report['static_cases'], 20)
        self.assertEqual(report['expected_records'], 300)
        self.assertEqual(len({p.run_key(j) for j in report['identity']['jobs']}), 300)
        self.assertFalse(report['formal_scheduling_executed'])
        self.assertFalse(report['training_executed'])
        self.assertEqual(report['identity']['q_runtime_capacity'], 3295)

    def test_deterministic_rules_run_once(self):
        jobs = self.report['identity']['jobs']
        self.assertEqual(sum(j['seed'] is None for j in jobs), 60)
        self.assertEqual(sum(j['method'] == 'F11-B' for j in jobs), 40)

    def test_no_duplicate_or_unknown_methods(self):
        for methods in ([], ['GA', 'GA'], ['Discrete SAC']):
            with self.assertRaises(ValueError):
                p.jobs(self.cfg, self.report['identity']['cases'], methods)

    def test_run_requires_explicit_execute(self):
        proc = subprocess.run([sys.executable, '-m', 'case_benchmark', 'run', '--out', 'unused'],
                              capture_output=True, text=True, cwd=p.ROOT)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('--execute', proc.stderr)
        self.assertFalse((p.ROOT / 'unused').exists())

    def test_prepare_never_imports_engine_or_runtime(self):
        code = ("from case_benchmark.protocol import prepare; prepare(['GA']); import sys; "
                "assert 'engine' not in sys.modules; assert 'torch' not in sys.modules; "
                "assert 'case_benchmark.runtime' not in sys.modules")
        subprocess.run([sys.executable, '-c', code], check=True, cwd=p.ROOT)

    def test_immutable_and_path_escape(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'protocol.json'
            p.write(path, {'a': 1}, immutable=True)
            p.write(path, {'a': 1}, immutable=True)
            with self.assertRaises(ValueError):
                p.write(path, {'a': 2}, immutable=True)
            with self.assertRaises(ValueError):
                p.inside(d, '../escape')

    def test_resume_rejects_other_case_protocol_or_metric(self):
        identity = self.report['identity']
        job = identity['jobs'][0]
        case = identity['cases'][0]
        obj = dict(job=job, protocol_sha256=p.digest(identity), instance_sha256=case['sha256'],
                   status='success', Cmax=10, seconds=0.2, result={})
        checked_record(obj, job, identity, lambda *_: 10)
        for field, value in [('protocol_sha256', 'wrong'), ('instance_sha256', 'wrong'),
                             ('Cmax', 11), ('status', 'failed')]:
            bad = dict(obj, **{field: value})
            with self.assertRaises(ValueError):
                checked_record(bad, job, identity, lambda *_: 10)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Install benchmark dependencies for tensor checks')
class TensorAndRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from case_benchmark.runtime import bootstrap
        bootstrap()
        import torch
        torch.set_num_threads(1)
        cls.identity = p.prepare()['identity']

    def test_all_sixteen_frozen_checkpoints_load_strictly(self):
        from case_benchmark.runtime import load_pair
        for method in ('F11-B', 'DQN', 'D3QN', 'PPO-IPPO'):
            for seed in (20268411, 20268413):
                pair = load_pair(method, seed, self.identity)
                self.assertEqual(set(pair), {'upper', 'lower', 'lower_sha'})

    def test_q_padding_preserves_scores_and_accepts_action_beyond_256(self):
        import numpy as np
        import torch
        from case_benchmark.runtime import load_pair
        for method in ('DQN', 'D3QN'):
            agent = load_pair(method, 20268411, self.identity)['lower']
            x = np.zeros((3295, 33), dtype=np.float32)
            x[:200, :-1] = np.random.default_rng(5).normal(size=(200, 32))
            x[:200, -1] = 1
            with torch.no_grad():
                old = agent.net(x[None, :256])[0]
                extended = agent.net(x[None])[0]
            torch.testing.assert_close(old[0, :200], extended[0, :200], atol=1e-5, rtol=1e-5)
            x[300, -1] = 1
            mask = np.zeros(3295, dtype=bool)
            mask[300] = True
            self.assertEqual(agent.act(dict(obs=x, mask=mask)), 300)

    def test_final_rules_do_not_modify_original(self):
        from case_benchmark.runtime import isolated_rules
        from formal_benchmark.algorithms import dispatching_rules as old
        before = copy.deepcopy(old.DEFINITIONS)
        module = isolated_rules()
        self.assertEqual(module.DEFINITIONS['CDR3']['allocation'], 'MLF')
        self.assertEqual(old.DEFINITIONS, before)
        self.assertEqual(old.DEFINITIONS['CDR3']['allocation'], 'ECF')

    def test_f11_calls_feedback_B_without_lookahead(self):
        from case_benchmark.runtime import solve
        pair = dict(upper=object(), lower=object(), lower_sha='pinned')
        with patch('formal_benchmark.f11_adapters.native', return_value=({'Cmax': 12}, {}, {})) as native, \
             patch('formal_benchmark.f11_adapters.enhance', return_value=({'Cmax': 10}, {})) as enhance:
            result, _ = solve(object(), 'F11-B', 20268411, self.identity, pair)
            self.assertEqual(result['Cmax'], 10)
            self.assertEqual(enhance.call_args.args[-1], 'B')
            self.assertEqual(native.call_count, 1)

    def test_ga_and_de_keep_original_budget_without_solving(self):
        from case_benchmark.runtime import solve
        for method in ('GA', 'DE'):
            target = 'formal_benchmark.algorithms.' + method.lower() + '.search'
            with patch(target, return_value={'result': {'Cmax': 10}, 'nfev': 1}) as search:
                solve(object(), method, 20268411, self.identity)
                self.assertEqual(search.call_args.kwargs['population'], 24)
                self.assertEqual(search.call_args.kwargs['generations'], 20)
                if method == 'GA':
                    self.assertEqual(search.call_args.kwargs['mutation_rate'], .15)

    def test_mocked_run_save_report_and_resume(self):
        from case_benchmark import runner
        cfg = p.config()
        identity = dict(self.identity, cases=self.identity['cases'][:1], models=[])
        identity['jobs'] = p.jobs(cfg, identity['cases'], identity['methods'])
        fake_preflight = dict(identity=identity, ready=True)
        with tempfile.TemporaryDirectory() as d, \
             patch.object(runner, 'prepare', return_value=fake_preflight), \
             patch.object(runner, 'check', return_value=7), \
             patch('model.load_instance', return_value=object()), \
             patch('case_benchmark.runtime.solve', return_value=({'Cmax': 7}, {})) as solve:
            completed = runner.evaluate(d)
            self.assertEqual(completed['records'], 15)
            self.assertTrue(completed['all_nine_methods'])
            self.assertEqual(solve.call_count, 15)
            self.assertTrue((Path(d) / 'per_case.csv').exists())
            runner.evaluate(d)
            self.assertEqual(solve.call_count, 15)  # Verified resume, no extra solves.
            path = Path(d) / 'cases' / (p.run_key(identity['jobs'][0]) + '.json.gz')
            import gzip
            obj = runner.load_record(path)
            obj['Cmax'] = 99
            with gzip.open(path, 'wt', encoding='utf-8') as stream:
                json.dump(obj, stream)
            with self.assertRaises(ValueError):
                runner.evaluate(d)


if __name__ == '__main__':
    unittest.main()
