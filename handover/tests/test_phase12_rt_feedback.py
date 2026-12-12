"""Regression tests for causal service feedback and the paired experiment."""
import contextlib
import io
import json
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from handover import eval_rt_feedback as bench
from handover.eval_rt_cost import METRICS
from handover.rt_cost import beam_features, risk_adjusted_score
from handover.service_model import BeamHistory
from handover.train_rt_feedback import episode_spec, paired_samples, make_agents
from handover.train_rt_cost import run_episode, scenario


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_duty_backlog_gap_and_deadline(self):
        history = BeamHistory(2, 20.)
        for a, d in ((.5, True), (0, True), (0, True), (0, False), (0, True)):
            history.observe(np.array([a, 0]), np.array([d, False]))
        b = np.array([[1., 1., 0., 2.], [0., 0., 0., 0.]])
        np.testing.assert_allclose(history.finish(b), [[.1, .5, .5], [0, 0, 0]])
        micro = BeamHistory(2, 2.)
        for _ in range(40):
            micro.observe(np.array([0., 1.]), np.array([True, True]))
        b = np.zeros((3, 40))
        b[0, 29] = 3
        b[1, 30] = 1
        b[2, 39] = 1
        np.testing.assert_allclose(micro.finish(b, np.array([0, 0, 1])),
                                   [[0., 1., .25], [1., 0., 1.]])

    def test_previous_global_ids_and_unknown_candidates(self):
        out = NS(snap=NS(active_sat_ids=np.array([92, 71, 100])), cell_sat_id=np.array([71, 92, 92]))
        obs = NS(cur_sat_local=1, cand_local_sats=[0, 2, -1], cell_id=0)
        history = np.array([[.4, 1., .2], [.2, .3, .4], [0., 9., 1.]])
        f = beam_features(out, [obs], history, np.array([1, 1, 0])).numpy()[0]
        np.testing.assert_allclose(f[0, 3:], [.4, 1., .2, 1.])
        np.testing.assert_allclose(f[1, 3:], [.2, .3, .4, 1.])
        self.assertFalse(f[2:, 3:].any())
        np.testing.assert_allclose(f[:, :3], np.tile(history[0], (4, 1)))

    def test_full_weighted_cvar_and_gap(self):
        b = dict(x_cell=torch.ones(1, 1, 1), rt_frac=torch.tensor([.2]), rt_urg=torch.tensor([.1]),
                 rt_drop=torch.tensor([.1]), gap=torch.tensor([.8]))
        r = torch.ones(1, 2)
        z = torch.tensor([[[0., 2.], [1., 1.]]])
        for mode, expected in (("F", [.6, 1.]), ("G", [.2, .6]), ("H", [-.6, .2])):
            torch.testing.assert_close(risk_adjusted_score(r, z, b, mode, 1., .5), torch.tensor([expected]))
        b["rt_frac"].zero_()
        torch.testing.assert_close(risk_adjusted_score(r, z, b, "H", 1., .5), r)

    def test_stratified_replay(self):
        def pool(v):
            return NS(sample=lambda rng, n: (np.full((n, 11), v), np.full((n, 11), v),
                                            np.full(n, v), np.full(n, v)))
        batches = paired_samples(pool(0), pool(1), np.random.default_rng(1))
        self.assertEqual(batches["proxy"][2].sum(), 0)
        self.assertEqual(batches["mixed"][2].sum(), 32)
        self.assertEqual(batches["feedback"][0].shape, (128, 11))
        np.testing.assert_array_equal(batches["mixed"][0], batches["feedback"][0][:, :-7])
        cases = [episode_spec(ep, True, False) for ep in range(1, 121, 10)]
        self.assertEqual(sum(c[0].enable_hotspot_drift for c in cases), 6)
        self.assertEqual(len(set(c[1] for c in cases)), 12)

    def test_equal_initial_predictors_and_neutral_trajectory(self):
        agents = make_agents()
        x = torch.randn(10, agents["feedback"].feature_dim)
        torch.testing.assert_close(agents["proxy"].c_head(x[:, :-7]), agents["feedback"].c_head(x))
        for service in ("surrogate", "mappo_local"):
            def run(arm):
                return run_episode(agents[arm], scenario("standard", 3), 54000, service)
            a, b = run("proxy"), run("feedback")
            self.assertEqual(a["assignment_sha256"], b["assignment_sha256"])
            for k in METRICS:
                self.assertEqual(a["metrics"][k], b["metrics"][k])

    def test_experimental_seeds_disjoint(self):
        keys = list(bench.SEEDS)
        for i, key in enumerate(keys):
            for other in keys[:i]:
                self.assertTrue(set(bench.SEEDS[key]).isdisjoint(bench.SEEDS[other]))

    def test_holdout_gate_and_cache(self):
        # Synthetic metrics only. Exercise both outcomes without opening real holdout seeds.
        jobs = []

        class Pool(contextlib.nullcontext):
            def __init__(self, **kw):
                super().__init__(self)

            def submit(self, fn, path, spec, scene, duration, seed):
                jobs.append(seed)
                values = dict.fromkeys(METRICS, .3)
                for k in (bench.DROP, bench.P95, bench.C5, bench.PEAK):
                    values[k] -= .01 if spec == bench.CONTROLS["S-H"] else 0
                if regress:
                    values[bench.PEAK] = .4 if spec == bench.CONTROLS["S-H"] else .3
                fut = Future()
                fut.set_result(dict(seed=seed, metrics=values, triggers=1, changed_raw=0, changed_match=0))
                return fut

        for regress in (True, False):
            jobs.clear()
            with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "ProcessPoolExecutor", Pool), \
                    patch.object(bench, "verify_heads", return_value=dict(proxy="p", mixed="m", feedback="s")), \
                    contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                protocol = dict(smoke=False, head_sha256="old")
                for stage in ("screen", "pilot", "confirm"):
                    bench.evaluate(root, protocol, stage, 1)
                dev = json.loads((root / "pilot/summary.json").read_text())
                self.assertEqual(dev["selected"], None if regress else "S-H")
                self.assertEqual(len(jobs), 81 if regress else 111)
                self.assertEqual((root / "confirm/REPORT.md").exists(), not regress)
                if not regress:
                    test = json.loads((root / "confirm/summary.json").read_text())
                    self.assertEqual(set(test["results"]), {"B", "S-H"})
                    with self.assertRaises(ValueError):
                        bench.evaluate(root, dict(protocol, head_sha256="replacement"), "confirm", 1)


if __name__ == "__main__":
    unittest.main()
