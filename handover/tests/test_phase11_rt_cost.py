"""Focused tests for the isolated, frozen RT-cost pilot."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

from handover.coordination import CoordinatedValuePolicy
from handover.dynamic_env import DynamicLEOHandoverEnv
from handover.eval_rt_cost import shortlist, summarize, SCENES, METRICS
from handover.graph import collate_cell_graphs
from handover.replay_buffer import FrozenCostReplay
from handover.rt_cost import FrozenRTAgent, CostLearner, compute_upper_cvar, risk_adjusted_score
from handover.train_rt_cost import scenario, calibration, run_episode

CKPTS = Path(__file__).resolve().parents[1] / "checkpoints_paper"


class CostTests(unittest.TestCase):
    def test_fractional_upper_tail(self):
        z = torch.tensor([[[2., 8., 1., 4.]]])
        self.assertAlmostEqual(compute_upper_cvar(z, .375).item(), (8 + 2) / 1.5, places=5)
        self.assertAlmostEqual(compute_upper_cvar(z, 1).item(), 3.75)
        with self.assertRaises(ValueError):
            compute_upper_cvar(z, 0)

    def test_controls_and_empty_cell(self):
        r = torch.tensor([[1., 1.]])
        z = torch.tensor([[[0., 2.], [1., 1.]]])
        b = dict(rt_frac=torch.tensor([.2]), rt_urg=torch.tensor([.1]),
                 rt_drop=torch.tensor([.2]), x_cell=torch.ones(1, 1, 1))
        for mode, expected in dict(B=[1., 1.], C=[0., 0.], D=[-1., 0.], E=[0., 1.], F=[.5, 1.]).items():
            torch.testing.assert_close(risk_adjusted_score(r, z, b, mode, 1., .5), torch.tensor([expected]))
            self.assertTrue(torch.equal(risk_adjusted_score(r, z, b, mode, 0., .5), r))
        b["x_cell"].zero_()
        self.assertTrue(torch.equal(risk_adjusted_score(r, z, b, "D", 2., .5), r))

    def test_interval_contains_outage_and_masked_recovery(self):
        buf = FrozenCostReplay(1, 1, .5, capacity=2)
        def step(x, drop, exits, sid):
            srv = NS(cell_rt_drop_rate=np.array([drop]), cell_expired_rt_pkts=np.array([drop*exits]),
                     cell_served_rt_pkts=np.array([(1-drop)*exits]))
            buf.step({0: [x]} if x is not None else {}, srv, NS(new_cell_sat_id=[sid]), [0])
        step(10, .0, 0, 1)
        step(None, 1., 10, -1)
        step(None, .4, 10, 2)
        step(44, .0, 0, 3)
        step(55, .0, 1, 3)
        self.assertEqual((buf.size, buf.empty, buf.masked, buf.unassigned), (1, 1, 1, 1))
        self.assertAlmostEqual(buf.cost[0], .6)
        self.assertAlmostEqual(buf.discount[0], .125)
        self.assertEqual(buf.next_features[0, 0], 44)
        buf.reset_episode()
        step(12, 1., 2, 1)
        self.assertEqual(buf.size, 1)  # No cross-episode transition.

    def test_frozen_update_and_sidecar(self):
        cfg = scenario("standard", 25)
        agent = FrozenRTAgent(cfg, CKPTS)
        learner = CostLearner(agent)
        old = {k: p.clone() for k, p in agent.net.state_dict().items()}
        head = [p.detach().clone() for p in agent.c_head.parameters()]
        replay = FrozenCostReplay(cfg.M, agent.feature_dim, cfg.gamma)
        rng = np.random.default_rng(72)
        run_episode(agent, cfg, 30001, replay=replay, rng=rng)
        self.assertGreater(replay.size, 0)
        loss = learner.update(replay.sample(rng, 32))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(head, agent.c_head.parameters())))
        self.assertTrue(all(torch.equal(old[k], p) for k, p in agent.net.state_dict().items()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in agent.net.parameters()))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rt_cost.pt"
            agent.save(path, {"gamma": cfg.gamma}, 1)
            new = FrozenRTAgent(cfg, CKPTS)
            new.load(path)
            for x, y in zip(agent.c_head.parameters(), new.c_head.parameters()):
                self.assertTrue(torch.equal(x, y))
            new.base.checkpoint_sha256 = "wrong"
            with self.assertRaises(ValueError):
                new.load(path)

    def test_lambda_zero_and_observation_copy(self):
        cfg = scenario("standard", 20)
        agent = FrozenRTAgent(cfg, CKPTS, "F", 0.)
        env = DynamicLEOHandoverEnv(cfg)
        out = env.reset(seed=9001, duration_s=20)
        tested = 0
        while not out.done:
            cells, obs, score = agent.score_triggered_cells(out, env)
            _, _, ref = agent.base.score_triggered_cells(out, env)
            np.testing.assert_array_equal(score, ref)
            if len(cells):
                self.assertAlmostEqual(obs[0].rt_drop, env.cell_recent_rt_drop[cells[0]])
                self.assertAlmostEqual(collate_cell_graphs([obs[0].copy()])["rt_drop"][0], obs[0].rt_drop)
                tested += len(cells)
            prop, fb = CoordinatedValuePolicy(agent, barrier="adaptive").select_actions(out, env)
            out = env.step(prop, fallback_rankings=fb, atomic_batch=True)
        self.assertGreater(tested, 0)

    def test_calibration_excludes_empty_and_truncated_windows(self):
        preds = [(0, 0, np.array([0., 1.])), (1, 0, np.zeros(2)), (0, 1, np.zeros(2))]
        stats = calibration(preds, [[.5, 0], [1., 0]], [[1, 0], [1, 0]], .5, horizon=2)
        self.assertEqual(stats["samples"], 1)
        self.assertEqual(stats["coverage80"], 1.)
        self.assertEqual(stats["coverage80_strict"], 0.)

    def test_validation_may_retain_baseline(self):
        def rows(delta):
            def case(sd, v):
                metrics = {k: 1.0 for k in METRICS}
                for k in ("rt_drop_rate", "rt_drop_cell_p95", "rt_drop_cell_cvar05"):
                    metrics[k] += v
                return dict(seed=sd, metrics=metrics, changed_raw=0, changed_match=0, triggers=1)
            return {scene: summarize([case(9001, delta), case(9002, delta)],
                                     [case(9001, 0), case(9002, 0)]) for scene in SCENES}
        data = {"B": rows(0), "C": rows(0), "E": rows(.001)}
        self.assertFalse(shortlist(data))
        data["F"] = rows(-.001)
        self.assertEqual(shortlist(data), ["F"])


if __name__ == "__main__":
    unittest.main()
