"""Regression tests for atomic admission, replay, evaluation provenance and controls."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch

from handover.admission import STAY, UNMATCHED, UnifiedAdmissionController
from handover.config import HandoverConfig
from handover.coordination import (
    CoordinatedValuePolicy, MCMFAtomicPolicy, admitted_decisions, overload_cost, solve_capacity_matching,
)
from handover.eval_cache import evaluation_record, matching_results
from handover.evaluate import load_drl_agent
from handover.hgat_qrdqn import DRLHandoverAgent
from handover.run_paper_experiments import (
    _build_ablation_entries, _build_closed_loop_specs, _eval_entries, run_suite_closed_loop,
)
from handover.train import _collect_episode_into_replay, train_algo


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.cfg = HandoverConfig(M=3, J=1)
        self.snap = NS(active_sat_ids=np.array([50, 10]), V_geo=np.ones((2, 3), int),
                       rvt_s=np.full((2, 3), 60.0))
        self.prev = np.array([50, 10, -1])
        self.d = np.array([[10., 1., 0.1], [10., 1., 0.1]])

    def admit(self, proposals):
        return UnifiedAdmissionController(self.cfg).admit(
            self.snap, self.prev, np.array(proposals), np.zeros(3, bool), np.zeros(3), self.d,
            atomic_batch=True,
        )

    def test_overflow_releases_incumbent_but_stay_holds_slot(self):
        a = self.admit([UNMATCHED, STAY, 0])
        self.assertTrue(a.atomic_committed)
        np.testing.assert_array_equal(a.new_cell_sat_id, [-1, 10, 50])
        self.assertFalse(self.admit([STAY, STAY, 0]).atomic_committed)
        self.assertFalse(self.admit([99, STAY, 0]).atomic_committed)
        # Recovery may use a free satellite after the matched batch is fixed.
        a = self.admit([UNMATCHED, 0, UNMATCHED])
        self.assertTrue(a.atomic_committed)
        np.testing.assert_array_equal(a.new_cell_sat_id, [10, 50, -1])

    def test_both_atomic_matchers_emit_overflow(self):
        trig = NS(i_trig=np.array([1, 0, 1]), stay_allowed=np.ones(3, bool), i_force=np.zeros(3))
        env = NS(cfg=self.cfg, _last_ho_time=np.full(3, -99), _last_ho_from_sat=np.full(3, -1))
        out = NS(t=5, snap=self.snap, trigger=trig, d_nm=self.d, cell_sat_id=self.prev,
                 Z=np.array([[1, 0, 0], [0, 1, 0]]), cell_ho_cost=np.ones(3))
        learned, _ = solve_capacity_matching(out, env, np.array([0, 2]), {0: {0: -10}, 2: {0: 1}})
        manual, _ = MCMFAtomicPolicy().select_actions(out, env)
        for prop in (learned, manual):
            np.testing.assert_array_equal(prop, [UNMATCHED, STAY, 0])
            self.assertTrue(self.admit(prop).atomic_committed)

    def test_committed_actions_use_pre_step_ids_and_masks(self):
        obs = NS(cur_sat_local=0, cand_local_sats=np.array([1, 2, -1]), action_mask=np.array([1, 1, 0, 0]))
        records = admitted_decisions(dict.fromkeys(range(5), obs), [50, 10, 90], [10, 50, -1, 90, 999])
        self.assertEqual({m: a for m, (_, a) in records.items()}, {0: 1, 1: 0})
        obs.action_mask[0] = 0
        self.assertFalse(admitted_decisions({0: obs}, [50, 10], [50]))

    def test_rollout_relabels_coordinated_actions_only(self):
        obs = NS(cur_sat_local=0, cand_local_sats=np.array([1, -1]), action_mask=np.array([1, 1, 0]))
        env = Mock()
        env.reset.return_value = NS(done=False, snap=self.snap)
        env.step.return_value = NS(done=True, trigger=NS(i_trig=np.zeros(3)),
                                   admission=NS(new_cell_sat_id=np.array([10, -1, 999])))
        env.get_episode_summary.return_value = {}
        pol, tracker = Mock(), Mock()
        pol.propose_with_observations.return_value = ([STAY] * 3, None, dict.fromkeys(range(3), obs))
        pol.select_actions_with_obs.return_value = ([STAY] * 3, None, {0: (obs, 0)})
        tracker.pop_ready_cells.return_value = []
        for atomic in (True, False):
            tracker.reset_mock()
            with patch("handover.train.compute_step_rewards", return_value=(np.zeros(3), None, None)):
                _, summary = _collect_episode_into_replay(
                    None, pol, env, tracker, None, {}, 1337, 1, 200, 28., None, use_atomic=atomic,
                )
            tracker.record_decision.assert_called_once_with(0, obs, int(atomic))
            if atomic:
                self.assertEqual(summary["replay_skipped_mask"], 1)
                self.assertEqual(summary["replay_skipped_outage"], 1)

    def test_adaptive_limits_and_smooth_cost(self):
        pol = CoordinatedValuePolicy(NS(name="test"), barrier="adaptive")
        env = NS(cfg=self.cfg)
        for load, expected in [(1.0, 0), (2.025, 0.5), (3.0, 1)]:
            scale = pol._barrier_scale(NS(sat_rho=np.array([load])), env)
            self.assertAlmostEqual(scale, expected)
            cost = pol._build_sat_cost_fn(scale)
            self.assertAlmostEqual(cost(0, 1, 1, 3.5) if cost else 0, 0.75 * expected)
        self.assertEqual(overload_cost(-1., 2.), 0.)
        self.assertEqual(overload_cost(1., 2.), 0.25)
        self.assertEqual(overload_cost(2., 2.), 1.)
        self.assertEqual(overload_cost(3., 0.), 3.)

    def test_gated_risk_is_inference_only(self):
        ag = DRLHandoverAgent(self.cfg)
        ag.gated_risk = True
        q = torch.tensor([[[0., 1., 2., 5.]]]).repeat(3, 1, 1)
        frac, urg = torch.full((3,), .25), torch.tensor([0., 0., .9])
        trend = torch.tensor([0., -3., 0.])
        scores = ag._action_scores(q, None, frac, urg, eval_mode=True, serving_trend=trend)
        self.assertEqual(float(scores[0, 0]), 2.)
        self.assertLess(float(scores[1, 0]), 2.)
        self.assertLess(float(scores[2, 0]), float(scores[1, 0]))
        target = ag._action_scores(q, None, frac, urg, serving_trend=trend)
        ag.gated_risk = False
        torch.testing.assert_close(target, ag._action_scores(q, None, frac, urg))

    def test_fingerprints_reject_stale_model_settings_and_scheduler(self):
        with tempfile.TemporaryDirectory() as td:
            scheduler = Path(td) / "scheduler"
            scheduler.write_bytes(b"v1")
            self.cfg.mappo_local_ckpt = str(scheduler)
            ag = NS(name="test", checkpoint_sha256="a", twin_eval_mode="mean")
            pol = CoordinatedValuePolicy(ag)
            def record():
                return evaluation_record(pol, self.cfg, [1], 2, "mappo_local", False, True)
            before = record()
            row = dict(evaluation=before, seeds=[1], cases=[{}], mean={"x": 1}, ci95={"x": 0})
            cache = json.loads(json.dumps({"p": row, "obsolete": row}))
            self.assertEqual(list(matching_results(cache, {"p": before})), ["p"])
            for obj, name, change in [(pol, "ood_thresh", 4.), (ag, "checkpoint_sha256", "b"),
                                      (ag, "twin_eval_mode", "min"), (self.cfg, "J", 2)]:
                old = getattr(obj, name)
                setattr(obj, name, change)
                self.assertFalse(matching_results(cache, {"p": record()}))
                setattr(obj, name, old)
            scheduler.write_bytes(b"v2")
            self.assertFalse(matching_results(cache, {"p": record()}))
            self.assertFalse(matching_results({"p": {"seeds": [1]}}, {"p": before}))

    def test_stale_rows_are_recomputed_and_current_rows_are_reused(self):
        entries = [("MCMF", MCMFAtomicPolicy(), False, True)]
        with patch("handover.run_paper_experiments.run_policy_episodes") as run:
            metrics = dict.fromkeys(["total_handovers", "ping_pong_rate", "outage_rate", "rt_drop_rate",
                                     "rt_delivered_delay_ms", "effective_tput_mbps", "load_variance",
                                     "jain_fairness", "decision_ms_per_step"], 0.)
            run.return_value = dict(cases=[metrics], seeds=[2], mean=metrics, ci95=metrics)
            result = _eval_entries(entries, self.cfg, [2], 5, existing={"MCMF": {"mean": metrics}})
            _eval_entries(entries, self.cfg, [2], 5, existing=result)
            self.assertEqual(run.call_count, 1)
            _eval_entries(entries, self.cfg, [2], 6, existing=result)
            self.assertEqual(run.call_count, 2)

    def test_closed_loop_cache_drops_removed_ft_and_legacy_rows(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = HandoverConfig(episode_duration_s=120, num_users=200, input_rate_mbps=28.)
            seeds = [1001, 1002]
            filename = Path(td) / "suite6_mappo_closed_loop.json"
            pol = MCMFAtomicPolicy()
            pol.name = "MCMF-HO"
            record = evaluation_record(pol, cfg, seeds, 120, "mappo_local", False, True)
            row = dict(evaluation=record, seeds=seeds, cases=[{}, {}], mean={"x": 1}, ci95={"x": 0})
            results = {"MCMF-HO": row, "removed (CL-FT)": row, "RA-HO": {"seeds": seeds}}
            filename.write_text(json.dumps(dict(duration=120, seeds=seeds, results=results)))
            seen = []
            def skip(spec, *_):
                seen.append(spec[0])
                return spec[0], None, 0.
            with patch("handover.run_paper_experiments._eval_closed_loop_worker", side_effect=skip):
                run_suite_closed_loop(td, td, seeds=seeds, service_mode="mappo_local")
            self.assertNotIn("MCMF-HO", seen)
            self.assertIn("RA-HO", seen)
            self.assertEqual(list(json.loads(filename.read_text())["results"]), ["MCMF-HO"])

    def test_v2_loader_and_single_factor_controls(self):
        folder = str(Path(__file__).resolve().parents[1] / "checkpoints_paper")
        ag, _ = load_drl_agent(folder, self.cfg, "tra_hgdrl")
        self.assertTrue(ag.dueling and ag.use_trend_feats and ag.num_heads == 4)
        policies = {k: p for k, p, _, _ in _build_ablation_entries(folder, self.cfg, "adaptive")}
        self.assertEqual(policies["TRA-HGDRL"].barrier, "adaptive")
        self.assertEqual(policies["w/o Barrier"].barrier, "off")
        self.assertEqual(policies["w/o Coord"].twin_eval_mode, "mean")
        self.assertEqual(policies["w/o Risk (inference)"].agent.fixed_alpha, 1.)
        self.assertEqual(policies["w/o Risk (inference)"].agent.checkpoint_sha256, ag.checkpoint_sha256)
        self.assertNotEqual(policies["w/o Risk"].agent.checkpoint_sha256, ag.checkpoint_sha256)
        specs, _ = _build_closed_loop_specs(folder, barrier="adaptive")
        self.assertTrue(all(sp[4] == "mean" for sp in specs if sp[3] == "tra_hgdrl"))

    def test_validation_must_exclude_test_seeds(self):
        with self.assertRaisesRegex(ValueError, "Validation seeds"):
            train_algo("tra_hgdrl", self.cfg, episodes=1, val_seeds=(1001,))
