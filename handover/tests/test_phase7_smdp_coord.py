# -*- coding: utf-8 -*-
"""Phase 7 verification: event-to-event SMDP action mask, atomic batch swap, unified Q-matcher, Dueling equivariance."""

import unittest
import numpy as np
import torch

from handover.config import HandoverConfig
from handover.dynamic_env import DynamicLEOHandoverEnv
from handover.graph import build_cell_graph_obs, build_cell_graph_obs_batch, collate_cell_graphs, smooth_load_norm
from handover.replay_buffer import SMDPTracker
from handover.hgat_qrdqn import TRAHGDRLNet, DRLHandoverAgent
from handover.coordination import (
    compute_step_outage_lower_bound,
    CoordinatedValuePolicy,
    MCMFAtomicPolicy,
)


class Phase7SMDPCoordTests(unittest.TestCase):
    def test_nontriggered_action_mask_is_stay_only(self):
        """Online execution forces Stay when i_trig == 0; graph action_mask must strictly allow Stay only."""
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=30)
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
        out = env.reset(seed=1001, duration_s=30)
        untrig = np.flatnonzero(out.trigger.i_trig == 0)
        self.assertGreater(len(untrig), 0)
        obs_list = build_cell_graph_obs_batch(untrig[:10], out, env, traffic_aware=True)
        for obs in obs_list:
            self.assertEqual(float(obs.action_mask[0]), 1.0)
            self.assertEqual(float(obs.action_mask[1:].sum()), 0.0)

    def test_event_to_event_smdp_finalizes_only_on_real_triggers(self):
        """Event-to-event SMDPTracker (max_step=None, finalize_on_done=False) never finalizes on non-triggered steps."""
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=40)
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
        out = env.reset(seed=1001, duration_s=40)
        tracker = SMDPTracker(cfg.M, gamma=cfg.gamma, max_step=None, finalize_on_done=False)

        n_transitions = 0
        while not out.done:
            trig_cells = np.flatnonzero(out.trigger.i_trig > 0)
            if len(trig_cells) > 0:
                obs_list = build_cell_graph_obs_batch(trig_cells, out, env)
                for m, obs_m in zip(trig_cells, obs_list):
                    tracker.record_decision(int(m), obs_m, action=0)
            out = env.step(np.full(cfg.M, -1, dtype=np.int32))
            tracker.accumulate_step_rewards(np.zeros(cfg.M, dtype=np.float32))
            ready = tracker.pop_ready_cells(out.trigger.i_trig, out.done)
            if ready:
                self.assertFalse(out.done)
                for m in ready:
                    self.assertEqual(int(out.trigger.i_trig[m]), 1)
                next_obs = build_cell_graph_obs_batch(ready, out, env)
                for m, n_obs in zip(ready, next_obs):
                    tr = tracker.finalize(m, n_obs, out.done)
                    if tr is not None:
                        n_transitions += 1
        self.assertGreater(n_transitions, 50)

    def test_atomic_batch_allows_full_load_swap_and_matches_lower_bound(self):
        """Atomic batch admission commits feasible 14<->14 swaps while sequential Make-Before-Break rejects them."""
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=20, J=2, M=4)
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
        # Construct minimal synthetic 2-sat, 4-cell full-load swap scenario (both sats at J=2)
        from handover.geometry import TopologySnapshot

        snap = TopologySnapshot(
            t=1,
            active_sat_ids=np.array([10, 20], dtype=np.int32),
            sat_pos_ecef=np.zeros((2, 3), dtype=np.float64),
            sat_vel_ecef=np.zeros((2, 3), dtype=np.float64),
            elev_rad=np.full((2, 4), 1.0, dtype=np.float32),
            elev_rate_rad=np.zeros((2, 4), dtype=np.float32),
            slant_dist_m=np.full((2, 4), 600e3, dtype=np.float32),
            V_geo=np.ones((2, 4), dtype=np.int32),
            rvt_s=np.full((2, 4), 100.0, dtype=np.float32),
            cand_sats_per_cell=np.zeros((4, cfg.C_MAX), dtype=np.int32),
        )
        # Previously: cells 0,1 on sat 0 (sid 10); cells 2,3 on sat 1 (sid 20) -> both at J=2!
        prev_sids = np.array([10, 10, 20, 20], dtype=np.int32)
        # Swap cell 0 -> sat 1 and cell 2 -> sat 0 (both sats remain exact J=2!)
        prop = np.array([1, -1, 0, -1], dtype=np.int32)
        is_mand = np.array([False, False, False, False])
        rt_urg = np.zeros(4, dtype=np.float64)
        d_nm = np.full((2, 4), 0.2, dtype=np.float64)

        res_seq = env.admission.admit(snap, prev_sids, prop, is_mand, rt_urg, d_nm, atomic_batch=False)
        res_atom = env.admission.admit(snap, prev_sids, prop, is_mand, rt_urg, d_nm, atomic_batch=True)
        # Sequential Make-Before-Break rejects both because both sats are full at J=2
        self.assertEqual(int(res_seq.handover_flags.sum()), 0)
        self.assertEqual(res_seq.rejected_proactive, 2)
        # Atomic batch validates & commits the feasible 2-cycle swap cleanly!
        self.assertEqual(int(res_atom.handover_flags.sum()), 2)
        self.assertEqual(int(res_atom.new_cell_sat_id[0]), 20)
        self.assertEqual(int(res_atom.new_cell_sat_id[2]), 10)
        self.assertTrue(np.all(res_atom.Z_new.sum(axis=1) <= 2))

    def test_coordinated_value_policy_and_tail_metrics(self):
        """CoordinatedValuePolicy & MCMFAtomicPolicy run cleanly, stay >= lower bound, and report valid tail metrics."""
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=60, num_users=200, input_rate_mbps=28.0)
        agent = DRLHandoverAgent(cfg=cfg, name="TRA-HGDRL", use_hgat=True, distributional=True, use_cvar=True, twin=True)
        for pol in [MCMFAtomicPolicy(), CoordinatedValuePolicy(agent)]:
            env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
            pol.reset()
            out = env.reset(seed=1001, duration_s=60)
            lb_sum = 0
            while not out.done:
                lb_sum += compute_step_outage_lower_bound(out, env)
                prop, fb = pol.select_actions(out, env)
                out = env.step(prop, fallback_rankings=fb, atomic_batch=pol.use_atomic_batch)
            s = env.get_episode_summary()
            self.assertGreaterEqual(int(round(s["total_outage_cell_steps"])), lb_sum)
            self.assertGreaterEqual(s["rt_drop_cell_cvar05"], s["rt_drop_cell_p95"] - 1e-6)
            self.assertGreater(s["rt_drop_step_cvar10"], 0.0)

    def test_masked_dueling_permutation_equivariance(self):
        """Masked Dueling TRAHGDRLNet must preserve strict candidate satellite permutation equivariance."""
        torch.manual_seed(0)
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=20)
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
        out = env.reset(seed=11, t0_sec=100.0)
        trig_cells = np.flatnonzero(out.trigger.i_trig > 0)
        cell_id = int(trig_cells[0]) if len(trig_cells) > 0 else 0
        obs = build_cell_graph_obs(cell_id, out, env, traffic_aware=True)

        net = TRAHGDRLNet(hidden_dim=32, num_layers=2, num_quantiles=16, use_hgat=True, distributional=True, twin=True, dueling=True)
        net.eval()

        b1 = {k: torch.from_numpy(v) for k, v in collate_cell_graphs([obs]).items()}
        with torch.no_grad():
            q1, q2 = net(b1)

        perm = np.array([4, 1, 5, 0, 3, 2], dtype=np.int64)
        inv_perm = np.argsort(perm)
        obs_p = obs.copy()
        obs_p.cand_local_sats = obs.cand_local_sats[perm]
        obs_p.x_sat = obs.x_sat[perm]
        obs_p.sat_mask = obs.sat_mask[perm]
        obs_p.e_cov = obs.e_cov[perm]
        obs_p.m_cov = obs.m_cov[perm]
        obs_p.e_serv = obs.e_serv[perm]
        obs_p.m_serv = obs.m_serv[perm]
        obs_p.action_mask = np.concatenate([[obs.action_mask[0]], obs.action_mask[1:][perm]])
        obs_p.cur_sat_cand_pos = int(inv_perm[obs.cur_sat_cand_pos]) if obs.cur_sat_cand_pos >= 0 else -1

        b2 = {k: torch.from_numpy(v) for k, v in collate_cell_graphs([obs_p]).items()}
        with torch.no_grad():
            q1_p, q2_p = net(b2)

        torch.testing.assert_close(q1_p[:, 0, :], q1[:, 0, :], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(q1_p[:, 1:, :], q1[:, 1:, :][:, perm, :], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(q2_p[:, 0, :], q2[:, 0, :], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(q2_p[:, 1:, :], q2[:, 1:, :][:, perm, :], atol=1e-5, rtol=1e-5)

    def test_smooth_load_norm_continuity_and_monotonicity(self):
        """smooth_load_norm must match x/2.5 on [0, 2.5], remain C^1 continuous at 2.5, and increase strictly."""
        xs_low = np.array([0.0, 0.5, 1.25, 2.5], dtype=np.float64)
        np.testing.assert_allclose(smooth_load_norm(xs_low), xs_low / 2.5, rtol=1e-6, atol=1e-6)
        # C^1 check around 2.5 (slope = 0.4 on both sides)
        eps = 1e-3
        s_left = (float(smooth_load_norm(np.array([2.5]))[0]) - float(smooth_load_norm(np.array([2.5 - eps]))[0])) / eps
        s_right = (float(smooth_load_norm(np.array([2.5 + eps]))[0]) - float(smooth_load_norm(np.array([2.5]))[0])) / eps
        self.assertAlmostEqual(s_left, 0.4, places=2)
        self.assertAlmostEqual(s_right, 0.4, places=2)
        # Strict monotonicity in extreme overload range [2.5, 1000]
        xs_high = np.array([2.5, 5.0, 15.0, 50.0, 200.0, 1000.0], dtype=np.float64)
        ys_high = smooth_load_norm(xs_high)
        self.assertTrue(np.all(np.diff(ys_high) > 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
