# -*- coding: utf-8 -*-
"""Phase 9 unit & smoke tests for Suite 6 2 ms MAPPO closed-loop fine-tuning & evaluation."""

import json
import os
import tempfile
import unittest
import numpy as np

from handover.config import HandoverConfig
from handover.coordination import CoordinatedValuePolicy
from handover.dynamic_env import DynamicLEOHandoverEnv
from handover.mappo_ho import train_mappo_ho
from handover.plot_results import (
    plot_fig6_closed_loop,
    plot_fig6c_cl_ft_convergence,
    write_markdown_summary,
)
from handover.replay_buffer import StratifiedSMDPReplayBuffer
from handover.run_paper_experiments import _load_drl_agent, run_suite_closed_loop
from handover.train import build_agent, train_algo


class TestPhase9ClosedLoopFineTuning(unittest.TestCase):
    def test_post_warmup_metrics_normal_and_short_episode(self):
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=15, num_users=160, input_rate_mbps=28.0)
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate", warmup_exclude_s=10)
        out = env.reset(seed=501, duration_s=15)
        while not out.done:
            out = env.step(np.full(cfg.M, -1, dtype=np.int32))
        summ = env.get_episode_summary()
        for k in [
            "post_warmup_handovers",
            "post_warmup_ping_pong_rate",
            "post_warmup_outage_rate",
            "post_warmup_rt_drop_rate",
            "post_warmup_rt_drop_cell_p95",
            "post_warmup_rt_drop_cell_cvar05",
            "post_warmup_rt_delivered_delay_ms",
            "post_warmup_effective_tput_mbps",
            "post_warmup_load_variance",
            "post_warmup_jain_fairness",
        ]:
            self.assertIn(k, summ)
            self.assertTrue(np.isfinite(summ[k]), f"{k} not finite: {summ[k]}")
        self.assertLessEqual(summ["post_warmup_handovers"], summ["total_handovers"])

        # Short episode <= warmup_exclude_s falls back cleanly without division errors
        out_short = env.reset(seed=502, duration_s=5)
        while not out_short.done:
            out_short = env.step(np.full(cfg.M, -1, dtype=np.int32))
        summ_short = env.get_episode_summary()
        self.assertAlmostEqual(summ_short["post_warmup_rt_drop_rate"], summ_short["rt_drop_rate"], places=9)

    def test_seed_isolation_guard(self):
        cfg = HandoverConfig(constellation_name="tight_45n", num_users=120, input_rate_mbps=28.0)
        with tempfile.TemporaryDirectory() as tmp:
            # seed=10, ep=1 -> 1001 collides with RESERVED_TEST_SEEDS
            with self.assertRaises(ValueError):
                train_algo("tra_hgdrl", cfg, episodes=2, seed=10, train_seed_offset=0, save_dir=tmp, verbose=False)
            with self.assertRaises(ValueError):
                train_mappo_ho(cfg, episodes=2, seed=10, train_seed_offset=0, save_dir=tmp, verbose=False)
            # Colliding with val_seeds
            with self.assertRaises(ValueError):
                train_algo(
                    "tra_hgdrl", cfg, episodes=2, seed=90, train_seed_offset=0, val_seeds=(9001,), save_dir=tmp, verbose=False
                )

    def test_coordinated_exploration_respects_masks_and_capacity(self):
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=15, num_users=160, input_rate_mbps=28.0)
        agent, _ = build_agent("tra_hgdrl", cfg, twin=True, dueling=True, num_heads=4, use_trend_feats=True)
        agent.epsilon = 0.5
        pol = CoordinatedValuePolicy(agent, name="TRA-HGDRL")
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
        rng = np.random.default_rng(123)
        out = env.reset(seed=777, duration_s=15)
        n_decisions = 0
        while not out.done:
            prop, fb, decisions = pol.select_actions_with_obs(out, env, rng=rng)
            for _m, (obs_m, act_m) in decisions.items():
                self.assertGreater(obs_m.action_mask[act_m], 0.5)
                n_decisions += 1
            out = env.step(prop, fallback_rankings=fb, atomic_batch=True)
            self.assertTrue(np.all(out.Z.sum(axis=1) <= cfg.J))
        self.assertGreater(n_decisions, 0)

    def test_ood_overload_barrier_exact_activation_and_traffic_blind_guard(self):
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=15, num_users=160, input_rate_mbps=28.0)
        ag_full, _ = build_agent("tra_hgdrl", cfg, twin=True, dueling=True, num_heads=4, use_trend_feats=True)
        pol_bar = CoordinatedValuePolicy(ag_full, name="bar", ood_thresh=2.5, ood_d_weight=1.5, ood_rho_weight=0.75)
        pol_zero = CoordinatedValuePolicy(ag_full, name="zero", ood_thresh=2.5, ood_d_weight=0.0, ood_rho_weight=0.0)

        # Satellite sink-arc barrier: strictly zero <= 2.5, linear above 2.5
        sat_fn = pol_bar._build_sat_cost_fn()
        self.assertIsNotNone(sat_fn)
        self.assertEqual(sat_fn(0, 5, 1, 2.5), 0.0)
        self.assertEqual(sat_fn(0, 5, 1, 1.0), 0.0)
        self.assertAlmostEqual(sat_fn(0, 5, 1, 8.0), 0.75 * (8.0 - 2.5), places=6)

        # Edge-utility barrier: identical <= 2.5, exact -1.5*(d - 2.5) above 2.5
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
        out = env.reset(seed=808, duration_s=15)
        trig_cells, obs_list, masked_scores = ag_full.score_triggered_cells(out, env)
        if len(trig_cells) == 0:
            out.trigger.i_trig[0] = 1
            trig_cells, obs_list, masked_scores = ag_full.score_triggered_cells(out, env)

        # Force all d_nm <= 2.5 -> utilities must be bit-for-bit identical
        out_id = out
        out_id.d_nm = np.minimum(out.d_nm, 2.0)
        u_bar_id = pol_bar._build_edge_utilities(out_id, env, trig_cells, obs_list, masked_scores, rng=None)
        u_zero_id = pol_zero._build_edge_utilities(out_id, env, trig_cells, obs_list, masked_scores, rng=None)
        m0 = int(trig_cells[0])
        for n in u_zero_id[m0]:
            self.assertAlmostEqual(u_bar_id[m0][n], u_zero_id[m0][n], places=6)

        # Spike one link to d_nm = 10.0 -> exact -1.5 * 7.5 = -11.25 difference
        n0 = next(iter(u_zero_id[m0].keys()))
        out_ood = out
        out_ood.d_nm = out_id.d_nm.copy()
        out_ood.d_nm[n0, m0] = 10.0
        u_bar_ood = pol_bar._build_edge_utilities(out_ood, env, trig_cells, obs_list, masked_scores, rng=None)
        self.assertAlmostEqual(u_bar_ood[m0][n0], u_zero_id[m0][n0] - 1.5 * (10.0 - 2.5), places=6)

        # Traffic-blind ablation (w/o Traffic) must automatically disable OOD load barriers
        ag_notraf, _ = build_agent("wo_traffic", cfg, twin=True, dueling=True, num_heads=4, use_trend_feats=True)
        pol_notraf = CoordinatedValuePolicy(ag_notraf, name="w/o Traffic")
        self.assertFalse(pol_notraf._use_ood_barrier())
        self.assertIsNone(pol_notraf._build_sat_cost_fn())

    def test_closed_loop_ft_smoke_tra_hgdrl_mappo_ho_and_plots(self):
        base_ckpt_dir = "handover/checkpoints_paper"
        tra_init = os.path.join(base_ckpt_dir, "tra_hgdrl.pt")
        mappo_init = os.path.join(base_ckpt_dir, "mappo_ho.pt")
        if not (os.path.exists(tra_init) and os.path.exists(mappo_init)):
            self.skipTest("Pretrained checkpoints_paper not available")

        cfg = HandoverConfig(constellation_name="tight_45n", num_users=160, input_rate_mbps=28.0)
        with tempfile.TemporaryDirectory() as tmp:
            ft_dir = os.path.join(tmp, "ft_ckpts")
            res_dir = os.path.join(tmp, "results")
            fig_dir = os.path.join(res_dir, "figures")

            # 1. Closed-loop fine-tuning smoke test for TRA-HGDRL (real mappo_local + 30% surrogate mix + coord_train)
            res_tra = train_algo(
                algo_key="tra_hgdrl",
                cfg=cfg,
                episodes=1,
                train_duration_s=2,
                val_duration_s=2,
                updates_per_ep=2,
                save_dir=ft_dir,
                seed=42,
                coord_val=True,
                coord_train=True,
                eps_start=0.12,
                eps_end=0.02,
                buffer_capacity=4000,
                val_every=1,
                val_seeds=(9001,),
                service_mode="mappo_local",
                init_ckpt=tra_init,
                train_seed_offset=20000,
                surrogate_mix_frac=0.30,
                verbose=False,
            )
            self.assertTrue(os.path.exists(res_tra["ckpt_path"]))
            # ep=0 zero-shot anchor + ep=1 FT step
            self.assertEqual([r["episode"] for r in res_tra["history"]], [0, 1])
            ag_reload, _ = _load_drl_agent(ft_dir, cfg, "tra_hgdrl", twin_eval_mode="mean")
            self.assertIsNotNone(ag_reload)
            self.assertEqual(ag_reload.num_heads, 4)
            self.assertTrue(ag_reload.dueling)
            self.assertTrue(ag_reload.use_trend_feats)

            # 2. Closed-loop fine-tuning smoke test for MAPPO-HO
            res_mappo = train_mappo_ho(
                cfg=cfg,
                episodes=1,
                train_duration_s=2,
                val_duration_s=2,
                ppo_epochs=1,
                lr_actor=6.75e-5,
                lr_critic=1.125e-4,
                val_every=1,
                val_seeds=(9001,),
                save_dir=ft_dir,
                seed=46,
                service_mode="mappo_local",
                init_ckpt=mappo_init,
                train_seed_offset=20000,
                surrogate_mix_frac=0.30,
                verbose=False,
            )
            self.assertTrue(os.path.exists(res_mappo["ckpt_path"]))
            self.assertEqual([r["episode"] for r in res_mappo["history"]], [0, 1])

            # 3. Suite 6 upgraded runner + plot_fig6 + fig6b + fig6c + PAPER_SUMMARY 6a/6b
            # Copy only tra_hgdrl + mappo_ho into a mini zero-shot dir so smoke test finishes fast
            zs_dir = os.path.join(tmp, "zs_ckpts")
            os.makedirs(zs_dir, exist_ok=True)
            os.symlink(os.path.abspath(tra_init), os.path.join(zs_dir, "tra_hgdrl.pt"))
            os.symlink(os.path.abspath(mappo_init), os.path.join(zs_dir, "mappo_ho.pt"))

            run_suite_closed_loop(
                ckpt_dir=zs_dir,
                out_dir=res_dir,
                overwrite=True,
                ft_ckpt_dir=ft_dir,
                service_mode="mappo_local",
                duration_s=2,
                seeds=[1001],
                workers=2,
                threads=1,
            )
            s6_json = os.path.join(res_dir, "suite6_mappo_closed_loop.json")
            self.assertTrue(os.path.exists(s6_json))
            with open(s6_json) as f:
                d6 = json.load(f)
            self.assertIn("TRA-HGDRL", d6["results"])
            self.assertIn("TRA-HGDRL (CL-FT)", d6["results"])
            self.assertIn("MAPPO-HO (CL-FT)", d6["results"])
            self.assertIn("post_warmup_rt_drop_rate", d6["results"]["TRA-HGDRL (CL-FT)"]["mean"])

            plot_fig6_closed_loop(res_dir, fig_dir)
            plot_fig6c_cl_ft_convergence(ft_dir, fig_dir)
            write_markdown_summary(res_dir, None, None, None, None, None, d6)
            for fname in [
                "fig6_mappo_closed_loop.png",
                "fig6b_closed_loop_adaptation.png",
                "fig6c_cl_ft_convergence.png",
            ]:
                self.assertTrue(os.path.exists(os.path.join(fig_dir, fname)), f"Missing {fname}")
            with open(os.path.join(res_dir, "PAPER_SUMMARY.md")) as f:
                md_text = f.read()
            self.assertIn("6a.", md_text)
            self.assertIn("6b.", md_text)
            self.assertIn("TRA-HGDRL (CL-FT)", md_text)


if __name__ == "__main__":
    unittest.main()
