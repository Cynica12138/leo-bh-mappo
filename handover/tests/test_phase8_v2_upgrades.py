# -*- coding: utf-8 -*-
"""Phase 8 tests: V2 multi-head EdgeGAT, trend features, coordinated validation, V1/V2 ckpt compat, and Fig 7."""

import os
import tempfile
import unittest
import numpy as np
import torch

from handover.config import HandoverConfig
from handover.dynamic_env import DynamicLEOHandoverEnv
from handover.graph import (
    CELL_FEAT_DIM,
    CELL_FEAT_TREND_DIM,
    COV_EDGE_DIM,
    COV_EDGE_TREND_DIM,
    build_cell_graph_obs_batch,
    collate_cell_graphs,
)
from handover.hgat_qrdqn import TRAHGDRLNet
from handover.plot_results import plot_fig7_quantile_cvar_mechanism
from handover.train import build_agent, evaluate_agent, train_algo


class Phase8V2UpgradeTests(unittest.TestCase):
    def test_v2_multihead_dueling_trend_permutation_equivariance(self):
        """4-head BipartiteEdgeGAT + Masked Dueling + trend features must be strictly permutation-equivariant."""
        torch.manual_seed(7)
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=20, num_users=200, input_rate_mbps=28.0)
        env = DynamicLEOHandoverEnv(cfg, service_mode="surrogate")
        out = env.reset(seed=101, duration_s=20)
        out = env.step(np.full(cfg.M, -1, dtype=np.int32))

        obs_v1 = build_cell_graph_obs_batch([0, 1], out, env, traffic_aware=True, use_trend_feats=False)
        obs_v2 = build_cell_graph_obs_batch([0, 1], out, env, traffic_aware=True, use_trend_feats=True)
        self.assertEqual(obs_v1[0].x_cell.shape[-1], CELL_FEAT_DIM)
        self.assertEqual(obs_v1[0].e_cov.shape[-1], COV_EDGE_DIM)
        self.assertEqual(obs_v2[0].x_cell.shape[-1], CELL_FEAT_TREND_DIM)
        self.assertEqual(obs_v2[0].e_cov.shape[-1], COV_EDGE_TREND_DIM)

        # Force cell 0 to look triggered with multiple valid candidates for equivariance check
        obs_a = obs_v2[0].copy()
        valid_c = np.flatnonzero(obs_a.sat_mask > 0.5)
        self.assertGreaterEqual(len(valid_c), 2)
        obs_a.action_mask[:] = 0.0
        obs_a.action_mask[0] = 1.0
        obs_a.action_mask[1 + valid_c] = 1.0

        # Permute candidate satellite slots
        perm = np.arange(cfg.C_MAX)
        perm[: len(valid_c)] = perm[: len(valid_c)][::-1]
        inv_perm = np.argsort(perm)

        obs_b = obs_a.copy()
        obs_b.cand_local_sats = obs_a.cand_local_sats[perm]
        obs_b.x_sat = obs_a.x_sat[perm]
        obs_b.sat_mask = obs_a.sat_mask[perm]
        obs_b.e_cov = obs_a.e_cov[perm]
        obs_b.m_cov = obs_a.m_cov[perm]
        obs_b.e_serv = obs_a.e_serv[perm]
        obs_b.m_serv = obs_a.m_serv[perm]
        obs_b.action_mask[1:] = obs_a.action_mask[1:][perm]
        if obs_a.cur_sat_cand_pos >= 0:
            obs_b.cur_sat_cand_pos = int(inv_perm[obs_a.cur_sat_cand_pos])

        net = TRAHGDRLNet(
            hidden_dim=64,
            num_layers=2,
            num_quantiles=32,
            use_hgat=True,
            distributional=True,
            twin=True,
            dueling=True,
            num_heads=4,
            use_trend_feats=True,
        )
        net.eval()
        t_a = {k: torch.from_numpy(v) for k, v in collate_cell_graphs([obs_a]).items()}
        t_b = {k: torch.from_numpy(v) for k, v in collate_cell_graphs([obs_b]).items()}
        with torch.no_grad():
            q1_a, q2_a = net(t_a)
            q1_b, q2_b = net(t_b)

        # Stay quantiles must match identically; candidate quantiles must permute identically
        self.assertTrue(torch.allclose(q1_a[:, 0, :], q1_b[:, 0, :], atol=1e-5))
        self.assertTrue(torch.allclose(q1_a[:, 1:, :][:, perm, :], q1_b[:, 1:, :], atol=1e-5))
        self.assertTrue(torch.allclose(q2_a[:, 1:, :][:, perm, :], q2_b[:, 1:, :], atol=1e-5))

    def test_v1_backward_compat_and_v2_roundtrip_plus_fig7(self):
        """Existing V1 checkpoints must still load cleanly while V2 checkpoints round-trip & plot Fig 7."""
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=30, num_users=200, input_rate_mbps=28.0)

        # 1. Verify backward compatibility with existing V1 600-ep checkpoint
        v1_ckpt = "handover/checkpoints_paper/tra_hgdrl.pt"
        if os.path.exists(v1_ckpt):
            meta1 = torch.load(v1_ckpt, map_location="cpu", weights_only=False)
            ag1, _ = build_agent(
                "tra_hgdrl",
                cfg,
                twin=bool(meta1.get("twin", True)),
                dueling=bool(meta1.get("dueling", False)),
                num_heads=int(meta1.get("num_heads", 1)),
                use_trend_feats=bool(meta1.get("use_trend_feats", False)),
            )
            ag1.load(v1_ckpt)

        # 2. Verify V2 smoke train (with coord_val=True) + reload + Fig 7 generation
        with tempfile.TemporaryDirectory() as tmp:
            train_algo(
                algo_key="tra_hgdrl",
                cfg=cfg,
                episodes=1,
                train_duration_s=20,
                val_duration_s=20,
                updates_per_ep=2,
                save_dir=tmp,
                seed=7,
                twin=True,
                dueling=True,
                num_heads=4,
                use_trend_feats=True,
                coord_val=True,
                val_seeds=(9001,),
                verbose=False,
            )
            ckpt_v2 = os.path.join(tmp, "tra_hgdrl.pt")
            meta2 = torch.load(ckpt_v2, map_location="cpu", weights_only=False)
            self.assertEqual(meta2["num_heads"], 4)
            self.assertTrue(meta2["dueling"])
            self.assertTrue(meta2["use_trend_feats"])

            ag2, sp2 = build_agent(
                "tra_hgdrl",
                cfg,
                twin=meta2["twin"],
                dueling=meta2["dueling"],
                num_heads=meta2["num_heads"],
                use_trend_feats=meta2["use_trend_feats"],
            )
            ag2.load(ckpt_v2)
            ret_c, m_c = evaluate_agent(ag2, cfg, sp2, seeds=(9001,), duration_s=15, coord_eval=True)
            self.assertTrue(np.isfinite(ret_c))
            self.assertGreaterEqual(m_c["effective_tput_mbps"], 0.0)

            plot_fig7_quantile_cvar_mechanism(tmp, tmp)
            self.assertTrue(os.path.exists(os.path.join(tmp, "fig7_quantile_cvar_mechanism.png")))


if __name__ == "__main__":
    unittest.main()
