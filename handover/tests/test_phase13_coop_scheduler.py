"""Verify the actual frozen actor, cache isolation and Suite 6 scheduler provenance."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from handover.config import HandoverConfig, paper_results_dir
from handover.dynamic_env import DynamicLEOHandoverEnv
from handover.eval_cache import file_digest
from handover.plot_results import scheduler_title
from handover.run_paper_experiments import run_suite_closed_loop


class SchedulerTests(unittest.TestCase):
    def test_real_cooperative_power_path(self):
        torch.set_num_threads(1)
        cfg = HandoverConfig(episode_duration_s=1)
        env = DynamicLEOHandoverEnv(cfg, service_mode="mappo_coop")
        actor = env.service.policy.actor
        sizes = []

        def observe(module, inputs, output):
            nodes, mask, coupling = inputs
            sizes.append((nodes.shape[-1], coupling.shape, mask.numel()))

        handle = actor.coop_gnn.register_forward_hook(observe)
        try:
            env.reset(seed=1001, duration_s=1)  # one full warmup macro step
        finally:
            handle.remove()
        self.assertEqual(len(sizes), 500)
        self.assertTrue(all(dim == 11 and shape == (count, count) for dim, shape, count in sizes))
        with self.assertRaisesRegex(ValueError, "does not match"):
            DynamicLEOHandoverEnv(cfg, service_mode="mappo_coop", ckpt_path=cfg.mappo_local_ckpt)

    def test_scheduler_switch_and_cached_rows(self):
        cfg = HandoverConfig()
        spec = ("MCMF-HO", "trad", "", "MCMF-HO", "min", None, False, True, "original")
        metrics = dict(total_handovers=1., ping_pong_rate=0., outage_rate=0., rt_drop_rate=.1,
                       effective_tput_mbps=20., load_variance=1., jain_fairness=.95)

        def fake_run(*args, **kwargs):
            return dict(seeds=kwargs["seeds"], cases=[metrics], mean=metrics, ci95={"rt_drop_rate": 0.})

        self.assertNotEqual(paper_results_dir(), paper_results_dir("mappo_local"))
        self.assertEqual(scheduler_title({}), "MAPPO-APG-Local")
        with tempfile.TemporaryDirectory() as out, patch(
                "handover.run_paper_experiments._build_closed_loop_specs",
                return_value=([spec], ["MCMF-HO"])), patch(
                "handover.run_paper_experiments.run_policy_episodes", side_effect=fake_run) as runner:
            for mode, expected, count in [({}, "mappo_coop", 1), ({}, "mappo_coop", 1),
                                          ({"service_mode": "mappo_local"}, "mappo_local", 2)]:
                run_suite_closed_loop(out, out, duration_s=1, seeds=[1001], **mode)
                d = json.loads((Path(out) / "suite6_mappo_closed_loop.json").read_text())
                self.assertEqual(runner.call_count, count)
                self.assertEqual(runner.call_args.kwargs["service_mode"], expected)
                self.assertEqual(d["service_mode"], expected)
                self.assertEqual(d["scheduler"], scheduler_title(d))
                self.assertEqual(d["scheduler_sha256"], file_digest(getattr(cfg, expected + "_ckpt")))
                self.assertEqual(d["results"]["MCMF-HO"]["evaluation"]["scheduler_sha256"], d["scheduler_sha256"])
                self.assertEqual(d["micro_slots_per_s"], 500)
