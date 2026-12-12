"""Frozen V2 reward policy plus a separate, nonnegative RT cost distribution."""
import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from handover.evaluate import load_drl_agent
from handover.graph import build_cell_graph_obs_batch, collate_cell_graphs
from handover.hgat_qrdqn import compute_approx_cvar, quantile_huber_loss

MODES = {"B": "neutral", "C": "mean cost", "D": "upper CVaR",
         "E": "excess CVaR", "F": "traffic-weighted excess CVaR"}


def compute_upper_cvar(quantiles, tail=0.20):
    """Mean of the highest tail fraction, including fractional boundary mass."""
    if not 0 < tail <= 1:
        raise ValueError("tail must lie in (0, 1]")
    alpha = quantiles.new_full((quantiles.shape[0],), float(tail))
    return -compute_approx_cvar(-quantiles, alpha)


def risk_adjusted_score(reward, cost, batch, mode, weight, tail):
    if mode not in (*MODES, "G", "H") or not math.isfinite(weight) or weight < 0:
        raise ValueError("Unknown risk control or invalid lambda")
    if mode == "B" or weight == 0:
        return reward
    mean = cost.mean(dim=-1)
    if mode == "C":
        penalty = mean
    else:
        penalty = compute_upper_cvar(cost, tail)
        if mode in ("E", "F"):
            penalty = (penalty - mean).clamp_min(0.0)
        if mode in ("F", "G", "H"):
            # Causal scalars from the decision snapshot, never the step's outcome.
            urgency = (batch["rt_frac"] + batch["rt_urg"] + batch["rt_drop"]).clamp(0, 1)
            if mode == "H":
                urgency = torch.maximum(urgency, batch["gap"].clamp(0, 1))
            penalty = penalty * urgency[:, None]
    # No learned risk estimate for cells with no offered RT traffic.
    active = (batch["rt_frac"] > 0) & (batch["x_cell"][:, 0, 0] > 0)
    return reward - weight * penalty * active[:, None]


def beam_features(out, observations, history, users):
    """Cell history + previous satellite averages + known flag, mapped by global ID."""
    ids = out.snap.active_sat_ids
    loc = np.array([[o.cur_sat_local, *o.cand_local_sats] for o in observations], dtype=int)
    result = np.zeros((*loc.shape, 7), np.float32)
    result[:, :, :3] = history[[o.cell_id for o in observations], None, :]
    # The local index may change after handover or a satellite leaving view.
    # Include only previously associated, populated cells. Zero is a valid observation.
    if len(ids):
        membership = (ids[:, None] == out.cell_sat_id[None, :]) & (users[None, :] > 0)
        n = membership.sum(axis=1)
        stats = np.column_stack(((membership @ history) / np.maximum(n[:, None], 1), n > 0))
        result[:, :, 3:][loc >= 0] = stats[loc[loc >= 0]]
    result[:, :, [1, 4]] = np.minimum(result[:, :, [1, 4]], 3.)
    return torch.from_numpy(result)


class FrozenRTAgent:
    """Adapter for CoordinatedValuePolicy. Only c_head owns trainable parameters."""
    name = "TRA-RT"
    traffic_aware = True

    def __init__(self, cfg, ckpt_dir, mode="B", weight=0.0, tail=0.2, feedback=False):
        base, _ = load_drl_agent(str(ckpt_dir), cfg, "wo_risk", twin_eval_mode="mean")
        if base is None:
            raise FileNotFoundError(Path(ckpt_dir) / "wo_risk.pt")
        if not (base.distributional and base.twin and base.use_hgat and not base.use_cvar):
            raise ValueError("Expected the twin, risk-neutral HGAT QR-DQN checkpoint")
        self.base = base
        self.cfg = cfg
        self.mode, self.weight, self.tail = mode, weight, tail
        self.epsilon = 0.0
        self.net = base.net.eval().requires_grad_(False)
        self.feedback = feedback
        if mode == "H" and not feedback:
            raise ValueError("H requires beam history")
        self.feature_dim = self.net.q_head_1[0].in_features + (7 if feedback else 0)
        h = cfg.hgat_hidden_dim
        self.c_head = nn.Sequential(
            nn.Linear(self.feature_dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, cfg.num_quantiles), nn.Softplus(),
        )
        nn.init.constant_(self.c_head[-2].bias, -1.0)
        self.reset()

    def reset(self):
        self.base.reset()
        self.last = None

    @torch.no_grad()
    def score_triggered_cells(self, out, env):
        cells = np.flatnonzero(out.trigger.i_trig > 0)
        self.last = None
        if not len(cells):
            return cells, [], np.empty((0, self.cfg.C_MAX + 1), np.float32)
        observations = build_cell_graph_obs_batch(
            cells, out, env, traffic_aware=True, use_trend_feats=self.base.use_trend_feats
        )
        batch = self.base._to_tensors(collate_cell_graphs(observations))
        features, h_self = self.net._encode_actions(batch)
        q1, q2 = self.net.reward_quantiles(features, h_self, batch["action_mask"])
        reward = self.base._action_scores(q1, q2, batch["rt_frac"], batch["rt_urg"], eval_mode=True)
        if self.feedback:
            extra = beam_features(out, observations, env.service.previous_beams,
                                  env.traffic.cell_user_counts)
            batch["gap"] = extra[:, 0, 1]
            features = torch.cat((features, extra), dim=-1)
        cost = self.c_head(features)
        adjusted = risk_adjusted_score(reward, cost, batch, self.mode, self.weight, self.tail)
        invalid = batch["action_mask"] < 0.5
        raw = reward.masked_fill(invalid, -1e9).numpy()
        scores = adjusted.masked_fill(invalid, -1e9).numpy()
        self.last = (cells, features.numpy(), cost.numpy(), raw, scores)
        return cells, observations, scores

    def save(self, path, protocol, epoch):
        # A sidecar must never replace a V2 network or silently attach to different weights.
        payload = dict(format="rt-cost-v1", base_sha256=self.base.checkpoint_sha256,
                       epoch=epoch, protocol=protocol, c_head=self.c_head.state_dict())
        path = Path(path)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != "rt-cost-v1" or ckpt.get("base_sha256") != self.base.checkpoint_sha256:
            raise ValueError("Risk checkpoint does not match wo_risk.pt")
        if ckpt["protocol"]["gamma"] != self.cfg.gamma:
            raise ValueError("Cost and environment discount factors differ")
        self.c_head.load_state_dict(ckpt["c_head"])
        self.c_head.eval()
        return ckpt


class CostLearner:
    """Distributional SARSA using the next *executed* feature after coordinated matching."""

    def __init__(self, agent, lr=3e-4, tau=0.01):
        self.head = agent.c_head
        self.target = copy.deepcopy(self.head).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=lr)
        self.tau = tau

    def update(self, sample):
        x, next_x, cost, discount = map(torch.from_numpy, sample)
        with torch.no_grad():
            target = cost[:, None] + discount[:, None] * self.target(next_x)
        pred = self.head(x)
        # Smaller Huber transition than the mixed-reward critic for unit-scale RT ratios.
        loss = quantile_huber_loss(pred, target, kappa=0.05, reduction_mode="sum_pred") / 0.05
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.head.parameters(), 5.0, error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            for target_param, param in zip(self.target.parameters(), self.head.parameters()):
                target_param.lerp_(param, self.tau)
        return float(loss.detach())
