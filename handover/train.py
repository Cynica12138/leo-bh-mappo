# -*- coding: utf-8 -*-
"""Two-stage training pipeline for TRA-HGDRL, MA-HGDQN, Cell-RL, and all 5 ablation variants."""

import argparse
import copy
import json
import os
import time
import numpy as np
import torch

from handover.coordination import admitted_decisions
from handover.config import HandoverConfig
from handover.dynamic_env import DynamicLEOHandoverEnv
from handover.graph import build_cell_graph_obs_batch
from handover.reward import compute_step_rewards
from handover.replay_buffer import SMDPTracker, StratifiedSMDPReplayBuffer
from handover.hgat_qrdqn import DRLHandoverAgent


ALGO_SPECS: dict[str, dict] = {
    "tra_hgdrl": dict(display="TRA-HGDRL", use_hgat=True, distributional=True, use_cvar=True, traffic_aware=True, force_only=False),
    "tra_hgdrl_dueling": dict(display="TRA-HGDRL-Duel", use_hgat=True, distributional=True, use_cvar=True, traffic_aware=True, force_only=False, dueling=True),
    "ma_hgdqn": dict(display="MA-HGDQN", use_hgat=True, distributional=False, use_cvar=False, traffic_aware=True, force_only=False),
    "cell_rl": dict(display="Cell-RL", use_hgat=False, distributional=False, use_cvar=False, traffic_aware=True, force_only=False),
    "hyst_madqn": dict(
        display="Hyst-MADQN",
        use_hgat=False,
        distributional=False,
        use_cvar=False,
        traffic_aware=True,
        force_only=False,
        hysteretic_beta=0.3,
    ),
    "wo_traffic": dict(display="w/o Traffic", use_hgat=True, distributional=True, use_cvar=False, traffic_aware=False, force_only=False),
    "wo_hgat": dict(display="w/o HGAT", use_hgat=False, distributional=True, use_cvar=True, traffic_aware=True, force_only=False),
    "wo_distrl": dict(display="w/o DistRL", use_hgat=True, distributional=False, use_cvar=False, traffic_aware=True, force_only=False),
    "wo_risk": dict(display="w/o Risk", use_hgat=True, distributional=True, use_cvar=False, traffic_aware=True, force_only=False),
    "wo_trigger": dict(display="w/o Trigger", use_hgat=True, distributional=True, use_cvar=True, traffic_aware=True, force_only=True),
}


def build_agent(
    algo_key: str,
    cfg: HandoverConfig,
    twin: bool = False,
    dueling: bool | None = None,
    num_heads: int = 1,
    use_trend_feats: bool = False,
    qr_loss_mode: str = "mean_both",
    device: str = "cpu",
) -> tuple[DRLHandoverAgent, dict]:
    if algo_key not in ALGO_SPECS:
        raise ValueError(f"Unknown algo '{algo_key}'. Available: {list(ALGO_SPECS)}")
    spec = ALGO_SPECS[algo_key]
    use_duel = spec.get("dueling", False) if dueling is None else bool(dueling)
    eff_heads = int(num_heads) if spec["use_hgat"] else 1
    agent = DRLHandoverAgent(
        cfg=cfg,
        name=spec["display"],
        use_hgat=spec["use_hgat"],
        distributional=spec["distributional"],
        use_cvar=spec["use_cvar"],
        traffic_aware=spec["traffic_aware"],
        twin=twin,
        dueling=use_duel,
        num_heads=eff_heads,
        use_trend_feats=bool(use_trend_feats),
        hysteretic_beta=spec.get("hysteretic_beta", None),
        qr_loss_mode=qr_loss_mode,
        device=device,
    )
    return agent, spec


RESERVED_TEST_SEEDS = frozenset({1001, 1002, 1003, 1004, 1005})


def evaluate_agent(
    agent: DRLHandoverAgent,
    cfg: HandoverConfig,
    spec: dict,
    seeds: tuple[int, ...] = (9001, 9002, 9003, 9004),
    duration_s: int = 300,
    coord_eval: bool = False,
    service_mode: str = "surrogate",
) -> tuple[float, dict[str, float]]:
    """Run deterministic validation episodes and return (mean_reward_sum, averaged_metrics)."""
    old_eps = agent.epsilon
    old_twin_mode = agent.twin_eval_mode
    was_training = agent.net.training
    agent.epsilon = 0.0
    agent.net.eval()
    if coord_eval:
        from handover.coordination import CoordinatedValuePolicy

        agent.twin_eval_mode = "mean"
        eval_policy = CoordinatedValuePolicy(agent, name=agent.name)
        use_atomic = True
    else:
        eval_policy = agent
        use_atomic = False

    env = DynamicLEOHandoverEnv(
        cfg,
        service_mode=service_mode,
        force_only_trigger=spec["force_only"],
        traffic_aware_trigger=spec["traffic_aware"],
    )
    tot_rews = []
    metric_list = []
    for sd in seeds:
        eval_policy.reset()
        out = env.reset(seed=sd, duration_s=duration_s)
        ep_r = 0.0
        while not out.done:
            prev_out = out
            prop, fb = eval_policy.select_actions(out, env)
            out = env.step(prop, fallback_rankings=fb, atomic_batch=use_atomic)
            r_tot, _, _ = compute_step_rewards(prev_out, out, env)
            ep_r += float(r_tot.mean())
        tot_rews.append(ep_r)
        metric_list.append(env.get_episode_summary())
    agent.epsilon = old_eps
    agent.twin_eval_mode = old_twin_mode
    if was_training:
        agent.net.train()
    avg_m = {k: float(np.mean([m[k] for m in metric_list])) for k in metric_list[0]}
    return float(np.mean(tot_rews)), avg_m


def _collect_episode_into_replay(
    agent: DRLHandoverAgent,
    rollout_policy,
    env: DynamicLEOHandoverEnv,
    tracker: SMDPTracker,
    replay: StratifiedSMDPReplayBuffer,
    spec: dict,
    ep_seed: int,
    duration_s: int,
    ep_users: int,
    ep_rate: float,
    rng: np.random.Generator,
    use_atomic: bool = False,
) -> tuple[float, dict[str, float]]:
    out = env.reset(seed=ep_seed, duration_s=duration_s, num_users=ep_users, input_rate_mbps=ep_rate)
    tracker.reset()
    ep_rew_sum = 0.0
    skipped_outage = skipped_mask = 0
    while not out.done:
        prev_out = out
        if use_atomic:
            prop, fb, observations = rollout_policy.propose_with_observations(out, env, rng=rng)
        else:
            # Independent Q learns a request, including its rejection probability.
            prop, fb, decisions = rollout_policy.select_actions_with_obs(out, env, rng=rng)
        out = env.step(prop, fallback_rankings=fb, atomic_batch=use_atomic)
        if use_atomic:
            admitted = out.admission.new_cell_sat_id
            decisions = admitted_decisions(observations, prev_out.snap.active_sat_ids, admitted)
            outages = sum(int(admitted[m] < 0) for m in observations)
            skipped_outage += outages
            skipped_mask += len(observations) - len(decisions) - outages
        for m, (obs_m, act_m) in decisions.items():
            tracker.record_decision(m, obs_m, act_m)

        r_tot, _, _ = compute_step_rewards(prev_out, out, env)
        ep_rew_sum += float(r_tot.mean())
        tracker.accumulate_step_rewards(r_tot)

        ready_cells = tracker.pop_ready_cells(out.trigger.i_trig, out.done)
        if ready_cells:
            next_obs_list = build_cell_graph_obs_batch(
                ready_cells,
                out,
                env,
                traffic_aware=spec["traffic_aware"],
                use_trend_feats=agent.use_trend_feats,
            )
            for m, next_obs_m in zip(ready_cells, next_obs_list):
                tr = tracker.finalize(m, next_obs_m, out.done)
                if tr is not None:
                    replay.push(tr)
    summary = env.get_episode_summary()
    if use_atomic:
        summary.update(replay_skipped_outage=skipped_outage, replay_skipped_mask=skipped_mask)
    return ep_rew_sum, summary


def train_algo(
    algo_key: str,
    cfg: HandoverConfig,
    episodes: int = 40,
    train_duration_s: int = 240,
    val_duration_s: int = 300,
    updates_per_ep: int = 80,
    save_dir: str = "handover/checkpoints",
    seed: int = 42,
    twin: bool = False,
    dueling: bool | None = None,
    num_heads: int = 1,
    use_trend_feats: bool = False,
    coord_val: bool = False,
    coord_train: bool = False,
    qr_loss_mode: str = "sum_pred",
    smdp_max_step: int | None = None,
    finalize_on_done: bool = False,
    eps_start: float = 0.60,
    eps_end: float = 0.04,
    eps_decay_frac: float = 1.0,
    buffer_capacity: int = 80000,
    val_every: int = 0,
    val_seeds: tuple[int, ...] = (9001, 9002, 9003, 9004),
    service_mode: str = "surrogate",
    init_ckpt: str | None = None,
    train_seed_offset: int = 0,
    surrogate_mix_frac: float = 0.0,
    cvar_warmup_frac: float | None = None,
    cvar_anneal_frac: float | None = None,
    device: str = "cpu",
    verbose: bool = True,
) -> dict:
    """Train or closed-loop fine-tune a DRL handover algorithm with event-to-event SMDP replay."""
    val_seed_set = {int(s) for s in val_seeds}
    overlap = val_seed_set & RESERVED_TEST_SEEDS
    if overlap:
        raise ValueError(f"Validation seeds overlap reserved test seeds: {sorted(overlap)}")
    forbidden = RESERVED_TEST_SEEDS | val_seed_set
    planned_train_seeds = {int(train_seed_offset) + int(seed) * 100 + ep for ep in range(1, episodes + 1)}
    overlap = planned_train_seeds & forbidden
    if overlap:
        raise ValueError(
            f"Training seeds overlap reserved test/validation seeds: {sorted(overlap)}. "
            "Adjust --seed or --train-seed-offset."
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Auto-align architecture metadata when fine-tuning from a pretrained checkpoint
    if init_ckpt:
        meta = torch.load(init_ckpt, map_location=device, weights_only=False)
        twin = bool(meta.get("twin", twin))
        dueling = bool(meta.get("dueling", False if dueling is None else dueling))
        num_heads = int(meta.get("num_heads", num_heads))
        use_trend_feats = bool(meta.get("use_trend_feats", use_trend_feats))
        qr_loss_mode = str(meta.get("qr_loss_mode", qr_loss_mode))

    agent, spec = build_agent(
        algo_key,
        cfg,
        twin=twin,
        dueling=dueling,
        num_heads=num_heads,
        use_trend_feats=use_trend_feats,
        qr_loss_mode=qr_loss_mode,
        device=device,
    )
    if init_ckpt:
        agent.load(init_ckpt)
        agent.net.train()
        agent.target_net.eval()
        if verbose:
            print(
                f"[{spec['display']:14s}] Loaded init checkpoint -> {init_ckpt} "
                f"(service_mode={service_mode}, heads={agent.num_heads}, dueling={agent.dueling}, "
                f"trend={agent.use_trend_feats}, coord_train={coord_train}, coord_val={coord_val})",
                flush=True,
            )

    if coord_train:
        from handover.coordination import CoordinatedValuePolicy

        agent.twin_eval_mode = "mean"
        rollout_policy = CoordinatedValuePolicy(agent, name=agent.name)
    else:
        rollout_policy = agent

    env = DynamicLEOHandoverEnv(
        cfg,
        service_mode=service_mode,
        force_only_trigger=spec["force_only"],
        traffic_aware_trigger=spec["traffic_aware"],
    )
    tracker = SMDPTracker(cfg.M, gamma=cfg.gamma, max_step=smdp_max_step, finalize_on_done=finalize_on_done)
    replay = StratifiedSMDPReplayBuffer(capacity=int(buffer_capacity), ho_sample_frac=0.55)

    # Optional mixed surrogate replay buffer for catastrophic-forgetting protection during closed-loop fine-tuning
    use_surr_mix = (service_mode != "surrogate") and (0.0 < float(surrogate_mix_frac) < 1.0)
    surr_env = (
        DynamicLEOHandoverEnv(
            cfg,
            service_mode="surrogate",
            force_only_trigger=spec["force_only"],
            traffic_aware_trigger=spec["traffic_aware"],
        )
        if use_surr_mix
        else None
    )
    surr_tracker = (
        SMDPTracker(cfg.M, gamma=cfg.gamma, max_step=smdp_max_step, finalize_on_done=finalize_on_done)
        if use_surr_mix
        else None
    )
    surr_replay = (
        StratifiedSMDPReplayBuffer(capacity=max(20000, int(buffer_capacity) // 3), ho_sample_frac=0.55)
        if use_surr_mix
        else None
    )

    # CVaR schedule: full CVaR from ep 1 when fine-tuning unless overridden; two-stage warmup+anneal from scratch
    w_frac = (0.0 if init_ckpt else 0.35) if cvar_warmup_frac is None else max(0.0, float(cvar_warmup_frac))
    a_frac = (0.0 if init_ckpt else 0.25) if cvar_anneal_frac is None else max(0.0, float(cvar_anneal_frac))
    warmup_eps = int(round(episodes * w_frac))
    anneal_eps = int(round(episodes * a_frac))

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.optimizer, T_max=max(1, episodes), eta_min=cfg.lr * 0.15
    )

    best_val_ret = -1e18
    best_state = copy.deepcopy(agent.net.state_dict())
    history = []
    t0 = time.perf_counter()

    # Diverse training load & user-count sampling for robust generalization
    train_rates = [22.0, 26.0, 28.0, 32.0, 35.0]
    train_users = [180, 200, 220, 240]
    decay_steps = max(1, int(round(max(episodes - 1, 1) * max(float(eps_decay_frac), 1e-6))))
    eps_ratio = max(float(eps_end) / max(float(eps_start), 1e-6), 1e-4)

    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"{algo_key}.pt")
    hist_path = os.path.join(save_dir, f"{algo_key}_history.json")

    def _save_snapshot() -> None:
        cur_state = copy.deepcopy(agent.net.state_dict())
        cur_blend = agent.cvar_blend
        agent.net.load_state_dict(best_state)
        agent.cvar_blend = 1.0 if agent.use_cvar else 0.0
        agent.save(
            ckpt_path,
            extra={
                "algo_key": algo_key,
                "service_mode": service_mode,
                "init_ckpt": init_ckpt,
                "train_seed_offset": int(train_seed_offset),
                "surrogate_mix_frac": float(surrogate_mix_frac),
                "coord_train": bool(coord_train),
                "coord_val": bool(coord_val),
                "best_val_ret": best_val_ret,
                "smdp_max_step": smdp_max_step,
                "finalize_on_done": finalize_on_done,
                "val_seeds": list(val_seeds),
                "history": history,
            },
        )
        agent.net.load_state_dict(cur_state)
        agent.cvar_blend = cur_blend
        with open(hist_path, "w") as hf:
            json.dump(
                {
                    "algo_key": algo_key,
                    "display": spec["display"],
                    "service_mode": service_mode,
                    "init_ckpt": init_ckpt,
                    "best_val_ret": best_val_ret,
                    "history": history,
                },
                hf,
                indent=2,
            )

    # Pre-fill fast surrogate replay buffer (~2 s) before closed-loop fine-tuning
    if use_surr_mix and surr_env is not None and surr_tracker is not None and surr_replay is not None:
        agent.cvar_blend = 1.0 if (agent.use_cvar and warmup_eps == 0 and anneal_eps == 0) else 0.0
        agent.epsilon = min(float(eps_start), 0.06)
        n_prefill = min(12, max(4, episodes // 8))
        for k_pre in range(n_prefill):
            _collect_episode_into_replay(
                agent=agent,
                rollout_policy=rollout_policy,
                env=surr_env,
                tracker=surr_tracker,
                replay=surr_replay,
                spec=spec,
                ep_seed=int(train_seed_offset) + int(seed) * 100 + 500000 + k_pre,
                duration_s=train_duration_s,
                ep_users=int(rng.choice(train_users)),
                ep_rate=float(rng.choice(train_rates)),
                rng=rng,
                use_atomic=bool(coord_train),
            )
        if verbose:
            print(
                f"[{spec['display']:14s}] Pre-filled surrogate mix buffer: {len(surr_replay)} transitions "
                f"({n_prefill} eps, mix_frac={surrogate_mix_frac:.2f})",
                flush=True,
            )

    # Zero-shot baseline validation anchor when fine-tuning so we never save a degraded checkpoint
    if init_ckpt:
        agent.cvar_blend = 1.0 if agent.use_cvar else 0.0
        val_ret0, val_m0 = evaluate_agent(
            agent,
            cfg,
            spec,
            seeds=val_seeds,
            duration_s=val_duration_s,
            coord_eval=bool(coord_val),
            service_mode=service_mode,
        )
        best_val_ret = val_ret0
        best_state = copy.deepcopy(agent.net.state_dict())
        history.append({"episode": 0, "cvar_blend": agent.cvar_blend, "val_ret": val_ret0, "val_metrics": val_m0})
        if verbose:
            print(
                f"[{spec['display']:14s}] ep   0/{episodes} (zero-shot) | val_ret={val_ret0:6.1f} | "
                f"HO={val_m0['total_handovers']:4.0f} PP={val_m0['ping_pong_rate']*100:4.1f}% "
                f"Out={val_m0['outage_rate']*100:4.2f}% Drop={val_m0['rt_drop_rate']*100:4.1f}% "
                f"C5={val_m0['rt_drop_cell_cvar05']*100:4.1f}% Tput={val_m0['effective_tput_mbps']:5.2f} "
                f"Var={val_m0['load_variance']:.2f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        _save_snapshot()

    for ep in range(1, episodes + 1):
        # Epsilon exponential decay: eps_start -> eps_end over eps_decay_frac of episodes
        frac = min(1.0, (ep - 1) / float(decay_steps))
        agent.epsilon = float(max(eps_end, eps_start * (eps_ratio ** frac)))

        # Two-stage CVaR annealing (or immediate full CVaR when warmup_eps == anneal_eps == 0)
        if agent.use_cvar:
            if ep <= warmup_eps:
                agent.cvar_blend = 0.0
            elif anneal_eps <= 0:
                agent.cvar_blend = 1.0
            else:
                agent.cvar_blend = float(min(1.0, (ep - warmup_eps) / float(anneal_eps)))
        else:
            agent.cvar_blend = 0.0

        ep_rate = float(rng.choice(train_rates))
        ep_users = int(rng.choice(train_users))
        ep_seed = int(train_seed_offset) + int(seed) * 100 + ep

        ep_rew_sum, ep_sum = _collect_episode_into_replay(
            agent=agent,
            rollout_policy=rollout_policy,
            env=env,
            tracker=tracker,
            replay=replay,
            spec=spec,
            ep_seed=ep_seed,
            duration_s=train_duration_s,
            ep_users=ep_users,
            ep_rate=ep_rate,
            rng=rng,
            use_atomic=bool(coord_train),
        )

        # Periodically refresh surrogate anchor buffer (~0.2 s every 5 episodes)
        if use_surr_mix and surr_env is not None and surr_tracker is not None and surr_replay is not None and (ep % 5 == 0):
            _collect_episode_into_replay(
                agent=agent,
                rollout_policy=rollout_policy,
                env=surr_env,
                tracker=surr_tracker,
                replay=surr_replay,
                spec=spec,
                ep_seed=ep_seed + 600000,
                duration_s=train_duration_s,
                ep_users=int(rng.choice(train_users)),
                ep_rate=float(rng.choice(train_rates)),
                rng=rng,
                use_atomic=bool(coord_train),
            )

        # Off-policy gradient updates (with optional mixed surrogate sampling)
        losses = []
        grad_norms = []
        if len(replay) >= cfg.batch_size:
            n_surr = int(round(cfg.batch_size * float(surrogate_mix_frac))) if (use_surr_mix and surr_replay is not None and len(surr_replay) >= cfg.batch_size) else 0
            n_main = cfg.batch_size - n_surr
            for _ in range(updates_per_ep):
                if n_surr > 0 and surr_replay is not None:
                    trs = replay.sample_transitions(n_main, rng) + surr_replay.sample_transitions(n_surr, rng)
                    batch_np = StratifiedSMDPReplayBuffer.collate_transitions(trs)
                else:
                    batch_np = replay.sample(cfg.batch_size, rng)
                losses.append(agent.update(batch_np))
                grad_norms.append(agent.last_grad_norm)
            scheduler.step()

        mean_loss = float(np.mean(losses)) if losses else 0.0
        mean_gn = float(np.mean(grad_norms)) if grad_norms else 0.0
        rec = {
            "episode": ep,
            "train_ret": ep_rew_sum,
            "loss": mean_loss,
            "grad_norm": mean_gn,
            "epsilon": agent.epsilon,
            "cvar_blend": agent.cvar_blend,
            "buffer_size": len(replay),
            **{k: v for k, v in ep_sum.items() if k.startswith("replay_skipped_")},
            "ho": ep_sum["total_handovers"],
            "outage": ep_sum["outage_rate"],
            "rt_drop": ep_sum["rt_drop_rate"],
            "tput": ep_sum["effective_tput_mbps"],
            "load_var": ep_sum["load_variance"],
        }

        if val_every > 0:
            do_val = (ep % int(val_every) == 0) or (ep == episodes)
        elif episodes <= 5:
            do_val = (ep == episodes)
        elif episodes >= 40:
            do_val = (ep % 10 == 0) or (ep >= episodes // 2 and ep % 5 == 0) or (ep == episodes)
        else:
            do_val = (ep % max(1, episodes // 5) == 0) or (ep == episodes)

        if do_val:
            val_ret, val_m = evaluate_agent(
                agent,
                cfg,
                spec,
                seeds=val_seeds,
                duration_s=val_duration_s,
                coord_eval=bool(coord_val),
                service_mode=service_mode,
            )
            rec["val_ret"] = val_ret
            rec["val_metrics"] = val_m
            # Save best after CVaR annealing reaches >= 0.8 (or anytime if not CVaR)
            eligible = (not agent.use_cvar) or (agent.cvar_blend >= 0.8) or (ep == episodes)
            if eligible and val_ret > best_val_ret:
                best_val_ret = val_ret
                best_state = copy.deepcopy(agent.net.state_dict())
            if verbose:
                print(
                    f"[{spec['display']:14s}] ep {ep:3d}/{episodes} | loss={mean_loss:6.3f} gn={mean_gn:5.2f} | "
                    f"cvar={agent.cvar_blend:.2f} | val_ret={val_ret:6.1f} | "
                    f"HO={val_m['total_handovers']:4.0f} PP={val_m['ping_pong_rate']*100:4.1f}% "
                    f"Out={val_m['outage_rate']*100:4.2f}% Drop={val_m['rt_drop_rate']*100:4.1f}% "
                    f"C5={val_m['rt_drop_cell_cvar05']*100:4.1f}% Tput={val_m['effective_tput_mbps']:5.2f} "
                    f"Var={val_m['load_variance']:.3f} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            history.append(rec)
            _save_snapshot()
        else:
            history.append(rec)

    _save_snapshot()
    if verbose:
        print(f"Saved best checkpoint -> {ckpt_path} (best_val_ret={best_val_ret:.2f})", flush=True)
    return {"algo_key": algo_key, "ckpt_path": ckpt_path, "best_val_ret": best_val_ret, "history": history}


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune Chapter 4 TRA-HGDRL and DRL baselines/ablations")
    parser.add_argument(
        "--algos",
        nargs="+",
        default=["tra_hgdrl"],
        choices=list(ALGO_SPECS.keys()) + ["mappo_ho"],
    )
    parser.add_argument("--preset", type=str, default="tight_45n")
    parser.add_argument(
        "--service-mode",
        type=str,
        default="surrogate",
        choices=["surrogate", "mappo_local", "mappo_coop", "uswgp_micro"],
        help="Micro-slot service backend during training and validation (default: surrogate)",
    )
    parser.add_argument("--init-ckpt", type=str, default=None, help="Pretrained checkpoint path for single-algo fine-tuning")
    parser.add_argument("--init-ckpt-dir", type=str, default=None, help="Directory of pretrained {algo}.pt checkpoints for fine-tuning")
    parser.add_argument("--train-seed-offset", type=int, default=0, help="Additive offset for training episode seeds")
    parser.add_argument("--surrogate-mix-frac", type=float, default=0.0, help="Replay fraction of surrogate transitions during closed-loop FT")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--train-duration", type=int, default=240)
    parser.add_argument("--val-duration", type=int, default=300)
    parser.add_argument("--updates-per-ep", type=int, default=80)
    parser.add_argument("--num-users", type=int, default=200)
    parser.add_argument("--rate", type=float, default=28.0)
    parser.add_argument("--no-twin", action="store_true", help="Disable clipped Twin Q-heads (enabled by default)")
    parser.add_argument("--dueling", action="store_true", help="Enable masked Dueling quantile/value decomposition")
    parser.add_argument("--num-heads", type=int, default=1, help="Number of edge-conditioned HGAT attention heads")
    parser.add_argument("--trend-feats", action="store_true", help="Enable 1s EMA link SINR & RT urgency trend features")
    parser.add_argument("--coord-val", action="store_true", help="Evaluate validation episodes with CoordinatedValuePolicy")
    parser.add_argument("--coord-train", action="store_true", help="Collect training rollouts through CoordinatedValuePolicy with capacity-feasible exploration")
    parser.add_argument("--cvar-warmup-frac", type=float, default=-1.0, help="CVaR warmup episode fraction (<0 = auto: 0.0 for FT, 0.35 from scratch)")
    parser.add_argument("--cvar-anneal-frac", type=float, default=-1.0, help="CVaR anneal episode fraction (<0 = auto: 0.0 for FT, 0.25 from scratch)")
    parser.add_argument("--qr-loss-mode", type=str, default="sum_pred", choices=["sum_pred", "mean_both"])
    parser.add_argument("--smdp-max-step", type=int, default=0, help="0 = true event-to-event SMDP; >0 = legacy step cap")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate (default: HandoverConfig.lr)")
    parser.add_argument("--target-tau", type=float, default=None, help="Override soft target Polyak tau")
    parser.add_argument("--eps-start", type=float, default=0.60, help="Initial epsilon-greedy exploration")
    parser.add_argument("--eps-end", type=float, default=0.04, help="Final epsilon-greedy exploration")
    parser.add_argument("--eps-decay-frac", type=float, default=1.0, help="Fraction of episodes over which epsilon decays")
    parser.add_argument("--buffer-capacity", type=int, default=80000, help="Stratified SMDP replay buffer capacity")
    parser.add_argument("--val-every", type=int, default=0, help="Validation cadence in episodes (0 = auto)")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO update epochs per episode for MAPPO-HO")
    parser.add_argument("--val-seeds", nargs="+", type=int, default=[9001, 9002, 9003, 9004])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save-dir", type=str, default="handover/checkpoints")
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    cfg = HandoverConfig(
        constellation_name=args.preset,
        num_users=args.num_users,
        input_rate_mbps=args.rate,
    )
    if args.lr is not None:
        cfg.lr = float(args.lr)
    if args.target_tau is not None:
        cfg.target_tau = float(args.target_tau)
    max_step = None if args.smdp_max_step <= 0 else int(args.smdp_max_step)
    cvar_w = None if args.cvar_warmup_frac < 0.0 else float(args.cvar_warmup_frac)
    cvar_a = None if args.cvar_anneal_frac < 0.0 else float(args.cvar_anneal_frac)
    summaries = {}
    for i, algo in enumerate(args.algos):
        resolved_init = args.init_ckpt
        if resolved_init is None and args.init_ckpt_dir is not None:
            cand = os.path.join(args.init_ckpt_dir, f"{algo}.pt")
            if not os.path.exists(cand):
                raise FileNotFoundError(f"Expected init checkpoint not found: {cand}")
            resolved_init = cand

        if algo == "mappo_ho":
            from handover.mappo_ho import train_mappo_ho

            lr_a = float(args.lr) * 1.5 if args.lr is not None else 3e-4
            lr_c = float(args.lr) * 2.5 if args.lr is not None else 5e-4
            summaries[algo] = train_mappo_ho(
                cfg=cfg,
                episodes=args.episodes,
                train_duration_s=args.train_duration,
                val_duration_s=args.val_duration,
                ppo_epochs=args.ppo_epochs,
                lr_actor=lr_a,
                lr_critic=lr_c,
                val_every=args.val_every,
                val_seeds=tuple(args.val_seeds),
                save_dir=args.save_dir,
                seed=args.seed + i,
                service_mode=args.service_mode,
                init_ckpt=resolved_init,
                train_seed_offset=args.train_seed_offset,
                surrogate_mix_frac=args.surrogate_mix_frac,
            )
        else:
            summaries[algo] = train_algo(
                algo_key=algo,
                cfg=cfg,
                episodes=args.episodes,
                train_duration_s=args.train_duration,
                val_duration_s=args.val_duration,
                updates_per_ep=args.updates_per_ep,
                save_dir=args.save_dir,
                seed=args.seed + i,
                twin=not args.no_twin,
                dueling=True if args.dueling else None,
                num_heads=args.num_heads,
                use_trend_feats=args.trend_feats,
                coord_val=args.coord_val,
                coord_train=args.coord_train,
                qr_loss_mode=args.qr_loss_mode,
                smdp_max_step=max_step,
                finalize_on_done=False,
                eps_start=args.eps_start,
                eps_end=args.eps_end,
                eps_decay_frac=args.eps_decay_frac,
                buffer_capacity=args.buffer_capacity,
                val_every=args.val_every,
                val_seeds=tuple(args.val_seeds),
                service_mode=args.service_mode,
                init_ckpt=resolved_init,
                train_seed_offset=args.train_seed_offset,
                surrogate_mix_frac=args.surrogate_mix_frac,
                cvar_warmup_frac=cvar_w,
                cvar_anneal_frac=cvar_a,
            )

    out_json = os.path.join(args.save_dir, "train_summary.json")
    existing = {}
    if os.path.exists(out_json):
        try:
            with open(out_json) as ef:
                existing = json.load(ef)
        except Exception:
            existing = {}
    for k, v in summaries.items():
        existing[k] = {"best_val_ret": v["best_val_ret"], "ckpt_path": v["ckpt_path"]}
    with open(out_json, "w") as f:
        json.dump(existing, f, indent=2)


if __name__ == "__main__":
    main()
