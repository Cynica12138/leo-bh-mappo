"""Train only an RT cost head on V2 features. No test seeds or joint fine-tuning."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from handover.config import HandoverConfig
from handover.coordination import CoordinatedValuePolicy, admitted_decisions
from handover.dynamic_env import DynamicLEOHandoverEnv
from handover.eval_cache import evaluation_record
from handover.replay_buffer import FrozenCostReplay
from handover.rt_cost import CostLearner, FrozenRTAgent


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def scenario(name, duration):
    stress = name == "stress"
    return HandoverConfig(
        drift_times_s=(duration // 3, 2 * duration // 3) if stress else (200, 400),
        constellation_name="tight_45n", episode_duration_s=duration,
        num_users=220 if stress else 200, input_rate_mbps=32.0 if stress else 28.0,
        enable_hotspot_drift=stress, shadow_sigma_scale=1.5 if stress else 1.0,
    )


def calibration(predictions, costs, exits, gamma, horizon=30):
    """Held-out *realized* discounted cost, not the TD bootstrap target."""
    if not predictions:
        return {"samples": 0}
    starts, cells, z = zip(*predictions)
    valid = np.asarray(starts) + horizon <= len(costs)
    if not valid.any():
        return {"samples": 0}
    ii = np.asarray(starts)[valid, None] + np.arange(horizon)
    jj = np.asarray(cells)[valid, None]
    observed = np.asarray(exits)[ii, jj].sum(axis=1) > 0
    if not observed.any():
        return {"samples": 0}
    ret = (np.asarray(costs)[ii, jj][observed] @ (gamma ** np.arange(horizon)))
    quantiles = np.asarray(z)[valid][observed]
    tau = (np.arange(quantiles.shape[1]) + 0.5) / quantiles.shape[1]
    err = ret[:, None] - quantiles
    pinball = np.mean(np.maximum(tau * err, (tau - 1) * err))
    ordered = np.sort(quantiles, axis=1)
    q80 = np.array([np.interp(0.8, tau, row) for row in ordered])
    return dict(samples=len(ret), horizon=horizon, pinball=float(pinball),
                coverage80=float(np.mean(ret <= q80)), coverage80_strict=float(np.mean(ret < q80)),
                mean_abs_error=float(np.abs(ret - quantiles.mean(axis=1)).mean()))


def run_episode(agent, cfg, seed, service="surrogate", replay=None, rng=None, calibration_heads=None):
    """Use a second decision pass only in diagnostics, never to change the actual trajectory."""
    agent.cfg = agent.base.cfg = cfg
    policy = CoordinatedValuePolicy(agent, barrier="adaptive")
    baseline = CoordinatedValuePolicy(agent.base, barrier="adaptive")
    env = DynamicLEOHandoverEnv(cfg, service_mode=service)
    env.service.track_beams = getattr(agent, "feedback", False)
    training = replay is not None
    policy.reset()
    if training:
        replay.reset_episode()
    out = env.reset(seed=seed, duration_s=cfg.episode_duration_s)
    predictions, costs, exits = [], [], []
    # Optionally score several frozen critics on the same realized neutral trajectory.
    samples = [] if calibration_heads else None
    changed_raw = changed_match = triggers = 0
    digest = hashlib.sha256()
    while not out.done:
        prev = out
        prop, fb, observations = policy.propose_with_observations(prev, env, rng=rng)
        if not training and agent.last is not None:
            cells, _, _, raw, scores = agent.last
            triggers += len(cells)
            changed_raw += int(np.sum(raw.argmax(1) != scores.argmax(1)))
            reference, _ = baseline.select_actions(prev, env)
            changed_match += int(np.sum(prop[cells] != reference[cells]))
            if (agent.mode == "B" or agent.weight == 0) and not np.array_equal(prop, reference):
                raise AssertionError("Risk-neutral control diverged from wo_risk")
        out = env.step(prop, fallback_rankings=fb, atomic_batch=True)
        ad, srv = out.admission, out.service
        if not ad.atomic_committed or np.any(ad.Z_new.sum(axis=1) > cfg.J):
            raise RuntimeError(f"Atomic admission violation at seed {seed}, t={prev.t}")
        decisions = admitted_decisions(observations, prev.snap.active_sat_ids, ad.new_cell_sat_id)
        executed = {}
        if agent.last is not None:
            cells, features, quantiles, _, _ = agent.last
            for i, m in enumerate(cells):
                if m not in decisions:
                    continue
                action = decisions[m][1]
                if training:
                    executed[m] = features[i, action]
                elif samples is not None:
                    samples.append((len(costs), int(m), features[i, action].copy()))
                else:
                    predictions.append((len(costs), int(m), quantiles[i, action].copy()))
        if training:
            replay.step(executed, srv, ad, observations)
        else:
            digest.update(ad.new_cell_sat_id.tobytes())
            costs.append(srv.cell_rt_drop_rate.copy())
            exits.append(srv.cell_served_rt_pkts + srv.cell_expired_rt_pkts)
    metrics = env.get_episode_summary()
    if training:
        return dict(intervals=replay.accepted, empty=replay.empty, outages=replay.unassigned,
                    masked=replay.masked, drop=metrics["rt_drop_rate"])
    if samples is not None:
        if not samples:
            raise RuntimeError("No executed calibration actions")
        times, cells, values = zip(*samples)
        estimates = {}
        with torch.no_grad():
            features = torch.from_numpy(np.stack(values))
            for label, head in calibration_heads.items():
                z = head.c_head(features[:, :head.feature_dim]).numpy()
                estimates[label] = calibration(list(zip(times, cells, z)), costs, exits, cfg.gamma)
        return estimates
    return dict(seed=seed, metrics=metrics, triggers=triggers, changed_raw=changed_raw,
                changed_match=changed_match, assignment_sha256=digest.hexdigest(),
                calibration=calibration(predictions, costs, exits, cfg.gamma))


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = scenario("standard", args.duration)
    agent = FrozenRTAgent(cfg, args.ckpt_dir)
    protocol = dict(gamma=cfg.gamma, seed=args.seed, episodes=args.episodes, duration=args.duration,
                    updates=args.updates, batch=args.batch, learning_rate=args.lr,
                    micro_every=args.micro_every, validate_every=args.validate_every,
                    base_sha256=agent.base.checkpoint_sha256,
                    code_sha256=evaluation_record(agent.base, cfg, [], args.duration, "surrogate", False, True)["code_sha256"])
    if args.micro_every:
        from handover.eval_cache import file_digest
        protocol["scheduler_sha256"] = file_digest(cfg.mappo_local_ckpt)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    best = folder / "rt_cost.pt"
    finished = folder / "train.json"
    if finished.exists():
        prior = json.loads(finished.read_text())
        if prior["protocol"] != protocol or not best.exists():
            raise ValueError("Output belongs to another run or weights are missing. Choose a new OUT_DIR.")
        saved = agent.load(best)
        if saved["protocol"] != protocol or saved["epoch"] != prior["best_epoch"]:
            raise ValueError("Training manifest and selected cost head disagree")
        print("Reusing completed frozen stage", best)
        return
    if best.exists() or (folder / "history.json").exists():
        raise ValueError("Incomplete training run. Keep it for inspection and choose a fresh OUT_DIR.")
    replay = FrozenCostReplay(cfg.M, agent.feature_dim, cfg.gamma)
    learner = CostLearner(agent, lr=args.lr)
    history = []
    best_loss, best_epoch = float("inf"), None
    for ep in range(1, args.episodes + 1):
        # Training seeds >= 30001. 9003/9004 select the checkpoint, 9001/9002 tune the score.
        duration = args.duration
        micro = args.micro_every > 0 and ep % args.micro_every == 0
        if micro:
            duration = min(30, duration)
        cfg = scenario("standard", duration)
        cfg.num_users = int(rng.choice([180, 200, 220, 240]))
        cfg.input_rate_mbps = float(rng.choice([22, 26, 28, 32, 35]))
        cfg.shadow_sigma_scale = 1.0 if ep % 3 == 1 else float(rng.uniform(1.0, 1.8))
        cfg.enable_hotspot_drift = ep % 4 == 0
        if cfg.enable_hotspot_drift:
            cfg.drift_times_s = (duration // 3, 2 * duration // 3)
        agent.epsilon = 0.15 * max(0.0, 1.0 - ep / (0.8 * args.episodes))
        service = "mappo_local" if micro else "surrogate"
        record = run_episode(agent, cfg, 30000 + ep, service, replay, rng)
        record.update(epoch=ep, shadow=cfg.shadow_sigma_scale, users=cfg.num_users, rate=cfg.input_rate_mbps,
                      drift=cfg.enable_hotspot_drift, service=service, epsilon=agent.epsilon)
        if replay.size:
            record["loss"] = float(np.mean([
                learner.update(replay.sample(rng, args.batch)) for _ in range(args.updates)
            ]))
        history.append(record)
        if ep % args.validate_every == 0 or ep == args.episodes:
            if not replay.size:
                raise RuntimeError("No RT intervals collected. Increase training duration.")
            agent.epsilon = 0.0
            checks = [run_episode(agent, scenario(name, max(40, args.duration)), seed)["calibration"]
                      for seed, name in [(9003, "standard"), (9004, "stress")]]
            if not all(c["samples"] for c in checks):
                raise RuntimeError("Insufficient complete calibration windows")
            score = float(np.mean([c["pinball"] for c in checks]))
            record["calibration"] = checks
            if score < best_loss:
                best_epoch, best_loss = ep, score
                agent.save(best, protocol, ep)
            print(f"epoch={ep} replay={replay.size} validation pinball={score:.6f} best={best_epoch}", flush=True)
        save_json(folder / "history.json", history)
    if best_epoch is None:
        raise RuntimeError("No valid cost checkpoint")
    save_json(finished, dict(protocol=protocol, best_epoch=best_epoch, best_pinball=best_loss))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-dir", type=Path, default=Path("handover/checkpoints_paper"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--updates", type=int, default=32)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--validate-every", type=int, default=15)
    p.add_argument("--micro-every", type=int, default=0, help="Use 30s full MAPPO service every N episodes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()
    if min(args.duration, args.episodes, args.updates, args.batch, args.validate_every) < 1 or args.micro_every < 0:
        p.error("All counts must be positive (micro-every may also be zero)")
    if not np.isfinite(args.lr) or args.lr <= 0:
        p.error("lr must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
