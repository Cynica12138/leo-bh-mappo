"""Paired frozen-encoder controls for the service-feedback experiment."""
import json
from pathlib import Path

import numpy as np
import torch

from handover.eval_cache import file_digest
from handover.replay_buffer import FrozenCostReplay
from handover.rt_cost import CostLearner, FrozenRTAgent
from handover.train_rt_cost import run_episode, save_json, scenario

ARMS = ("proxy", "mixed", "feedback")
CKPTS = Path("handover/checkpoints_paper")
PILOT = Path("handover/results/rt_cost_pilot/rt_cost.pt")


def episode_spec(epoch, micro, smoke):
    # Independent streams. Half of the micro episodes have drift, regardless of epoch.
    if micro:
        index = (epoch - 1) // (1 if smoke else 10)
        scene = "stress" if index % 2 else "standard"
        return scenario(scene, 20 if smoke else 60), 52001 + index, "mappo_local"
    seed = 51000 + epoch
    rng = np.random.default_rng(seed)
    duration = 14 if smoke else 120
    cfg = scenario("standard", duration)
    cfg.num_users = int(rng.choice([180, 200, 220, 240]))
    cfg.input_rate_mbps = float(rng.choice([22, 26, 28, 32, 35]))
    cfg.shadow_sigma_scale = 1. if epoch % 3 == 1 else float(rng.uniform(1., 1.8))
    cfg.enable_hotspot_drift = epoch % 4 == 0
    cfg.drift_times_s = (duration // 3, 2 * duration // 3)
    return cfg, seed, "surrogate"


def extend(pool, data):
    """Append one intact episode to a bounded replay ring."""
    n = len(data[0])
    if not n or n > len(pool.cost):
        raise ValueError("Invalid number of complete decision intervals")
    ix = (pool.cursor + np.arange(n)) % len(pool.cost)
    for dst, src in zip((pool.features, pool.next_features, pool.cost, pool.discount), data):
        dst[ix] = src
    pool.size = min(pool.size + n, len(pool.cost))
    pool.cursor = (pool.cursor + n) % len(pool.cost)


def collect(folder, collector, pool, epoch, micro, smoke, epsilon):
    cfg, seed, service = episode_spec(epoch, micro, smoke)
    path = folder / f"{service}-{seed}.npz"
    if not path.exists():
        collector.epsilon = epsilon
        buf = FrozenCostReplay(cfg.M, collector.feature_dim, cfg.gamma, cfg.M * cfg.episode_duration_s)
        record = run_episode(collector, cfg, seed, service, buf, np.random.default_rng(seed + 100000))
        record.update(service=service, seed=seed, epoch=epoch, epsilon=epsilon,
                      drift=cfg.enable_hotspot_drift, shadow=cfg.shadow_sigma_scale,
                      users=cfg.num_users, rate=cfg.input_rate_mbps, seconds=cfg.episode_duration_s)
        if not buf.size:
            raise RuntimeError(f"Empty replay for {seed}")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, record=json.dumps(record), x=buf.features[:buf.size],
                 y=buf.next_features[:buf.size], costs=buf.cost[:buf.size], discounts=buf.discount[:buf.size])
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(str(data["record"]))
        if record["seed"] != seed or record["epoch"] != epoch or record["epsilon"] != epsilon:
            raise ValueError("Episode cache mismatch")
        extend(pool, [data[k] for k in ("x", "y", "costs", "discounts")])
    return record


def paired_samples(proxy, closed, rng):
    # Identical first 96 samples. Replace the final 32 only in the mixed arms.
    base = proxy.sample(rng, 128)
    extra = closed.sample(rng, 32)
    mixed = tuple(np.concatenate([a[:96], b]) for a, b in zip(base, extra))

    def without_feedback(batch):
        x, y, cost, discount = batch
        return x[:, :-7], y[:, :-7], cost, discount

    return dict(proxy=without_feedback(base), mixed=without_feedback(mixed), feedback=mixed)


def make_agents():
    cfg = scenario("standard", 120)
    agents = {arm: FrozenRTAgent(cfg, CKPTS, feedback=arm == "feedback") for arm in ARMS}
    # Start from exactly the same predictor, initially insensitive to the new features.
    state = agents["proxy"].c_head.state_dict()
    agents["mixed"].c_head.load_state_dict(state)
    padded = dict(state)
    padded["0.weight"] = torch.nn.functional.pad(state["0.weight"], (0, 7))
    agents["feedback"].c_head.load_state_dict(padded)
    return agents


def calibrate(agents, smoke):
    # One B trajectory per scene. Score all three heads on the identical realized labels.
    metrics = {}
    collector = agents["feedback"]
    collector.epsilon = 0.
    for i, scene in enumerate(("standard", "stress", "closed")):
        service = "mappo_local" if scene == "closed" else "surrogate"
        cfg = scenario(scene, 40 if smoke else (60 if scene == "closed" else 120))
        metrics[scene] = run_episode(collector, cfg, 53001 + i, service, calibration_heads=agents)
        if not all(cal["samples"] for cal in metrics[scene].values()):
            raise RuntimeError("Missing full calibration windows")
    # One common training epoch. Both service models have equal total weight.
    loss = sum(w * np.mean([m["pinball"] for m in metrics[s].values()])
               for s, w in (("standard", .25), ("stress", .25), ("closed", .5)))
    return metrics, float(loss)


def train(root, protocol):
    smoke = protocol["smoke"]
    folder = root / "fit"
    folder.mkdir(exist_ok=True)
    manifest = folder / "train.json"
    if manifest.exists():
        return verify_heads(root, protocol)
    cache = folder / "episodes"
    cache.mkdir(exist_ok=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    agents = make_agents()
    learners = {k: CostLearner(a) for k, a in agents.items()}
    collector = agents["feedback"]
    cfg = collector.cfg
    pools = [FrozenCostReplay(cfg.M, collector.feature_dim, cfg.gamma, size)
             for size in (32768, 8192)]
    epochs, updates = (2, 2) if smoke else (120, 32)
    history = []
    best = float("inf")
    for ep in range(1, epochs + 1):
        eps = .15 * max(0., 1. - ep / (.8 * epochs))
        rows = [collect(cache, collector, pools[0], ep, False, smoke, eps)]
        if smoke or (ep - 1) % 10 == 0:
            rows.append(collect(cache, collector, pools[1], ep, True, smoke, eps))
        losses = {arm: [] for arm in ARMS}
        for _ in range(updates):
            for arm, sample in paired_samples(*pools, rng).items():
                losses[arm].append(learners[arm].update(sample))
        step = dict(epoch=ep, data=rows, loss={k: float(np.mean(v)) for k, v in losses.items()})
        if ep % 40 == 0 or ep == epochs:
            step["calibration"], score = calibrate(agents, smoke)
            step["score"] = score
            if score < best:
                best, best_epoch = score, ep
                for arm, agent in agents.items():
                    agent.save(folder / f"{arm}.pt", dict(protocol, arm=arm), ep)
            print(f"calibration={score:.6f} best_epoch={best_epoch}", flush=True)
        history.append(step)
        save_json(folder / "history.json", history)
        print(f"fit {ep}/{epochs} proxy={pools[0].size} closed={pools[1].size}", flush=True)
    hashes = {k: file_digest(folder / f"{k}.pt") for k in ARMS}
    save_json(manifest, dict(protocol=protocol, best_epoch=best_epoch, best_loss=best,
                             updates=updates, batch=128, micro_per_mixed_batch=32, hashes=hashes))
    return verify_heads(root, protocol)


def verify_heads(root, protocol):
    folder = root / "fit"
    info = json.loads((folder / "train.json").read_text())
    if info["protocol"] != protocol:
        raise ValueError("Training identity mismatch")
    for arm in ARMS:
        path = folder / f"{arm}.pt"
        if file_digest(path) != info["hashes"][arm]:
            raise ValueError(f"Changed checkpoint {arm}")
        head = torch.load(path, map_location="cpu", weights_only=True)
        if head["protocol"] != dict(protocol, arm=arm) or head["epoch"] != info["best_epoch"]:
            raise ValueError("Checkpoint and manifest disagree")
    return info["hashes"]
