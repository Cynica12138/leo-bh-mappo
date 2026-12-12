# -*- coding: utf-8 -*-
"""Batch paper evaluation runner for Chapter 4 TRA-HGDRL (Plan B Final: Fixed-SMDP + Capacity Coordination).

Runs all 6 paper experiment suites under matched seeds and unified physical/admission rules:
  1. main          : 600 s primary benchmark (5 seeds, tight_45n, all 11 methods)
  2. ablation      : 600 s ablation study (5 seeds, standard + hotspot-drift stress, matched controls and retrained ablations)
  3. load_sweep    : 600 s offered-rate sweep [20, 28, 36, 44] Mbps + hotspot-drift (3 seeds, 11 methods)
  4. robustness    : 600 s shadowing scale [0.67, 1.0, 1.5, 2.0] & tau_HO [0, 15, 30, 50] ms (3 seeds, 11 methods)
  5. constellation : 600 s constellation density generalization (tight_45n, standard_47n, dense_35n; 3 seeds, 11 methods)
  6. closed_loop   : Mode B cross-timescale closed-loop coupled with frozen Chapter 3 MAPPO-CoopGNN by default (FULL 500 slots/s, 5 seeds)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import time
import torch

from handover.config import CLOSED_LOOP_NAMES, DEFAULT_CLOSED_LOOP_MODE, HandoverConfig, paper_results_dir
from handover.baselines import (
    MaxRVTPolicy,
    ISAHOPolicy,
    SwapHOPolicy,
    RAHOPolicy,
    RHSTGPolicy,
)
from handover.coordination import CoordinatedValuePolicy, MCMFAtomicPolicy
from handover.eval_cache import evaluation_record, file_digest, matching_results
from handover.evaluate import load_drl_agent as _load_drl_agent, run_policy_episodes


ALL_MAIN_ORDER = [
    "Max-RVT",
    "ISA-HO",
    "Swap-HO",
    "RA-HO",
    "MCMF-HO",
    "RH-STG",
    "MAPPO-HO",
    "Hyst-MADQN",
    "Cell-RL",
    "MA-HGDQN",
    "TRA-HGDRL",
]
MAIN_DRL_KEYS = ["mappo_ho", "hyst_madqn", "cell_rl", "ma_hgdqn", "tra_hgdrl"]
# Same weights and Twin mean for all inference controls. Compare independent
# to no-barrier, then no-barrier to full, to isolate the two execution changes.
CONTROLS = [
    ("Linear barrier", "tra_hgdrl", "linear", "original"),
    ("w/o Barrier", "tra_hgdrl", "off", "original"),
    ("w/o Coord", "tra_hgdrl", None, "original"),
    ("w/o Risk (inference)", "tra_hgdrl", "configured", "neutral"),
    ("Gated CVaR", "tra_hgdrl", "configured", "gated"),
    ("w/o Risk", "wo_risk", "configured", "original"),
    ("w/o DistRL", "wo_distrl", "configured", "original"),
]
ABLATION_ORDER = ["TRA-HGDRL"] + [c[0] for c in CONTROLS] + ["w/o HGAT", "w/o Traffic", "w/o Trigger"]


def _execution(agent, label, barrier, risk):
    agent.name = label
    if risk == "neutral":
        agent.fixed_alpha = 1.0
    elif risk == "gated":
        agent.gated_risk = True
    if barrier is None:
        return agent
    return CoordinatedValuePolicy(agent, name=label, barrier=barrier)


def _build_main_entries(ckpt_dir: str, cfg: HandoverConfig, barrier="linear") -> list[tuple[str, object, bool, bool]]:
    mcmf = MCMFAtomicPolicy()
    mcmf.name = "MCMF-HO"
    entries: list[tuple[str, object, bool, bool]] = [
        ("Max-RVT", MaxRVTPolicy(), False, True),
        ("ISA-HO", ISAHOPolicy(reassoc_period_s=15), False, True),
        ("Swap-HO", SwapHOPolicy(), False, True),
        ("RA-HO", RAHOPolicy(), False, True),
        ("MCMF-HO", mcmf, False, True),
        ("RH-STG", RHSTGPolicy(), False, True),
    ]
    for key in MAIN_DRL_KEYS:
        tw_mode = "mean" if key == "tra_hgdrl" else "min"
        agent, spec = _load_drl_agent(ckpt_dir, cfg, key, twin_eval_mode=tw_mode)
        if agent is None:
            continue
        if key == "tra_hgdrl":
            pol = _execution(agent, "TRA-HGDRL", barrier, "original")
            entries.append(("TRA-HGDRL", pol, False, True))
        else:
            entries.append((spec["display"], agent, spec["force_only"], spec["traffic_aware"]))
    return entries


def _build_ablation_entries(ckpt_dir: str, cfg: HandoverConfig, barrier="linear"):
    entries = []
    for label, key, mode, risk in [
        ("TRA-HGDRL", "tra_hgdrl", "configured", "original"),
        *CONTROLS,
        ("w/o HGAT", "wo_hgat", "configured", "original"),
        ("w/o Traffic", "wo_traffic", "configured", "original"),
        ("w/o Trigger", "wo_trigger", "configured", "original"),
    ]:
        if mode == barrier:
            continue  # No duplicate control if this is already the configured barrier.
        agent, spec = _load_drl_agent(ckpt_dir, cfg, key, twin_eval_mode="mean")
        if agent is not None:
            policy = _execution(agent, label, barrier if mode == "configured" else mode, risk)
            entries.append((label, policy, spec["force_only"], spec["traffic_aware"]))
    return entries


def _reorder_results(res_dict: dict, canonical_order: list[str] | None = None) -> dict:
    if not canonical_order:
        return res_dict
    ordered = {}
    for k in canonical_order:
        if k in res_dict:
            ordered[k] = res_dict[k]
    for k, v in res_dict.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


def _eval_entries(
    entries: list[tuple[str, object, bool, bool]],
    cfg: HandoverConfig,
    seeds: list[int],
    duration_s: int,
    service_mode: str = "surrogate",
    micro_slots_override: int | None = None,
    title: str = "",
    existing: dict | None = None,
    overwrite: bool = False,
    canonical_order: list[str] | None = None,
) -> dict:
    records = {
        label: evaluation_record(pol, cfg, seeds, duration_s, service_mode, force, traffic, micro_slots_override)
        for label, pol, force, traffic in entries
    }
    out = matching_results(existing, records) if not overwrite else {}
    pending = [e for e in entries if e[0] not in out]
    if not pending:
        if title:
            print(f"[Up-to-date] {title}", flush=True)
        return _reorder_results(out, canonical_order)
    if title:
        print(f"\n=== {title} (evaluating {len(pending)}/{len(entries)} policies) ===", flush=True)
    for label, pol, force_only, traffic_aware in pending:
        t0 = time.perf_counter()
        res = run_policy_episodes(
            pol,
            cfg,
            seeds=seeds,
            duration_s=duration_s,
            service_mode=service_mode,
            force_only_trigger=force_only,
            traffic_aware_trigger=traffic_aware,
            micro_slots_override=micro_slots_override,
        )
        res["evaluation"] = records[label]
        out[label] = res
        m = res["mean"]
        print(
            f"  {label:14s} | HO={m['total_handovers']:6.1f} | PP={m['ping_pong_rate']*100:5.2f}% | "
            f"Out={m['outage_rate']*100:5.2f}% | Drop={m['rt_drop_rate']*100:5.2f}% | "
            f"C5={m.get('rt_drop_cell_cvar05', 0.0)*100:5.2f}% | Del={m['rt_delivered_delay_ms']:4.1f}ms | "
            f"Tput={m['effective_tput_mbps']:5.2f} | Var={m['load_variance']:.3f} | Jain={m['jain_fairness']:.3f} | "
            f"Dec={m['decision_ms_per_step']:.2f}ms ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    return _reorder_results(out, canonical_order)


def _load_existing(path: str, overwrite: bool) -> dict | None:
    if os.path.exists(path) and not overwrite:
        with open(path) as f:
            return json.load(f)
    return None


def _save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)
    print(f"Saved -> {path}", flush=True)


def run_suite_main(ckpt_dir: str, out_dir: str, overwrite: bool = False, barrier: str = "linear") -> None:
    path = os.path.join(out_dir, "suite1_main_600s.json")
    prev = _load_existing(path, overwrite)
    cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=600, num_users=200, input_rate_mbps=28.0)
    seeds = [1001, 1002, 1003, 1004, 1005]
    entries = _build_main_entries(ckpt_dir, cfg, barrier)
    res = _eval_entries(
        entries,
        cfg,
        seeds,
        600,
        title="Suite 1: Main 600s Benchmark (5 seeds, tight_45n, U=200, 28 Mbps)",
        existing=prev.get("results") if prev else None,
        overwrite=overwrite,
        canonical_order=ALL_MAIN_ORDER,
    )
    _save_json(path, {"suite": "main", "seeds": seeds, "duration": 600, "preset": "tight_45n", "num_users": 200, "rate": 28.0, "results": res})


def run_suite_ablation(ckpt_dir: str, out_dir: str, overwrite: bool = False, barrier: str = "linear") -> None:
    path = os.path.join(out_dir, "suite2_ablation_600s.json")
    prev = _load_existing(path, overwrite)
    seeds = [1001, 1002, 1003, 1004, 1005]
    cfg_std = HandoverConfig(constellation_name="tight_45n", episode_duration_s=600, num_users=200, input_rate_mbps=28.0)
    entries_std = _build_ablation_entries(ckpt_dir, cfg_std, barrier)
    res_std = _eval_entries(
        entries_std,
        cfg_std,
        seeds,
        600,
        title="Suite 2a: Ablation Study - Standard (5 seeds, 600s)",
        existing=prev.get("standard") if prev else None,
        overwrite=overwrite,
        canonical_order=ABLATION_ORDER,
    )

    cfg_str = HandoverConfig(
        constellation_name="tight_45n",
        episode_duration_s=600,
        num_users=220,
        input_rate_mbps=32.0,
        shadow_sigma_scale=1.5,
        enable_hotspot_drift=True,
    )
    entries_str = _build_ablation_entries(ckpt_dir, cfg_str, barrier)
    res_str = _eval_entries(
        entries_str,
        cfg_str,
        seeds,
        600,
        title="Suite 2b: Ablation Study - Hotspot Drift + 1.5x Shadowing (5 seeds, 600s)",
        existing=prev.get("stress") if prev else None,
        overwrite=overwrite,
        canonical_order=ABLATION_ORDER,
    )
    _save_json(path, {"suite": "ablation", "seeds": seeds, "standard": res_std, "stress": res_str})


def run_suite_load_sweep(ckpt_dir: str, out_dir: str, overwrite: bool = False, barrier: str = "linear") -> None:
    path = os.path.join(out_dir, "suite3_load_drift_600s.json")
    prev = _load_existing(path, overwrite)
    seeds = [1001, 1002, 1003]
    rates = [20.0, 28.0, 36.0, 44.0]
    by_rate = {}
    prev_rates = prev.get("by_rate", {}) if prev else {}
    for r in rates:
        r_key = str(int(r))
        cfg = HandoverConfig(constellation_name="tight_45n", episode_duration_s=600, num_users=200, input_rate_mbps=r)
        entries = _build_main_entries(ckpt_dir, cfg, barrier)
        by_rate[r_key] = _eval_entries(
            entries,
            cfg,
            seeds,
            600,
            title=f"Suite 3: Load Sweep rate={r:.0f} Mbps (3 seeds, 600s)",
            existing=prev_rates.get(r_key),
            overwrite=overwrite,
            canonical_order=ALL_MAIN_ORDER,
        )

    cfg_drift = HandoverConfig(
        constellation_name="tight_45n",
        episode_duration_s=600,
        num_users=220,
        input_rate_mbps=32.0,
        enable_hotspot_drift=True,
    )
    entries_d = _build_main_entries(ckpt_dir, cfg_drift, barrier)
    res_drift = _eval_entries(
        entries_d,
        cfg_drift,
        seeds,
        600,
        title="Suite 3b: Hotspot Drift (U=220, 32 Mbps, 3 seeds, 600s)",
        existing=prev.get("hotspot_drift") if prev else None,
        overwrite=overwrite,
        canonical_order=ALL_MAIN_ORDER,
    )
    _save_json(path, {"suite": "load_sweep", "seeds": seeds, "rates": rates, "by_rate": by_rate, "hotspot_drift": res_drift})


def run_suite_robustness(ckpt_dir: str, out_dir: str, overwrite: bool = False, barrier: str = "linear") -> None:
    path = os.path.join(out_dir, "suite4_robustness_600s.json")
    prev = _load_existing(path, overwrite)
    seeds = [1001, 1002, 1003]
    shadow_scales = [0.67, 1.0, 1.5, 2.0]
    by_shadow = {}
    prev_sh = prev.get("by_shadow", {}) if prev else {}
    for sc in shadow_scales:
        sc_key = f"{sc:.2f}"
        cfg = HandoverConfig(
            constellation_name="tight_45n",
            episode_duration_s=600,
            num_users=200,
            input_rate_mbps=28.0,
            shadow_sigma_scale=sc,
        )
        entries = _build_main_entries(ckpt_dir, cfg, barrier)
        by_shadow[sc_key] = _eval_entries(
            entries,
            cfg,
            seeds,
            600,
            title=f"Suite 4a: Shadowing scale={sc:.2f}x (3 seeds, 600s)",
            existing=prev_sh.get(sc_key),
            overwrite=overwrite,
            canonical_order=ALL_MAIN_ORDER,
        )

    tau_hos = [0.0, 15.0, 30.0, 50.0]
    by_tau = {}
    prev_tau = prev.get("by_tau", {}) if prev else {}
    for tau in tau_hos:
        t_key = str(int(tau))
        cfg = HandoverConfig(
            constellation_name="tight_45n",
            episode_duration_s=600,
            num_users=200,
            input_rate_mbps=28.0,
            tau_ho_ms=tau,
        )
        entries = _build_main_entries(ckpt_dir, cfg, barrier)
        by_tau[t_key] = _eval_entries(
            entries,
            cfg,
            seeds,
            600,
            title=f"Suite 4b: Interruption tau_HO={tau:.0f} ms (3 seeds, 600s)",
            existing=prev_tau.get(t_key),
            overwrite=overwrite,
            canonical_order=ALL_MAIN_ORDER,
        )

    _save_json(
        path,
        {
            "suite": "robustness",
            "seeds": seeds,
            "shadow_scales": shadow_scales,
            "by_shadow": by_shadow,
            "tau_hos": tau_hos,
            "by_tau": by_tau,
        },
    )


def run_suite_constellation(ckpt_dir: str, out_dir: str, overwrite: bool = False, barrier: str = "linear") -> None:
    path = os.path.join(out_dir, "suite5_constellation_600s.json")
    prev = _load_existing(path, overwrite)
    seeds = [1001, 1002, 1003]
    presets = ["tight_45n", "standard_47n", "dense_35n"]
    by_preset = {}
    prev_pr = prev.get("by_preset", {}) if prev else {}
    for pr in presets:
        cfg = HandoverConfig(constellation_name=pr, episode_duration_s=600, num_users=200, input_rate_mbps=28.0)
        entries = _build_main_entries(ckpt_dir, cfg, barrier)
        by_preset[pr] = _eval_entries(
            entries,
            cfg,
            seeds,
            600,
            title=f"Suite 5: Constellation Generalization preset={pr} (3 seeds, 600s)",
            existing=prev_pr.get(pr),
            overwrite=overwrite,
            canonical_order=ALL_MAIN_ORDER,
        )
    _save_json(path, {"suite": "constellation", "seeds": seeds, "presets": presets, "by_preset": by_preset})


def _instantiate_closed_loop_policy(spec: tuple, cfg: HandoverConfig):
    """Instantiate a closed-loop policy from a pickle-safe worker spec."""
    label, kind, src_dir, key, twin_mode, barrier, force_only, traffic_aware, risk = spec
    if kind == "trad":
        if key == "Max-RVT":
            pol = MaxRVTPolicy()
        elif key == "ISA-HO":
            pol = ISAHOPolicy(reassoc_period_s=15)
        elif key == "Swap-HO":
            pol = SwapHOPolicy()
        elif key == "RA-HO":
            pol = RAHOPolicy()
        elif key == "MCMF-HO":
            pol = MCMFAtomicPolicy()
            pol.name = "MCMF-HO"
        elif key == "RH-STG":
            pol = RHSTGPolicy()
        else:
            raise ValueError(f"Unknown traditional policy key: {key}")
        return pol, force_only, traffic_aware

    agent, _ = _load_drl_agent(src_dir, cfg, key, twin_eval_mode=twin_mode)
    if agent is None:
        return None, force_only, traffic_aware
    pol = _execution(agent, label, barrier, risk)
    return pol, force_only, traffic_aware


def _eval_closed_loop_worker(
    spec: tuple,
    cfg_kwargs: dict,
    seeds: list[int],
    duration_s: int,
    threads: int,
    service_mode: str,
) -> tuple[str, dict | None, float]:
    """Top-level spawn-safe worker evaluating one policy in the real 2 ms MAPPO closed-loop."""
    torch.set_num_threads(max(1, int(threads)))
    label = spec[0]
    cfg = HandoverConfig(**cfg_kwargs)
    pol, force_only, traffic_aware = _instantiate_closed_loop_policy(spec, cfg)
    if pol is None:
        return label, None, 0.0
    record = evaluation_record(pol, cfg, seeds, duration_s, service_mode, force_only, traffic_aware)
    t0 = time.perf_counter()
    res = run_policy_episodes(
        pol,
        cfg,
        seeds=seeds,
        duration_s=duration_s,
        service_mode=service_mode,
        force_only_trigger=force_only,
        traffic_aware_trigger=traffic_aware,
        micro_slots_override=None,
    )
    res["evaluation"] = record
    return label, res, time.perf_counter() - t0


def _build_closed_loop_specs(ckpt_dir: str, ft_ckpt_dir: str | None = None, barrier: str = "linear"):
    """Worker specs include explicit barrier and risk settings, also used for cache checks."""
    specs = [(key, "trad", "", key, "min", None, False, True, "original") for key in ALL_MAIN_ORDER[:6]]
    main = [
        ("MAPPO-HO", "mappo_ho", "min", None),
        ("Hyst-MADQN", "hyst_madqn", "min", None),
        ("Cell-RL", "cell_rl", "min", None),
        ("MA-HGDQN", "ma_hgdqn", "min", None),
        ("TRA-HGDRL", "tra_hgdrl", "mean", barrier),
        ("MA-HGDQN+Coord", "ma_hgdqn", "min", barrier),
    ]

    def add(directory, label, key, twin, mode, risk="original"):
        if os.path.exists(os.path.join(directory, f"{key}.pt")):
            specs.append((label, "drl", directory, key, twin, mode, False, True, risk))

    for label, key, twin, mode in main:
        add(ckpt_dir, label, key, twin, mode)
    for label, key, mode, risk in CONTROLS:
        if mode == barrier:
            continue
        name = "TRA-HGDRL(w/o Coord)" if label == "w/o Coord" else label
        add(ckpt_dir, name, key, "mean", barrier if mode == "configured" else mode, risk)
    if ft_ckpt_dir:
        for label, key, twin, mode in main:
            add(ft_ckpt_dir, label + " (CL-FT)", key, twin, mode)
        add(ft_ckpt_dir, "TRA-HGDRL(w/o Coord, CL-FT)", "tra_hgdrl", "mean", None)
    return specs, [sp[0] for sp in specs]


def run_suite_closed_loop(
    ckpt_dir: str,
    out_dir: str,
    overwrite: bool = False,
    ft_ckpt_dir: str | None = None,
    duration_s: int = 120,
    seeds: list[int] | None = None,
    workers: int = 1,
    threads: int = 1,
    barrier: str = "adaptive",
    service_mode: str = DEFAULT_CLOSED_LOOP_MODE,
) -> None:
    if service_mode not in CLOSED_LOOP_NAMES:
        raise ValueError(f"Unsupported closed-loop scheduler {service_mode}")
    path = os.path.join(out_dir, "suite6_mappo_closed_loop.json")
    prev = _load_existing(path, overwrite)
    seeds = list(seeds) if seeds is not None else [1001, 1002, 1003, 1004, 1005]
    duration_s = int(duration_s)
    cfg_kwargs = dict(constellation_name="tight_45n", episode_duration_s=duration_s, num_users=200, input_rate_mbps=28.0)

    specs, order_s6 = _build_closed_loop_specs(ckpt_dir, ft_ckpt_dir, barrier)
    cfg = HandoverConfig(**cfg_kwargs)
    micro_slots = cfg.slots_per_macro
    scheduler_path = getattr(cfg, service_mode + "_ckpt")
    scheduler_hash = file_digest(scheduler_path)
    scheduler_name = CLOSED_LOOP_NAMES[service_mode]
    candidates = prev.get("results", {}) if prev else {}
    records = {}
    for sp in specs:
        if sp[0] in candidates:
            pol, force, traffic = _instantiate_closed_loop_policy(sp, cfg)
            records[sp[0]] = evaluation_record(pol, cfg, seeds, duration_s, service_mode, force, traffic)
    existing = matching_results(candidates, records)
    pending = [sp for sp in specs if sp[0] not in existing]
    title = (
        f"Suite 6: Frozen Chapter 3 {scheduler_name} 2ms Closed-Loop "
        f"({len(seeds)} seeds, {duration_s}s, FULL {micro_slots} slots/s, workers={workers})"
    )

    def _build_payload(cur_res: dict) -> dict:
        return {
            "suite": "closed_loop",
            "barrier": barrier,
            "service_mode": service_mode,
            "scheduler": scheduler_name,
            "scheduler_checkpoint": scheduler_path,
            "scheduler_sha256": scheduler_hash,
            "seeds": seeds,
            "duration": duration_s,
            "warmup_exclude_s": 10,
            "micro_slots_per_s": micro_slots,
            "zero_shot_ckpt_dir": ckpt_dir,
            "ft_ckpt_dir": ft_ckpt_dir,
            "results": _reorder_results(cur_res, order_s6),
        }

    def _log_row(label: str, res: dict, elapsed: float) -> None:
        m = res["mean"]
        pw_drop = m.get("post_warmup_rt_drop_rate", m["rt_drop_rate"]) * 100.0
        print(
            f"  {label:27s} | HO={m['total_handovers']:6.1f} | PP={m['ping_pong_rate']*100:5.2f}% | "
            f"Out={m['outage_rate']*100:5.2f}% | Drop={m['rt_drop_rate']*100:5.2f}% (PW={pw_drop:5.2f}%) | "
            f"C5={m.get('rt_drop_cell_cvar05', 0.0)*100:5.2f}% | Tput={m['effective_tput_mbps']:5.2f} | "
            f"Var={m['load_variance']:.2f} | Jain={m['jain_fairness']:.3f} ({elapsed:.1f}s)",
            flush=True,
        )

    if not pending:
        print(f"[Up-to-date] {title}", flush=True)
        _save_json(path, _build_payload(existing))
        return

    print(f"\n=== {title} (evaluating {len(pending)}/{len(specs)} policies) ===", flush=True)
    out = dict(existing)
    if int(workers) > 1 and len(pending) > 1:
        worker_threads = max(1, int(threads))
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futs = {
                pool.submit(_eval_closed_loop_worker, sp, cfg_kwargs, seeds, duration_s, worker_threads, service_mode): sp[0]
                for sp in pending
            }
            for fut in as_completed(futs):
                label, res, elapsed = fut.result()
                if res is not None:
                    out[label] = res
                    _log_row(label, res, elapsed)
                    _save_json(path, _build_payload(out))
    else:
        for sp in pending:
            label, res, elapsed = _eval_closed_loop_worker(sp, cfg_kwargs, seeds, duration_s, threads, service_mode)
            if res is not None:
                out[label] = res
                _log_row(label, res, elapsed)
                _save_json(path, _build_payload(out))

    _save_json(path, _build_payload(out))


SUITE_MAP = {
    "main": run_suite_main,
    "ablation": run_suite_ablation,
    "load_sweep": run_suite_load_sweep,
    "robustness": run_suite_robustness,
    "constellation": run_suite_constellation,
    "closed_loop": run_suite_closed_loop,
}


def main():
    parser = argparse.ArgumentParser(description="Run Chapter 4 paper evaluation suites")
    parser.add_argument("--barrier", choices=["off", "linear", "smooth", "adaptive"], default="adaptive")
    parser.add_argument("--suites", nargs="+", default=["all"], choices=["all"] + list(SUITE_MAP.keys()))
    parser.add_argument("--ckpt-dir", type=str, default="handover/checkpoints_paper")
    parser.add_argument(
        "--ft-ckpt-dir",
        type=str,
        default=None,
        help="Optional closed-loop fine-tuned checkpoint directory evaluated alongside zero-shot models in Suite 6",
    )
    parser.add_argument("--closed-loop-scheduler", choices=tuple(CLOSED_LOOP_NAMES), default=DEFAULT_CLOSED_LOOP_MODE,
                        help="Frozen scheduler shared by every method in Suite 6 (default: mappo_coop)")
    parser.add_argument("--closed-loop-duration", type=int, default=120, help="Suite 6 episode duration in seconds (default: 120)")
    parser.add_argument("--closed-loop-seeds", nargs="+", type=int, default=[1001, 1002, 1003, 1004, 1005])
    parser.add_argument("--closed-loop-workers", type=int, default=1, help="Parallel worker processes for Suite 6 evaluation")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    args.out_dir = args.out_dir or paper_results_dir(args.closed_loop_scheduler)
    os.makedirs(args.out_dir, exist_ok=True)
    selected = list(SUITE_MAP.keys()) if "all" in args.suites else args.suites
    for s in selected:
        if s == "closed_loop":
            run_suite_closed_loop(
                args.ckpt_dir,
                args.out_dir,
                overwrite=args.overwrite,
                ft_ckpt_dir=args.ft_ckpt_dir,
                duration_s=args.closed_loop_duration,
                seeds=args.closed_loop_seeds,
                workers=args.closed_loop_workers,
                threads=args.threads,
                service_mode=args.closed_loop_scheduler,
                barrier=args.barrier,
            )
        else:
            SUITE_MAP[s](args.ckpt_dir, args.out_dir, overwrite=args.overwrite, barrier=args.barrier)


if __name__ == "__main__":
    main()
