"""Paired B/C/D/E/F validation with a locked, separately invoked confirmation run."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
import torch

from handover.eval_cache import evaluation_record, file_digest
from handover.rt_cost import FrozenRTAgent, MODES
from handover.train_rt_cost import run_episode, save_json, scenario


METRICS = ("rt_drop_rate", "rt_drop_cell_p95", "rt_drop_cell_cvar05", "rt_drop_step_cvar10",
           "effective_tput_mbps", "total_handovers", "outage_rate", "ping_pong_rate", "load_variance")
SCENES = ("standard", "stress", "closed")


def evaluate_one(job):
    torch.set_num_threads(1)
    root, ckpt_dir, protocol, scene, mode, weight, seed = job
    cfg = scenario(scene, protocol["durations"][scene])
    agent = FrozenRTAgent(cfg, ckpt_dir, mode, weight, protocol["tail"])
    agent.load(root / "rt_cost.pt")
    run = run_episode(agent, cfg, seed, "mappo_local" if scene == "closed" else "surrogate")
    return run


def summarize(cases, baseline):
    if [x["seed"] for x in cases] != [x["seed"] for x in baseline]:
        raise ValueError("Paired comparison requires identical seed ordering")
    n = len(cases)
    mean, deltas = {}, {}
    for key in METRICS:
        x = np.array([c["metrics"][key] for c in cases])
        diff = x - np.array([c["metrics"][key] for c in baseline])
        mean[key] = float(x.mean())
        center = float(diff.mean())
        half = float(student_t.ppf(.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        deltas[key] = dict(mean=center, ci95=[center-half, center+half] if n > 1 else None,
                           per_seed=diff.tolist())
    triggers = sum(x["triggers"] for x in cases)
    return dict(mean=mean, delta_vs_B=deltas, triggers=triggers,
                raw_change=sum(x["changed_raw"] for x in cases) / max(1, triggers),
                match_change=sum(x["changed_match"] for x in cases) / max(1, triggers),
                cases=cases)


def shortlist(results):
    """Predeclared screening only. Do not call on test results or smoke runs."""
    eligible = []
    for label, rows in results.items():
        if label == "B":
            continue
        def delta(scene, key):
            return rows[scene]["delta_vs_B"][key]["mean"]
        # Improvements must include both service models. Use no test observations.
        if not all(delta(scene, key) < 0 for scene in ("standard", "closed")
                   for key in ("rt_drop_rate", "rt_drop_cell_p95", "rt_drop_cell_cvar05")):
            continue
        if any(delta(scene, "rt_drop_rate") > 0.001 or delta(scene, "rt_drop_cell_cvar05") > 0.001
               or delta(scene, "effective_tput_mbps") < -0.05 for scene in SCENES):
            continue
        eligible.append(label)
    return sorted(eligible, key=lambda label: results[label]["closed"]["mean"]["rt_drop_cell_cvar05"])


def write_report(folder, payload):
    lines = ["# 第四章 RT 代价头对照", "",
             "模式 " + payload["phase"] + "，种子 " + str(payload["seeds"]) + "。三组场景共用一份收益权重和一份代价权重。",
             "", "B 为零惩罚，C 为均值，D 为完整右尾，E 为右尾减均值，F 为业务加权的右尾减均值。"
             "变化率在各自轨迹的同一状态上与 B 比较。C5 指最差 5% 小区的平均丢包率。"]
    for scene in SCENES:
        seconds = payload["protocol"]["durations"][scene]
        lines.extend(["", f"## {scene} · {seconds} s", "",
                      "| 组别 | 吞吐 Mbps | 丢包 % | P95 % | C5 % | 切换 | 断链 % | 匹配变化 % | C5 与 B 之差及配对 95% 区间 pp |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label, rows in payload["results"].items():
            row = rows[scene]
            m = row["mean"]
            d = row["delta_vs_B"]["rt_drop_cell_cvar05"]
            ci = d["ci95"]
            interval = f"[{100*ci[0]:.3f}, {100*ci[1]:.3f}]" if ci else "仅冒烟"
            lines.append(f"| {label} | {m['effective_tput_mbps']:.3f} | {100*m['rt_drop_rate']:.3f} | "
                         f"{100*m['rt_drop_cell_p95']:.3f} | {100*m['rt_drop_cell_cvar05']:.3f} | "
                         f"{m['total_handovers']:.1f} | {100*m['outage_rate']:.3f} | "
                         f"{100*row['match_change']:.2f} | {100*d['mean']:+.3f} {interval} |")
    lines.extend(["", "## 判定", "", payload["decision"], "",
                  "区间按配对种子差值计算，未做多重检验校正。验证集仅筛选参数。量化校准和逐种子指标见 summary.json。"])
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


def evaluate(args):
    torch.set_num_threads(1)
    root = args.out
    model_path = root / "rt_cost.pt"
    train = json.loads((root / "train.json").read_text())
    cfg = scenario("standard", 600)
    probe = FrozenRTAgent(cfg, args.ckpt_dir)
    saved = probe.load(model_path)
    if saved["protocol"] != train["protocol"] or saved["epoch"] != train["best_epoch"]:
        raise ValueError("Cost head does not match training manifest")
    stamp = evaluation_record(probe.base, cfg, [], 600, "mappo_local", False, True)
    if train["protocol"]["code_sha256"] != stamp["code_sha256"]:
        raise ValueError("Code changed after training. Use the original code and model together.")
    identity = dict(base_sha256=probe.base.checkpoint_sha256, head_sha256=file_digest(model_path),
                    scheduler_sha256=stamp["scheduler_sha256"], code_sha256=stamp["code_sha256"],
                    tail=0.20, barrier="adaptive", twin="mean")
    phase = args.phase
    controls = {"B": ("B", 0.0)}
    if phase == "confirm":
        val = json.loads((root / "validate" / "summary.json").read_text())
        if val["phase"] != "validate" or val["identity"] != identity or not val["selected"]:
            raise ValueError("No eligible validation candidate with matching model and code. Keep B.")
        label = val["selected"]
        controls[label] = tuple(val["controls"][label])
        seeds = list(range(8106, 8111))
        durations = dict(standard=600, stress=600, closed=120)
    else:
        seeds = [9001] if phase == "smoke" else [9001, 9002]
        durations = dict(standard=12, stress=12, closed=2) if phase == "smoke" else dict(
            standard=600, stress=600, closed=60)
        weights = [1.0] if phase == "smoke" else args.weights
        for mode in MODES:
            if mode != "B":
                for w in weights:
                    controls[f"{mode}-{w}"] = (mode, w)
    protocol = dict(**identity, durations=durations, phase=phase, seeds=seeds)
    folder = root / phase
    folder.mkdir(parents=True, exist_ok=True)
    pending = {}
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for label, (mode, weight) in controls.items():
            for scene in SCENES:
                for seed in seeds:
                    meta = dict(protocol=protocol, scene=scene, mode=mode, weight=weight, seed=seed)
                    digest = sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
                    path = folder / f"{scene}_{label}_{seed}.json"
                    key = (label, scene, seed)
                    if path.exists():
                        prior = json.loads(path.read_text())
                        if prior.get("sha256") == digest and prior.get("case", {}).get("seed") == seed:
                            completed[key] = prior["case"]
                            continue
                    job = (root, args.ckpt_dir, protocol, scene, mode, weight, seed)
                    pending[pool.submit(evaluate_one, job)] = (key, path, meta, digest)
        total = len(pending) + len(completed)
        for fut in as_completed(pending):
            key, path, meta, digest = pending[fut]
            case = fut.result()
            completed[key] = case
            save_json(path, dict(sha256=digest, job=meta, case=case))
            print(f"[{len(completed)}/{total}] {key} RT={100*case['metrics']['rt_drop_rate']:.3f}%", flush=True)
    results = {}
    for label in controls:
        results[label] = {}
        for scene in SCENES:
            case = [completed[label, scene, seed] for seed in seeds]
            ref = [completed["B", scene, seed] for seed in seeds]
            results[label][scene] = summarize(case, ref)
    eligible = shortlist(results) if phase == "validate" else []
    selected = eligible[0] if eligible else None
    if phase == "smoke":
        decision = "仅检查读写、匹配与两类服务流程，本次数据不参与选型。"
    elif phase == "confirm":
        selected = next(k for k in controls if k != "B")
        decision = f"锁定验证组 {selected} 与 B 对照。按配对结果报告，不在这批种子上重新调参。"
    elif selected:
        decision = f"候选 {selected} 通过验证筛选，尚需独立复核。"
    else:
        decision = "没有候选通过预设筛选，保留 B，暂停联合微调。"
    payload = dict(phase=phase, seeds=seeds, identity=identity, protocol=protocol, controls=controls,
                   results=results, eligible=eligible, selected=selected, decision=decision)
    save_json(folder / "summary.json", payload)
    write_report(folder, payload)
    print(decision, folder / "REPORT.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-dir", type=Path, default=Path("handover/checkpoints_paper"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phase", choices=["smoke", "validate", "confirm"], default="validate")
    p.add_argument("--weights", nargs="+", type=float, default=[0.25, 1.0, 2.8])
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.workers < 1 or any(w <= 0 or not math.isfinite(w) for w in args.weights):
        p.error("workers and weights must be positive and finite")
    evaluate(args)


if __name__ == "__main__":
    main()
