"""Service feedback experiment. Development selection and one locked paired check."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import torch

from handover.eval_cache import evaluation_record, file_digest
from handover.eval_rt_cost import summarize, SCENES
from handover.rt_cost import FrozenRTAgent
from handover.train_rt_cost import run_episode, save_json, scenario
from handover.train_rt_feedback import CKPTS, PILOT, train, verify_heads

# (checkpoint, risk functional, penalty coefficient). Legacy F is excess, G/H use full CVaR.
SCREEN = {"B": ("pilot", "B", 0.), "D": ("pilot", "D", 2.8),
          "F": ("pilot", "F", 1.), "G": ("pilot", "G", 2.8)}
CONTROLS = {**SCREEN, "P-D": ("proxy", "D", 2.8), "M-D": ("mixed", "D", 2.8),
            "S-D": ("feedback", "D", 2.8), "S-G": ("feedback", "G", 2.8),
            "S-H": ("feedback", "H", 2.8)}
SEEDS = {"smoke": [54000], "dev": [54001, 54002, 54003], "confirm": list(range(55001, 55006))}
DROP, P95, C5, PEAK = "rt_drop_rate", "rt_drop_cell_p95", "rt_drop_cell_cvar05", "rt_drop_step_cvar10"
TP = "effective_tput_mbps"


def prepare(root, smoke):
    cfg = scenario("standard", 600)
    agent = FrozenRTAgent(cfg, CKPTS)
    agent.load(PILOT)
    stamp = evaluation_record(agent.base, cfg, [], 600, "mappo_local", False, True)
    original = json.loads((PILOT.parent / "confirm/summary.json").read_text())["identity"]
    identity = dict(base_sha256=agent.base.checkpoint_sha256, scheduler_sha256=stamp["scheduler_sha256"],
                    head_sha256=file_digest(PILOT))
    if any(original[k] != v for k, v in identity.items()):
        raise ValueError("The pilot head, reward model or MAPPO scheduler differs from da4ba33")
    protocol = dict(**identity, code_sha256=stamp["code_sha256"], gamma=cfg.gamma,
                    smoke=smoke, torch=str(torch.__version__), tail=.2, barrier="adaptive", twin="mean")
    manifest = root / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Run identity changed. Keep existing files and choose a fresh OUT_DIR.")
    else:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError("Refusing to mix an existing directory with a new experiment")
        save_json(manifest, protocol)
    return protocol


def evaluate_one(path, spec, scene, duration, seed):
    torch.set_num_threads(1)
    arm, mode, weight = spec
    cfg = scenario(scene, duration)
    agent = FrozenRTAgent(cfg, CKPTS, mode, weight, feedback=arm == "feedback")
    agent.load(path)
    return run_episode(agent, cfg, seed, "mappo_local" if scene == "closed" else "surrogate")


def failures(rows):
    """Exploratory guardrails on paired means. Not a significance test."""
    reasons = []
    for scene, row in rows.items():
        d = {k: v["mean"] for k, v in row["delta_vs_B"].items()}
        if d[TP] < -.05:
            reasons.append(f"{scene} 吞吐")
        if scene == "closed":
            for key, name in ((DROP, "RT"), (C5, "C5"), (PEAK, "尖峰")):
                if d[key] >= 0:
                    reasons.append(f"闭环 {name}")
            if d[P95] > .001:
                reasons.append("闭环 P95")
        elif d[DROP] > .001 or d[C5] > .001:
            reasons.append(f"{scene} RT/C5")
    return reasons


def choose(results):
    passed = [k for k in results if k != "B" and not failures(results[k])]
    return min(passed, key=lambda k: (results[k]["closed"]["mean"][C5],
                                       results[k]["closed"]["mean"][PEAK], k), default=None)


def write_report(folder, data):
    lines = ["# 第四章服务反馈实验", "", f"阶段 {data['stage']}，配对种子 {data['seeds']}。", "",
             data["decision"], "",
             "B 为原始风险中性方案。D/F/G 使用已发布风险头。P、M、S 依次表示新代理、混合回放、混合回放加服务反馈。"
             "D 为完整右尾，F 为业务加权超额右尾，G 为业务加权完整右尾，H 在 G 的基础上将服务间隔纳入权重。",
             "", "C5 为最差 5% 小区丢包均值。尖峰为最差 10% 宏步的全网丢包均值。"
             "差值为本组减 B，丢包差以百分点计。配对 t 区间未做多重校正。"]
    for scene in SCENES:
        lines.extend(["", f"## {scene} · {data['durations'][scene]} s", "",
                      "| 组 | Mbps | RT % | P95 % | C5 % | 尖峰 % | 断链 % | 切换 | 乒乓 % | 匹配变化 % |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label, scenes in data["results"].items():
            row = scenes[scene]
            m = row["mean"]
            pct = [f"{100*m[k]:.3f}" for k in (DROP, P95, C5, PEAK, "outage_rate")]
            lines.append(f"| {label} | {m[TP]:.3f} | " + " | ".join(pct)
                         + f" | {m['total_handovers']:.1f} | {100*m['ping_pong_rate']:.2f} | {100*row['match_change']:.2f} |")
        lines.extend(["", "| 相对 B | RT | C5 | 尖峰 | 吞吐 Mbps |", "|---|---:|---:|---:|---:|"])
        for label, scenes in data["results"].items():
            if label == "B":
                continue
            cols = []
            for k in (DROP, C5, PEAK, TP):
                d = scenes[scene]["delta_vs_B"][k]
                scale = 1 if k == TP else 100
                ci = d["ci95"]
                suffix = f" [{scale*ci[0]:+.3f}, {scale*ci[1]:+.3f}]" if ci else ""
                cols.append(f"{scale*d['mean']:+.3f}" + suffix)
            lines.append(f"| {label} | " + " | ".join(cols) + " |")
    lines.extend(["", "## 预设筛选项", ""])
    for label, issues in data["failures"].items():
        lines.append(f"- {label}　" + ("、".join(issues) if issues else "均值满足门槛"))
    lines.extend(["", "原始逐种子数据、校准和各消融组的配对差见 summary.json。仅独立复核用于评估泛化。"])
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


def evaluate(root, protocol, stage, workers):
    full = stage != "screen"
    hashes = {"pilot": protocol["head_sha256"]}
    if full:
        hashes.update(verify_heads(root, protocol))
    labels = list(CONTROLS if full else SCREEN)
    phase = "smoke" if protocol["smoke"] else ("confirm" if stage == "confirm" else "dev")
    seeds = SEEDS[phase]
    durations = dict(standard=600, stress=600, closed=120)
    if phase == "smoke":
        durations = dict(standard=10, stress=10, closed=2)
    if stage == "confirm":
        prior = json.loads((root / "pilot" / "summary.json").read_text())
        if (prior["stage"] != "pilot" or prior["protocol"] != protocol or prior["hashes"] != hashes
                or prior["selected"] != choose(prior["results"])):
            raise ValueError("Invalid development selection")
        if not prior["selected"]:
            print("No candidate passed. Retaining B without opening the holdout.")
            return
        labels = ["B", prior["selected"]]
    cases = root / f"cases-{phase}"
    cases.mkdir(exist_ok=True)
    jobs, done = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label in labels:
            spec = CONTROLS[label]
            arm = spec[0]
            path = PILOT if arm == "pilot" else root / "fit" / f"{arm}.pt"
            for scene in SCENES:
                for seed in seeds:
                    key = (label, scene, seed)
                    info = dict(protocol=protocol, label=label, spec=list(spec), sha256=hashes[arm],
                                duration=durations[scene], scene=scene, seed=seed)
                    file = cases / f"{scene}-{label}-{seed}.json"
                    if file.exists():
                        saved = json.loads(file.read_text())
                        if saved["info"] != info or saved["case"]["seed"] != seed:
                            raise ValueError(f"Conflicting result {file}")
                        done[key] = saved["case"]
                    else:
                        fut = pool.submit(evaluate_one, path, spec, scene, durations[scene], seed)
                        jobs[fut] = key, file, info
        total = len(done) + len(jobs)
        print(f"{stage} cached={len(done)}/{total}", flush=True)
        for fut in as_completed(jobs):
            key, file, info = jobs[fut]
            done[key] = fut.result()
            save_json(file, dict(info=info, case=done[key]))
            print(f"{stage} {len(done)}/{total} {key}", flush=True)
    results = {}
    for label in labels:
        results[label] = {}
        for scene in SCENES:
            cases_l = [done[label, scene, seed] for seed in seeds]
            reference = [done["B", scene, seed] for seed in seeds]
            results[label][scene] = summarize(cases_l, reference)
    contrasts = {}
    for a, b in (("G", "D"), ("M-D", "P-D"), ("S-D", "M-D"), ("S-G", "S-D"), ("S-H", "S-G")):
        if a in results and b in results:
            contrasts[f"{a} minus {b}"] = {
                scene: summarize(results[a][scene]["cases"], results[b][scene]["cases"])["delta_vs_B"]
                for scene in SCENES}
    selected = None
    if stage == "smoke":
        decision = "仅检查工程流程，不选型。"
    elif stage == "screen":
        decision = "仅复用原权重进行对照。完整开发集评估后统一筛选。"
    elif stage == "pilot":
        selected = choose(results)
        decision = f"锁定 {selected}，等待独立复核。" if selected else "没有候选通过，保留 B。"
    else:
        selected = labels[1]
        decision = (f"{selected} 未复现开发集门槛，保留 B。" if failures(results[selected])
                    else f"{selected} 在复核集满足均值门槛。请结合配对区间判断稳定性。")
    data = dict(stage=stage, protocol=protocol, seeds=seeds, durations=durations,
                controls={k: CONTROLS[k] for k in labels}, hashes=hashes, results=results,
                contrasts=contrasts, selected=selected, decision=decision,
                failures={k: failures(results[k]) for k in labels if k != "B" and stage != "smoke"})
    folder = root / stage
    folder.mkdir(exist_ok=True)
    save_json(folder / "summary.json", data)
    write_report(folder, data)
    print(decision, folder / "REPORT.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "screen", "train", "pilot", "confirm", "all"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    torch.set_num_threads(1)
    root = args.out
    protocol = prepare(root, args.stage == "smoke")
    if args.stage in ("screen", "all"):
        evaluate(root, protocol, "screen", args.workers)
    if args.stage in ("smoke", "train", "pilot", "all"):
        train(root, protocol)
    if args.stage in ("smoke", "pilot", "all"):
        evaluate(root, protocol, "smoke" if args.stage == "smoke" else "pilot", args.workers)
    if args.stage in ("confirm", "all"):
        evaluate(root, protocol, "confirm", args.workers)


if __name__ == "__main__":
    main()
