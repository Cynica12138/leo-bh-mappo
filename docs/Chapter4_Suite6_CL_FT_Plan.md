# 第四章 Suite 6 真实 2 ms MAPPO 闭环适配与评测方案（Mac mini 运行指南）

> **定位**：在不改动现有 Suite 1–5 成果（`handover/checkpoints_paper/` 与 `handover/results/paper/` 保持只读不动）的前提下，面向 **Suite 6（挂载第 3 章冻结 `MAPPO-APG-Local`、精确 500 slots/s × 2 ms 闭环）** 落地 **方案 A（同预算真实闭环微调）+ 方案 C（120 s × 5 种子 + 稳态 post-warmup 评测协议）**。

---

## 1. 问题诊断摘要（为什么零样本迁移存在差距）

通过本地逐秒、逐特征诊断（seed 1001–1003，`mappo_local` vs `surrogate`）定位到三点核心原因：

1. **代理模型到真实 2 ms MAPPO 的状态分布偏移（Sim-to-Real Shift）**：
   - 在真实 3D Bessel 同频干扰下，部分邻波束并发小区瞬时干扰显著高于平滑代理，导致卫星归一化负载 $\rho$ 中位数从 `0.85` 升至 `3.47`（P95 从 `2.46` 升至 `16.05`）、单小区峰值负载 $\zeta$ P95 从 `3.6` 升至 `43.4`；
   - 仅在代理环境训练的 DRL 策略进入未见过的特征尾部区域，选星偏保守（seed 1003 上 `TRA-HGDRL` 仅切 `139` 次，而对 $\rho$ 线性敏感的 `MCMF-HO` 切 `193` 次）。
2. **训练期未开启协同匹配（导致保守切换偏好）**：
   - 原代理训练期采用独立非协同选星（`atomic_batch=False`），高负载切换常触发准入拒绝惩罚；而在部署期 `TRA-HGDRL` 走 `CoordinatedValuePolicy`（原子换位，零拒绝），导致策略在真实闭环里未能充分利用原子协同腾挪。
3. **旧版 30 s × 3 种子窗口过短**：
   - 前 10 s 所有策略仅执行相同强制切换（丢包完全一致），有效对比仅剩 20 s（不足单星 153 s 过境周期的 1/7），种间标准差高达 `±3.5–7.0 pp`。

---

## 2. 本次已落地的代码升级（已通过本地单元测试）

| 模块 | 文件 | 核心改动 |
| :--- | :--- | :--- |
| **稳态指标统计** | [`handover/dynamic_env.py`](../handover/dynamic_env.py) | 在不改变任何既有全时段指标的前提下，新增 `post_warmup_*` 指标（排除前 `10 s` 共同预热段），同步统计稳态 HO、乒乓率、中断率、RT 丢包、P95、CVaR@5%、吞吐与负载方差 |
| **协同探索采样** | [`handover/coordination.py`](../handover/coordination.py) | 为 `CoordinatedValuePolicy` 新增 `select_actions_with_obs(..., rng)`，支持硬容量可行的 $\varepsilon$-探索，并记录 MCMF 实际执行的离散动作 |
| **真实闭环微调** | [`handover/train.py`](../handover/train.py)、[`handover/mappo_ho.py`](../handover/mappo_ho.py)、[`handover/replay_buffer.py`](../handover/replay_buffer.py) | 新增 `--service-mode mappo_local`、`--init-ckpt-dir`、`--surrogate-mix-frac 0.30`（混合 30% 代理样本防灾难性遗忘）、`--coord-train`、`--cvar-warmup-frac 0.0`、`--train-seed-offset`；自动执行 `ep=0` 零样本验证锚点（保证绝不保存退化权重）；内置代码级断言禁止训练种子与测试种子 `1001–1005` 或验证种子重叠 |
| **Suite 6 升级评测** | [`handover/run_paper_experiments.py`](../handover/run_paper_experiments.py) | 默认升级至 **`120 s × 5 种子（1001–1005）`**；支持 `--ft-ckpt-dir` 同场评测 **传统 6 法 + 零样本 DRL + 闭环微调 DRL（`CL-FT`）**；支持 `--closed-loop-workers` 多进程并行与逐算法原子落盘断点续跑 |
| **闭环对比与适配图** | [`handover/plot_results.py`](../handover/plot_results.py) | 升级 `fig6_mappo_closed_loop`、新增 **`fig6b_closed_loop_adaptation`（Zero-Shot vs CL-FT 成对对比 + `MCMF-HO` 参考线）** 与 **`fig6c_cl_ft_convergence`（5 个 DRL 的 2 ms 闭环验证收敛曲线）**；`PAPER_SUMMARY.md` 自动输出 **6a 全时段表** 与 **6b 稳态 post-warmup 表** |
| **一键执行脚本** | [`scripts/run_ch4_suite6_cl_ft.sh`](../scripts/run_ch4_suite6_cl_ft.sh) | Mac mini 全自动 5 模型并行微调 + 并行 Suite 6 评测 + 绘图 + 终端排行榜 |

---

## 3. 严格公平性与防泄漏设计

- **5 个 DRL 同预算同步微调**：`TRA-HGDRL`、`MA-HGDQN`、`Hyst-MADQN`、`Cell-RL`、`MAPPO-HO` 全部从 `handover/checkpoints_paper/` 的 600 轮权重出发，在**完全相同的 2 ms `mappo_local`（500 slots/s）闭环**中以相同预算微调：
  - `100` episodes × `60 s`（共 `6,000` 仿真秒/模型）
  - 学习率 `lr = 4.5e-5`（原 V2 的 `0.3×`），$\varepsilon: 0.12 \to 0.02$，30% 代理样本混合防遗忘
  - `TRA-HGDRL` 开启与自身架构匹配的 `--coord-train --coord-val` 与全量 CVaR（`cvar_blend = 1.0`）
- **种子严格三分离（代码强制校验）**：
  - 闭环微调训练种子：`24201–24700`（`--train-seed-offset 20000`）
  - 闭环微调验证种子：`9001, 9002`（每 20 轮验证一次 + `ep=0` 零样本基线锚点）
  - 正式测试种子：`1001, 1002, 1003, 1004, 1005`（绝不参与训练与选模）

---

## 4. Mac mini 执行步骤

### 第一步：拉取最新代码
```bash
git pull origin main
```

### 第二步：一键运行闭环微调 + 新版 Suite 6（120 s × 5 种子）+ 绘图
```bash
caffeinate -i bash scripts/run_ch4_suite6_cl_ft.sh
```

> **预计总耗时（Apple Silicon Mac mini，默认 `JOBS=5, THREADS=1, EVAL_WORKERS=5`）**：
> - 阶段 1（5 个 DRL 并行闭环微调，100 eps × 60 s + 6 次验证）：约 **3.0 – 4.0 小时**
> - 阶段 2（Suite 6 全量 20 个策略 × 120 s × 5 种子，5 进程并行）：约 **50 – 70 分钟**
> - 支持断点续跑：若中途中断，直接重新运行同一条命令即可自动跳过已完成的模型和已评测完的算法。

常用监控命令：
```bash
# 实时查看 TRA-HGDRL 的 2 ms 闭环微调日志（留意 ep=0 zero-shot vs 后续 val_ret / Drop）
tail -f handover/checkpoints_paper_cl/ft_tra_hgdrl.log

# 查看 5 个模型当前微调进度
.venv/bin/python -c "
import glob, json
for p in sorted(glob.glob('handover/checkpoints_paper_cl/*_history.json')):
    d = json.load(open(p))
    h = d.get('history', [])
    ep = max((r.get('episode', 0) for r in h), default=0)
    print(f'{d[\"algo_key\"]:12s}: ep={ep:3d} | best_val_ret={d[\"best_val_ret\"]:.2f}')
"

# 查看 Suite 6 评测阶段已完成的策略数
.venv/bin/python -c "
import json, os
p = 'handover/results/paper_cl/suite6_mappo_closed_loop.json'
if os.path.exists(p):
    r = json.load(open(p))['results']
    print(f'Completed {len(r)}/20 policies:', list(r.keys()))
"
```

### 第三步：推送结果到独立分支（不覆盖 `main`）
跑完后先核对终端打印的排行榜及以下文件：
- `handover/results/paper_cl/PAPER_SUMMARY.md`
- `handover/results/paper_cl/figures/fig6_mappo_closed_loop.png`
- `handover/results/paper_cl/figures/fig6b_closed_loop_adaptation.png`
- `handover/results/paper_cl/figures/fig6c_cl_ft_convergence.png`

然后推到独立分支 `codex/ch4-suite6-cl-ft` 供复核后再决定是否合入 `main`：
```bash
git checkout -b codex/ch4-suite6-cl-ft
rm -f handover/checkpoints_paper_cl/ft_*.log
git add handover/checkpoints_paper_cl/ handover/results/paper_cl/
git commit -m "results(ch4): add 2ms MAPPO closed-loop fine-tuned models and 120s 5-seed Suite 6 results"
git push -u origin codex/ch4-suite6-cl-ft
git checkout main
```
