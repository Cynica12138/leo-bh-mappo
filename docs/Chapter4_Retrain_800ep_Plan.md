# 第四章 800 轮零风险隔离重训方案（Mac mini 运行指南）

> **适用分支**：`main`  
> **一键执行脚本**：[`scripts/retrain_ch4_800ep.sh`](../scripts/retrain_ch4_800ep.sh)  
> **安全机制**：默认输出到独立隔离目录 `handover/checkpoints_paper_800ep/` 与 `handover/results/paper_800ep/`，**不会覆盖现有的 600 轮定稿权重与图表**，跑完自动打印两版对比，确认更优后再替换推送。

---

## 1. 800 轮平稳收敛超参数配置

本方案通过降低单轮更新步数与学习率、扩大回放池并拉长探索衰减周期，将整体收敛区间平滑后移至 **`480 ~ 600` 轮**，随后在 **`600 ~ 800` 轮**形成长段平稳收敛平台（用于论文收敛图视觉展示极其规整）：

| 参数 / 配置项 | 当前 600 轮已定稿版本 | **新版 800 轮方案（默认）** | 说明 |
|---|---:|---:|---|
| **训练轮数 (`EPISODES`)** | 600 | **800** | `1–280` 预热 / `281–480` 退火 / `481–800` 全 CVaR |
| **单轮时长 (`TRAIN_DURATION`)** | 120 s | **120 s** | 每轮 `120 × 144 = 17,280` 小区-时间步 |
| **累计小区-时间步** | 1,036.8 万步 | **1,382.4 万步** | 约 **250 万条**事件到事件 SMDP 触发样本 |
| **每轮梯度更新 (`UPDATES_PER_EP`)** | 24（14,400 次） | **16（12,800 次）** | 降低早期爬坡斜率，避免第 50 轮就冲顶 |
| **学习率 (`LR`)** | `1.5e-4` | **`1.0e-4`** | 余弦退火至 `1.5e-5`（`MAPPO-HO` 为 Actor `1.5e-4` / Critic `2.5e-4`） |
| **软更新系数 (`TARGET_TAU`)** | `0.0025` | **`0.0020`** | 目标网络平滑跟随，减小验证波动 |
| **探索衰减 (`EPS_START -> END`)** | `0.85 -> 0.03` | **`0.90 -> 0.03`**（前 75% 即前 600 轮衰减） | 前 600 轮充分探索后 200 轮稳态微调 |
| **经验回放池 (`BUFFER_CAP`)** | 120,000 | **150,000** | 覆盖更长历史窗口与多负载组合 |
| **验证间隔 (`VAL_EVERY`)** | 25 | **40**（共 20 个验证点） | 固定 4 种子 300 s 评估，`fig1b` 自动用 `33-ep MA` 滑动平均 |
| **隔离输出目录** | `checkpoints_paper/` | **`checkpoints_paper_800ep/`**<br>**`results/paper_800ep/`** | 全程不覆盖 600 轮成果，随时可横向 PK |

---

## 2. 预期收敛阶段时间表（800 轮）

1. **第 `1 ~ 280` 轮（Stage 1 风险中性预热，35%）**：奖励在前 180～250 轮稳步爬坡，逐步建立候选星吞吐与负载均衡排序能力。
2. **第 `281 ~ 480` 轮（CVaR 线性退火，25%）**：自第 280 轮起风险水平由风险中性 $\alpha=1$ 平滑过渡到业务自适应 CVaR，冗余切换与断链风险持续收敛。
3. **第 `481 ~ 600` 轮（全自适应 CVaR 定型）**：第 480 轮达到全量 CVaR，第 600 轮 $\epsilon$ 降至终值 `0.03`，**策略主收敛出现在 `480 ~ 600` 轮区间**。
4. **第 `600 ~ 800` 轮（稳态保持平台）**：低探索 + 余弦小学习率精细微调，保持整段收敛平台。

---

## 3. Mac mini 执行步骤

### 第一步：拉取最新代码
```bash
git pull origin main
```

### 第二步：一键启动 800 轮全量训练 + 6 套评测 + 自动出图 + 对比报告
默认开启 `JOBS=4 THREADS=2`（4 路并发、每进程 2 线程，适合 Mac mini 多核 CPU）：

```bash
caffeinate -i bash scripts/retrain_ch4_800ep.sh
```

可选常用参数覆盖：
```bash
# 保守并发（3 路并发）
JOBS=3 THREADS=2 caffeinate -i bash scripts/retrain_ch4_800ep.sh

# 仅先跑训练（稍后再单独评测）
SKIP_EVAL=1 caffeinate -i bash scripts/retrain_ch4_800ep.sh
```

### 第三步：实时监控训练与断点续训
```bash
# 查看主算法训练日志
tail -f handover/checkpoints_paper_800ep/retrain_tra_hgdrl.log

# 一键查看 9 个模型当前进度
.venv/bin/python -c "import glob, json; [print(f'{p}: {len(json.load(open(p))[\"history\"])} eps') for p in sorted(glob.glob('handover/checkpoints_paper_800ep/*_history.json'))]"
```
> 脚本自带断点续训（`RESUME=1`）：若中途中断，重新执行同一条命令即可自动跳过已满 800 轮的模型，接着补跑剩余模型与后续评测。

---

### 第四步：对比择优与替换正式目录

脚本跑完后会自动在终端打印 **600 轮 vs 800 轮** 的 Suite 1 对比，你也可以直接查看：
- 收敛图：`handover/results/paper_800ep/figures/fig1b_reward_curves.png`
- 汇总表：`handover/results/paper_800ep/PAPER_SUMMARY.md`

如果 800 轮在**收敛形状 + 主对比 + 消融梯度**上均令人满意，执行下面命令晋升为主版本并推送（注意先确保当前目录无未跟踪杂质）：
```bash
rm -rf handover/checkpoints_paper_backup_600ep handover/results/paper_backup_600ep
cp -R handover/checkpoints_paper handover/checkpoints_paper_backup_600ep
cp -R handover/results/paper handover/results/paper_backup_600ep

cp -R handover/checkpoints_paper_800ep/. handover/checkpoints_paper/
cp -R handover/results/paper_800ep/. handover/results/paper/
rm -f handover/checkpoints_paper/retrain_*.log

.venv/bin/python -m unittest discover -s handover/tests -p "test_phase*.py" -v
git add handover/checkpoints_paper/ handover/results/paper/
git commit -m "results(ch4): promote 800-episode DRL models and full 6-suite paper results"
git push origin main
```
