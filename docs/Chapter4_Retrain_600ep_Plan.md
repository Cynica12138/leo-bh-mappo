# 第四章 600 轮（及可选 500 轮）完整重训方案与 Mac mini 执行指南

> **适用环境**：`main` 分支最新代码（Mac mini M6 / Apple Silicon 多核 CPU 或 Linux 工作站）  
> **一键执行脚本**：[`scripts/retrain_ch4_600ep.sh`](../scripts/retrain_ch4_600ep.sh)

---

## 1. 为什么要重训为 600 轮？

此前 120 轮基线版本由于每轮执行 80 次梯度更新且初始学习率较高（`3e-4`），前 40 轮上升较快，从横坐标视觉上看轮次偏短、曲线偏抖，且第 100–120 轮仍有小幅爬升空间。  
本重训方案采用**标准平稳长程强化学习节奏**，在总样本量与总更新步数进一步提升（2.5× 小区-时间步，1.5× 梯度更新次数）的同时，使全部 5 种 DRL 算法在 **350～450 轮区间自然进入平稳收敛平台**：

| 超参数 / 训练配置 | 原 120 轮基线 | **新版 600 轮正式方案（默认）** | **可选 500 轮快速方案** | 设计目的 |
|---|---:|---:|---:|---|
| **训练轮数 (`--episodes`)** | 120 | **600** | **500** | 拉长训练跨度，横坐标 `0~600` 展示完整收敛过程 |
| **单轮时长 (`--train-duration`)** | 240 s | **120 s** | **120 s** | 覆盖完整过境切换期并加快单轮采样（120×144=17,280 步/轮） |
| **累计小区-时间步** | 414.7 万步 | **1,036.8 万步（2.5×）** | **864.0 万步（2.1×）** | 大幅增加有效环境探索规模 |
| **每轮更新 (`--updates-per-ep`)** | 80 | **24** | **28** | 避免单轮过拟合，曲线平滑爬升 |
| **总梯度更新步数** | 9,600 次 | **14,400 次（+50%）** | **14,000 次（+46%）** | 更充分收敛且不冲过头 |
| **学习率 (`--lr`)** | `3e-4` | **`1.5e-4`** | **`1.5e-4`** | 余弦退火至 `2.25e-5`（`MAPPO-HO` 为 Actor `2.25e-4` / Critic `3.75e-4`） |
| **软更新系数 (`--target-tau`)** | `0.005` | **`0.0025`** | **`0.0025`** | 降低双目标 Q 网络震荡 |
| **$\epsilon$-greedy 探索衰减** | `0.60 → 0.04` | **`0.85 → 0.03`（前 75% 轮次衰减）** | **`0.85 → 0.03`（前 75% 轮次衰减）** | 前 450 轮充分探索后 150 轮稳定微调 |
| **两阶段 CVaR 退火分界** | ep `42` / `72` | **ep `210`（35%） / ep `360`（60%）** | **ep `175`（35%） / ep `300`（60%）** | `1–210` 风险中性预热 → `211–360` CVaR 线性退火 → `361–600` 全 CVaR 收敛 |
| **回放池容量 (`--buffer-capacity`)** | 80,000 | **120,000** | **120,000** | 保留更长跨度的多负载历史 SMDP 样本 |
| **验证间隔 (`--val-every`)** | 10（后半段 5） | **25**（固定 4 种子 300 s） | **25**（固定 4 种子 300 s） | 每 25 轮输出 1 次确定性验证点，收敛曲线清晰不拥挤 |

---

## 2. 完整 9 模型重训矩阵

脚本按统一随机种子序列（`42..50`）与统一事件到事件 SMDP 协议（`--smdp-max-step 0`）重训以下全部 9 个权重，输出目录为 `handover/checkpoints_paper/`：

1. **主对比 RL（5 个）**
   - `tra_hgdrl`（`TRA-HGDRL`：2 层 HGAT + Twin QR-DQN + 业务自适应近似 CVaR）
   - `ma_hgdqn`（`MA-HGDQN`：2 层 HGAT + Twin Double DQN；同时在消融中复用为 `w/o DistRL`）
   - `cell_rl`（`Cell-RL`：MLP + Twin Double DQN）
   - `hyst_madqn`（`Hyst-MADQN`：迟滞非对称更新 $\beta_{\text{hyst}}=0.3$）
   - `mappo_ho`（`MAPPO-HO`：Action-Masked Actor-Critic + 全轨迹 GAE，`ppo_epochs=3`）
2. **独立消融变体（4 个，外加复用 `tra_hgdrl` 的 `w/o Coord` 和 `ma_hgdqn` 的 `w/o DistRL` 共 7 组）**
   - `wo_risk`（`w/o Risk`：保留 QR-DQN 但强制 $\alpha \equiv 1$ 期望决策）
   - `wo_hgat`（`w/o HGAT`：去除异质图结构编码）
   - `wo_traffic`（`w/o Traffic`：去除队列/业务特征与业务触发门）
   - `wo_trigger`（`w/o Trigger`：仅保留 $\text{RVT}\le 10\text{ s}$ 与断链强制触发）

---

## 3. Mac mini 执行步骤

### 第一步：拉取最新代码并进入工作目录
```bash
git pull origin main
```

确认虚拟环境可用：
```bash
.venv/bin/python -c "import torch, numpy, networkx, matplotlib; print('OK', torch.__version__)"
```

### 第二步：一键启动 600 轮完整重训 + 全 6 套实验重跑 + 出图 + 测试

建议在后台配合 `caffeinate -i` 防止 Mac 自动休眠：

```bash
# 默认：600 轮，3 个模型并发，每个进程 2 线程（合计 ~6 核满载，稳妥不抢核）
caffeinate -i bash scripts/retrain_ch4_600ep.sh
```

如果你确认 CPU 核心充足（例如 10~14 核以上想更进一步提速），可调高并发进程数：
```bash
# 4 并发 × 2 线程
JOBS=4 THREADS=2 caffeinate -i bash scripts/retrain_ch4_600ep.sh
```

如果要改为 **500 轮** 方案（仅需覆盖 `EPISODES=500`）：
```bash
EPISODES=500 UPDATES_PER_EP=28 caffeinate -i bash scripts/retrain_ch4_600ep.sh
```

> 脚本在正式覆盖 `handover/checkpoints_paper` 前，会自动把原 120 轮权重完整备份到 `handover/checkpoints_paper_backup_120ep`（已写入 `.gitignore`，不会污染 Git）。

### 第三步：实时查看训练进度
每个模型的日志保存在 `handover/checkpoints_paper/retrain_<algo>.log`：
```bash
tail -f handover/checkpoints_paper/retrain_tra_hgdrl.log
```

### 第四步：断点续训（如中途中断或关机）
脚本默认开启 `RESUME=1`：如果某个模型对应的 `*_history.json` 已经跑满 `EPISODES` 轮，再次执行完全相同的命令会自动跳过已完成模型，只补跑剩余模型，然后再自动接续跑完 6 套评测、生成全部 11 张图（`fig1b_reward_curves.png` 会自动按实际总轮数标注阶段分界线与滑动平均窗口）并运行全部单元测试。

如仅需单独重训而暂不评测，可加 `SKIP_EVAL=1`：
```bash
SKIP_EVAL=1 bash scripts/retrain_ch4_600ep.sh
```

### 第五步：验收指标与提交推送

脚本跑完后检查：
1. [PAPER_SUMMARY.md](../handover/results/paper/PAPER_SUMMARY.md) 中 Suite 1–6 全表数据；
2. [fig1b_reward_curves.png](../handover/results/paper/figures/fig1b_reward_curves.png) 与 [fig1_training_convergence.png](../handover/results/paper/figures/fig1_training_convergence.png) 中横坐标是否完整显示 `0 ~ 600`（且 Stage 1 / Anneal / Stage 2 虚线在 `210` / `360` 轮）；
3. `unittest` 输出 23/23 `OK`。

确认无误后提交并推送：
```bash
git add handover/checkpoints_paper/ handover/results/paper/
git commit -m "results(ch4): retrain 600-episode DRL models and regenerate full 6-suite paper results"
git push origin main
```
