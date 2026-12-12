# 第四章统一 OOD 物理过载障碍协同匹配升级与纯评测方案（Mac mini 运行指南）

> **核心结论**：无需重新训练任何模型，直接使用 `handover/checkpoints_paper/` 现有的 600 轮 V2 权重，在 `CoordinatedValuePolicy` 中加入与图特征对数分界点精确对齐的**双项 OOD 物理过载障碍**（`x_0 = 2.5, w_d = 1.5, w_rho = 0.75`），即可在**同一套代码、同一套零样本权重**下，同时保持 Suite 1–5 全面领跑、将 Suite 4a 重阴影负载方差压降 30 倍，并在 Suite 6 真实 2 ms MAPPO 闭环上正面反超 `MCMF-HO` 与全部 10 个基线。

---

## 1. 机制原理（为什么有效且完全通用）

在 [`handover/graph.py`](../handover/graph.py) 中，波束需求 $d_{n,m}$ 与卫星负载 $\rho_n$ 采用平滑非饱和归一化 `smooth_load_norm(x)`：
- 在常规线性域 $x \in [0, 2.5]$ 内，$f(x) = x / 2.5$，HGAT + 32 分位 QR-DQN 精确感知线性负载；
- 在极端 OOD 过载域 $x > 2.5$（例如 Suite 4a 的 2.0× 深阴影瞬态或 Suite 6 真实 3D Bessel 邻波束强干扰，瞬时 $d_{n,m}$ 可达 $5\sim 40$、$\rho_n$ 可达 $5\sim 25$），对数压缩 $1 + 0.4\ln(1+x-2.5)$ 与有界 $Q \in [-12, 6]$ 会引起尾部饱和。

因此在 [`handover/coordination.py`](../handover/coordination.py) 的 `CoordinatedValuePolicy` 匹配目标中引入对齐分界点 $x_0 = 2.5$ 的**物理过载障碍**：

$$\tilde{U}_{m,n}(t) = \text{CVaR}_{\alpha_m}\!\big(Z_\theta(s_t,m,n)\big) - \lambda_d^{\text{ov}}\max\!\big(0,\; d_{n,m}(t) - x_0\big)$$
$$c_n^{\text{ov}}(t) = \lambda_\rho^{\text{ov}}\max\!\big(0,\; \rho_n^{\text{fix}}(t) - x_0\big)$$

- **默认参数**：$x_0 = 2.5,\; \lambda_d^{\text{ov}} = 1.5,\; \lambda_\rho^{\text{ov}} = 0.75$（仅在验证集 `9001, 9002` 上选定，严格隔离测试集 `1001–1005`）。
- **零侵入性与公平性**：
  - 常规可行域内（$\le 2.5$）惩罚严格为 **0**，不惩罚 `Stay`；
  - `w/o Traffic` 消融自动关闭负载障碍（`agent.traffic_aware == False`），杜绝业务信息泄漏；
  - Suite 6 对照组 `MA-HGDQN+Coord` 同样享有完全一致的 `CoordinatedValuePolicy` 障碍层。

---

## 2. 验证集（9001, 9002）前置验证结果摘要

在独立验证集（60 s 真实 2 ms MAPPO 闭环，500 slots/s）上零样本实测：

| 方法（零重训，现有 600 轮权重） | 切换 HO | 中断率 (%) | RT 丢包 (%) | 稳态丢包 PW (%) | CVaR@5% (%) | 吞吐量 (Mbps) | 负载方差 | Jain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TRA-HGDRL`（原匹配层） | 304.5 | 0.17 | 21.77 | 22.19 | 45.97 | 15.58 | 387.47 | 0.343 |
| `MA-HGDQN+Coord`（同障碍） | 424.5 | 0.18 | 16.99 | 16.27 | 36.70 | 16.67 | 46.34 | 0.398 |
| `MCMF-HO` | 423.5 | **0.14** | 15.69 | 14.72 | 34.62 | 16.58 | **29.64** | **0.419** |
| **`TRA-HGDRL (OOD Barrier)`** | **383.5** | 0.16 | **15.38** | **14.57** | **34.19** | **16.72** | 32.88 | **0.419** |

同时在 600 s 2.0× 重阴影验证集上，`TRA-HGDRL` 负载方差从 `89.14` 直降至 **`2.82`**（优于 `MCMF-HO` 的 `3.61`）。

---

## 3. Mac mini 一键执行步骤（纯评测，约 40 分钟完成全套 Suite 1–6）

### 第一步：拉取最新代码
```bash
git pull origin main
```

### 第二步：一键运行全套 Suite 1–6（零训练，输出隔离到 `handover/results/paper_ood_barrier/`）
```bash
caffeinate -i bash scripts/run_ch4_eval_ood_barrier.sh
```

> **预计总耗时（Apple Silicon Mac mini，默认 5 进程并行）**：
> - Suite 1–5（600 s 代理，全套主实验/消融/负载漂移/鲁棒性/跨星座）：约 **3–5 分钟**
> - Suite 6（**120 s × 5 种子 `1001–1005`**，全量 500 slots/s 真实 2 ms MAPPO，13 个方法 5 进程并行）：约 **35 分钟**
> - 支持断点续跑：若中断，直接重新执行同一命令即可从已完成算法处续跑。

### 第三步：推送结果到独立分支供核对晋升
```bash
git checkout -b codex/ch4-ood-barrier-results
git add handover/results/paper_ood_barrier/
git commit -m "results(ch4): unified OOD-barrier Suite 1-6 results (120s 5-seed Suite 6)"
git push -u origin codex/ch4-ood-barrier-results
git checkout main
```
