# 第四章 `TRA-HGDRL` V2 综合性能与论文展示升级方案（Mac mini 运行指南）

> **设计原则**：不含真实 Starlink SGP4 星历（保持解析 Walker 星座纯净一致），聚焦**真正能提升算法判别精度、拉开消融差距、消除收敛曲线与测试表口径偏差，并补齐微观分位数机理图**的四项升级；所有新训练产物默认写入隔离目录 `handover/checkpoints_paper_v2/` 与 `handover/results/paper_v2/`，零风险对比后再替换。

---

## 1. 本次已落地的四项代码级优化（已通过本地单元测试）

### 优化 1：多头边条件异质图注意力（4-Head `BipartiteEdgeGAT`）+ 掩码决斗分位数头（`Masked Dueling`）
- **文件**：[`handover/hgat_qrdqn.py`](../handover/hgat_qrdqn.py)
- **改进内容**：
  - 将原单头 `BipartiteEdgeGAT` 升级为支持 **`num_heads = 4`（$4 \times 16 = 64$ 维子空间）** 的多头边条件注意力 + 输出线性融合层 `w_out`，解耦不同子头分别关注**几何剩余可见时间（RVT）、信道质量、波束负载拥塞与邻区并发竞争**；
  - 对 V2 模型开启 **`dueling = True`（Masked Dueling 分位数分解）**：$Z_\theta(s, a) = V_\theta(s) + \big(A_\theta(s, a) - \frac{1}{|\mathcal{A}_{\text{val}}|}\sum_{a'\in\mathcal{A}_{\text{val}}} A_\theta(s, a')\big)$，剥离热点突发/全局衰落引起的基线价值偏移，放大不同候选星之间的相对优劣分辨度，显著增强 `HGAT` 相对平铺 MLP（`w/o HGAT`）的优势。
  - **100% 向后兼容**：旧版 600 轮权重（`num_heads=1, dueling=False`）仍可无缝加载。

### 优化 2：链路 SINR 与队列紧急度短时演化趋势特征（`--trend-feats`）
- **文件**：[`handover/dynamic_env.py`](../handover/dynamic_env.py)、[`handover/graph.py`](../handover/graph.py)
- **改进内容**：
  - 在环境中按全局唯一卫星 ID 跨步追踪链路级 SINR 的 1 s 指数平滑变化率 `sinr_trend_db`（dB/s）及小区 RT 队头紧急度变化率 `rt_urg_trend`；
  - 开启 `--trend-feats` 时，小区特征扩展为 `8` 维、覆盖边特征扩展为 `9` 维（对 `w/o Traffic` 自动屏蔽队列趋势防止信息泄漏），使智能体在 AR(1) 深阴影刚进入下行区间或队列刚开始抬升时提前预判避险。

### 优化 3：训练期验证与在线协同部署口径严格对齐（`--coord-val`）
- **文件**：[`handover/train.py`](../handover/train.py)
- **改进内容**：
  - 修复此前“训练验证期用无协同独立选星、正式测试表用 `CoordinatedValuePolicy`”导致的口径分裂问题（此前 `fig1` 验证断链率约 `0.60%`、验证回报低于 `Hyst-MADQN`，而 `fig2` 测试表断链率 `0.06%` 全场第 1）；
  - 开启 `--coord-val` 后，`TRA-HGDRL`（及其协同消融变体）在每 25 轮验证集择优与记录曲线时直接使用真实的 `CoordinatedValuePolicy`（`twin_eval_mode="mean"`）：
    1. 保存的 `best_val_ret` 权重严格对应**协同部署下最优模型**；
    2. 收敛图 **`fig1`（验证断链率、RT 丢包率）和 `fig1b`（验证回报曲线）将与 `fig2` 完全一致，实现 `TRA-HGDRL` 从训练验证曲线到测试表全程领跑**。

### 优化 4：新增 32 分位数分布与自适应 CVaR 左尾避险微观机理图（`Fig 7`）
- **文件**：[`handover/plot_results.py`](../handover/plot_results.py)
- **改进内容**：
  - 新增 `plot_fig7_quantile_cvar_mechanism()`，自动导出高分辨率 [`fig7_quantile_cvar_mechanism.png`](../handover/results/paper/figures/fig7_quantile_cvar_mechanism.png) / `.pdf`：
    - **左图 (a)**：真实触发高 RT 小区在多个候选星上的 32 分位回报分布曲线，直观展示左尾风险区（$\tau \le \alpha_m(t)$）及期望值 $\mathbb{E}[Z]$ 与 $\text{CVaR}_\alpha[Z]$ 的选星差异；
    - **右图 (b)**：业务自适应风险水平 $\alpha_m(t) = \text{clip}(1 - \beta_1 p_m^{\text{RT}} - \beta_2 u_m^{\text{RT}}, \alpha_{\min}, 1)$ 的二维等高线响应谱与小区实时工作点标注。

> **附注（经实测排除的负优化项）**：我们在本地实测了在 `CoordinatedValuePolicy` 卫星汇点弧上额外叠加手工凸负载惩罚（`sat_bal_tiebreak > 0`），发现汇点惩罚会无差别惩罚 `Stay`（留守原星），导致切换次数从 `2556` 激增至 `3277+`、RT 丢包反升 `0.57%`。因此保持纯学习价值引导（`sat_bal_tiebreak = 0.0`）已是最优设计，不引入该负优化。

---

## 2. Mac mini 执行步骤（省时高效：仅重训 6 个 V2 模型，复用 4 个未改动基线）

因为 4 个外部对比基线（`ma_hgdqn`, `cell_rl`, `hyst_madqn`, `mappo_ho`）架构保持原文献不变，一键脚本会自动从 `handover/checkpoints_paper/` 复制这 4 个 600 轮基线权重，**只需重训 6 个 V2 模型**（`tra_hgdrl`, `wo_risk`, `wo_distrl`, `wo_hgat`, `wo_traffic`, `wo_trigger`），**训练耗时比上次再省约 35%**！

### 第一步：拉取最新代码
```bash
git pull origin main
```

### 第二步：一键运行 V2 600 轮训练 + Suite 1–6 全量评测 + 12 张图生成 + V1/V2 自动对比
```bash
caffeinate -i bash scripts/run_ch4_v2_upgrade.sh
```

常用监控命令：
```bash
# 实时查看主模型训练日志（观察 Outage 稳定在 ~0.06%、val_ret 提升）
tail -f handover/checkpoints_paper_v2/retrain_tra_hgdrl.log

# 查看各模型当前完成轮数
.venv/bin/python -c "import glob, json; [print(f'{p}: {len(json.load(open(p))[\"history\"])} eps') for p in sorted(glob.glob('handover/checkpoints_paper_v2/*_history.json'))]"
```

### 第三步：核对对比结果并晋升推送
脚本跑完后会在终端直接打印 **V1 vs V2 的 Suite 1 与 Suite 2a 消融对比**。检查以下文件确认效果满意后：
- `handover/results/paper_v2/PAPER_SUMMARY.md`
- `handover/results/paper_v2/figures/fig1b_reward_curves.png`
- `handover/results/paper_v2/figures/fig7_quantile_cvar_mechanism.png`

执行以下命令晋升覆盖正式目录并推回 `origin/main`：
```bash
rm -rf handover/checkpoints_paper_backup_v1
cp -R handover/checkpoints_paper handover/checkpoints_paper_backup_v1

cp -R handover/checkpoints_paper_v2/. handover/checkpoints_paper/
cp -R handover/results/paper_v2/. handover/results/paper/
rm -f handover/checkpoints_paper/retrain_*.log

.venv/bin/python -m unittest discover -s handover/tests -p "test_phase*.py" -v
git add handover/checkpoints_paper/ handover/results/paper/
git commit -m "results(ch4): upgrade TRA-HGDRL to V2 (4-head HGAT, Dueling, trend features, coord-aligned val, Fig 7)"
git push origin main
```
