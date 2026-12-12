# 第四章 RT 代价分布头 · Mac mini 执行方案

本轮只训练一个独立的 RT 代价头，验证 B/C/D/E/F 五类决策。冻结 `wo_risk.pt` 中的图编码器、Dueling 价值分支和两个收益头。主干参数、现有论文表格和第三章调度器权重保持不变。上一步的准入修复和对照数据在提交 `2af71d9`，见[基线报告](../handover/results/ch4_review_20261212/REVIEW.md)。

## 1. 在 Mac mini 上开始

已有仓库时，从仓库根目录执行以下命令。用独立工作树隔离本机的其他分支和修改，复用已有 Python 环境。脚本适用于 macOS 自带的 Bash 3.2。

```bash
export PYTHON_BIN="$PWD/.venv/bin/python"
git fetch origin codex/ch4-rt-cost-risk
git worktree add --detach ../leo-ch4-rt-mini FETCH_HEAD
cd ../leo-ch4-rt-mini
git rev-parse HEAD
"$PYTHON_BIN" -c 'import torch, numpy, scipy, networkx, sgp4'
```

如需从零配置，可直接克隆独立分支并安装依赖。

```bash
git clone --branch codex/ch4-rt-cost-risk --single-branch https://github.com/Cynica12138/leo-bh-mappo.git leo-ch4-rt-mini
cd leo-ch4-rt-mini
python3 -m venv .venv
export PYTHON_BIN="$PWD/.venv/bin/python"
"$PYTHON_BIN" -m pip install -r requirements.txt
```

下面是首轮任务。短流程成功后才开始长任务。默认 3 个评测进程，每个进程限制为 1 个计算线程。设备内存紧张时可把 WORKERS 改成 1 或 2。

```bash
export WORKERS=3
caffeinate -i bash scripts/run_ch4_rt_cost.sh smoke && \
caffeinate -i bash scripts/run_ch4_rt_cost.sh pilot
```

- `smoke` 运行专项测试、3 轮短训练和 15 组小样本仿真，使用单独的 `smoke_run/` 子目录。不可将该结果用于论文。
- `pilot` 先完成 120 轮代理环境训练，再运行验证集。常规和压力各 600 秒，完整闭环 60 秒，每秒 500 个 2 ms 时隙。B 一组，C/D/E/F 各三个 λ，合计 13 × 3 × 2 = 78 个场景与种子组合，其中 26 个为完整闭环。预计耗时主要取决于 CPU 和并发，建议预留 1–2 小时。
- 只训练可用 `train`，只继续评测可用 `validate`。完成训练后再次运行同一条 pilot 命令会核验训练配置并复用匹配的检查点。每个评测任务独立落盘，脚本核对参数、代码和权重指纹后跳过已完成的任务。
- 如果训练本身被中断，未保存优化器与回放状态。请保留原目录，用新的 `OUT_DIR` 重启训练。不要把未完成的权重拿去跑正式对照。
- 训练或评测只写本地输出目录，不自动提交、上传或更改已有权重。路径可通过 `OUT_DIR`、`CKPT_DIR` 自定义。项目默认忽略 `handover/results/rt_cost_*/`。

## 2. 需要查看和带回的结果

默认输出在 `handover/results/rt_cost_pilot/`。

| 文件 | 内容 |
|---|---|
| `train.json`、`history.json` | 选中轮次、训练参数、分位数损失、校准、空区间、断链与掩码外动作数量 |
| `rt_cost.pt` | 单独的代价头，附收益权重 SHA-256 和折扣因子 |
| `validate/REPORT.md` | B/C/D/E/F 逐场景指标、匹配变化比例及筛选结论 |
| `validate/summary.json` | 完整逐种子指标、相对 B 的配对差、原始动作变化与校准诊断 |
| `train.log`、`validate.log` | 运行进度和异常信息 |

建议先带回报告和结构化结果。以下命令只在本机打包。

```bash
DIR="${OUT_DIR:-handover/results/rt_cost_pilot}"
cat "$DIR/validate/REPORT.md"
tar -czf "$DIR/pilot-review.tar.gz" -C "$DIR" train.json history.json rt_cost.pt validate/REPORT.md validate/summary.json
```

## 3. 风险目标和训练细节

[模型](../handover/rt_cost.py)与收益头共享冻结的逐动作特征。对于每个触发小区和合法动作，代价头输出 32 个非负分位数。收益使用原 V2 双头期望的均值，执行时保持相同的自适应过载惩罚、触发逻辑、容量匹配和原子准入。

每秒用本小区 RT 超时包数除以该秒已服务与已超时 RT 包数之和作为代价。无 RT 出队时本秒不产生代价，时间折扣照常推进。整个区间无有效 RT 出队时不产生训练样本。未额外叠加断链或切换费用。当前秒新到达、尚未达到 80 ms 时限的包可以在下一秒退出队列。

[冻结特征回放](../handover/replay_buffer.py)使用实际准入后且在决策前掩码内的动作。两次可映射的执行动作间隔为 Δ，目标为

```text
C = sum(k=0..Δ-1) γ^k D_RT(t+k)
Y = C + γ^Δ Z_target^C(s_next, a_next_executed)
```

下一动作由采样时真实运行的协同策略产生，采用分位数 SARSA 目标，单个慢更新代价网络。采样含探索并使用历史回放，因此这是近似策略评估。若断链或兜底动作不在原掩码中，已有区间继续累计。在本小区首次可表示动作之前无归因对象。截尾区间丢弃。该回放专用于冻结特征，后续解冻必须换为原始图回放。

[训练](../handover/train_rt_cost.py)使用种子 30001 起，每轮 120 s，32 次更新，批量 128，学习率 0.0003。约三分之一轮次采用 1.0 倍阴影，其余均匀采样 1.0–1.8 倍，用户数 180/200/220/240，业务负载 22/26/28/32/35 Mbps。每四轮加入一次热点漂移，按时长的三分之一与三分之二触发。探索概率从约 0.15 退火到 0。每 15 轮使用 9003 常规场景和 9004 压力场景，根据独立 30 秒实测折扣代价的平均分位数损失选模型。覆盖率报告严格小于和小于等于两种口径，处理零值并列。30 秒近似存在截尾误差，不等同于无穷期校准。

如需额外检查代理到闭环的迁移，在新目录单独做小规模混合域训练。以下命令每 20 轮加入一次 30 s 的完整 2 ms 调度。首轮无需运行。

```bash
OUT_DIR=handover/results/rt_cost_mixed MICRO_EVERY=20 WORKERS=3 caffeinate -i bash scripts/run_ch4_rt_cost.sh pilot
```

## 4. 验证与止损规则

[验证脚本](../handover/eval_rt_cost.py)固定上尾比例 0.2，分位数边界采用分数权重。令 μ 为代价均值，U 为最差 20% 的平均代价，w 为决策前 RT 占比、队头紧急度与近期 RT 丢包率之和截断到 [0,1]。无用户或无 RT 占比的小区不施加风险项。

| 组别 | 从原收益期望中扣除 | 目的 |
|---|---|---|
| B | 0 | 同权重复现原 wo_risk |
| C | λμ | 额外强调平均 RT 丢包 |
| D | λU | 完整右尾风险 |
| E | λ(U−μ) | 只强调相对均值多出的尾部损失 |
| F | λw(U−μ) | 根据业务状态调整尾部权重 |

每组复用同一代价头。固定 λ 网格 0.25、1.0、2.8。验证只使用 9001/9002。每步另算 B 在相同状态下的原始最优动作和协同匹配提案，记录两种变化率。B 的匹配提案有逐步一致性断言。均值和 C5 等性能指标来自各自独立完整轨迹。右尾风险是单个动作的时间回报分布，C5 是整场最差 5% 小区的平均丢包率，两项不能直接等同。

筛选规则在运行前固定。常规和闭环相对各自的 B，平均 RT 丢包、P95 和 C5 三项均值均要严格降低。三个场景各自允许的吞吐下降上限为 0.05 Mbps，压力场景平均丢包和 C5 各自最多上升 0.1 个百分点。通过者按验证闭环 C5 从低到高排序。只有 C 通过时，证据支持调整均值代价，不能当作 CVaR 的增益。两种子只用于筛选，不能宣称统计显著。之前的 15.88% 属于另一个测试种子集合，不能当作验证集固定门槛。

若无候选通过，保留 B，停止本轮。若已有候选，再执行独立复核。

```bash
WORKERS=3 caffeinate -i bash scripts/run_ch4_rt_cost.sh confirm
```

复核锁定候选与 B，使用 8106–8110，代理场景各 600 s、闭环 120 s，输出 `confirm/REPORT.md` 和 `confirm/summary.json`。该阶段不重新搜索 λ，未通过验证时脚本拒绝启动。论文还需结合配对区间、断链率、切换次数与业务目标判断。此命令仅做候选复核，不会改写 Suite 1–6 的既有论文表格。

## 5. 后续联合微调计划

本轮不启动联合微调。只有在相对 B 的收益跨种子复现、且校准与动作变化合理时才考虑进入下一阶段。

1. 保存冻结版结果和权重，切换至原图 SMDP 回放，在线和目标网络分别重新编码。保留空区间掩码和准入后动作映射。
2. 先解冻末层 HGAT，用比代价头低一个数量级的学习率。收益和代价使用同一个可行动作，双收益头保持保守目标，代价采用独立目标头。分别记录梯度、收益漂移、风险校准和切换开销。
3. 使用独立开发种子早停，保留冻结基线和 λ=0 对照。不要用独立复核种子反复调参。若收益随解冻消失，回退冻结版。完整 Suite 1–6 在候选和配置锁定后单独进行。
