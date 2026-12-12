# 第四章 2 ms 闭环调度器

第四章主方法沿用第 2 版 TRA-HGDRL，使用原始综合回报左尾 CVaR、双头均值、容量匹配和自适应过载保护。Suite 6 将第三章的冻结 MAPPO-CoopGNN 作为公共调度器。每个切换算法均使用相同的调度器、每秒 500 个 2 ms 时隙和相同的物理层。切换算法每秒更新服务卫星，MAPPO 调度器逐时隙选择波束、分配功率并更新用户队列。

## 版本选择与对照

| 场景 | 模式 | 权重 | 所需信息 |
|---|---|---|---|
| 主实验 | `mappo_coop` | `checkpoints/mappo-coop-gnn/mappo_bh.pt` | 11 维候选特征，星间干扰与激活波束耦合矩阵 |
| 本地执行对照 | `mappo_local` | `checkpoints/mappo-apg-local/mappo_bh.pt` | 8 维本地候选特征，星内干扰矩阵 |

选择依据是第三章 [常规场景配对结果](../results/optimized-paired/eval_results.json) 中的综合吞吐、RT 排队时延和丢包表现。采用原始 CoopGNN 权重，未开启在线 Swap 搜索。其他训练变体在特定负载或指标上可能领先。协同版需要跨星信息，仿真未扣除星间通信耗时。第四章动态切换场景的收益需在相同协议下单独检验。

## Mac mini 运行

在已有仓库根目录执行。新工作树复用原 Python 环境。已有工作树可直接在其中运行最后一条命令。

```bash
export PYTHON_BIN="$PWD/.venv/bin/python"
git fetch origin codex/ch4-coop-scheduler &&
git worktree add --detach ../leo-ch4-coop FETCH_HEAD &&
cd ../leo-ch4-coop &&
WORKERS=3 caffeinate -i bash scripts/run_ch4_suite6_scheduler.sh full
```

按需追加对应的 Local 全量对照。

```bash
SCHEDULER=mappo_local WORKERS=3 caffeinate -i bash scripts/run_ch4_suite6_scheduler.sh full
```

- `full` 评测 11 种主方法和 8 组对照。每组使用 1001–1005 五个仿真种子，每个种子 120 秒，tight_45n、200 用户、人均 28 Mbps。固定已有权重，不重训。重复运行会按策略检查参数、代码和权重指纹并复用完整结果。
- `smoke` 只用种子 1001 跑 1 秒，供检查接口。正式结果与短测按调度器和运行类型分目录保存。
- 默认取回 `handover/results/suite6_scheduler/mappo_coop/full/` 下的 `suite6_mappo_closed_loop.json`、`PAPER_SUMMARY.md` 和 `figures/`。Local 对照保存在同级 `mappo_local/full/`。若设置 OUT_DIR，两个调度器依然使用不同子目录。脚本不推送结果。
- 核对 JSON 中的 service_mode、scheduler_sha256、seeds、duration 和 micro_slots_per_s。按同一个切换方法配对比较两套调度器。按同一个调度器比较各切换方法。单次试跑不用于论文排名。

## 其他入口

`handover.run_paper_experiments` 通过 `--closed-loop-scheduler mappo_coop` 或 `--closed-loop-scheduler mappo_local` 选择 Suite 6 的调度器。默认输出目录为 `handover/results/paper_mappo_coop` 或 `handover/results/paper_mappo_local`。显式指定 `--out-dir` 时请为两者提供不同目录。生成图片时将相同目录传给 `handover.plot_results --results-dir`。图表从结果文件读取调度器类型，旧 Local 数据保持原标识。

完整论文命令行的过载保护默认采用已选的 `--barrier adaptive`。复现旧固定线性惩罚时显式传 `--barrier linear`。可选闭环微调脚本 `scripts/run_ch4_suite6_cl_ft.sh` 的训练和评测统一读取 `SCHEDULER`，按调度器分开保存权重。

Suite 1–5 和普通快速训练继续使用代理环境。独立训练与评测入口可显式指定 `--service-mode mappo_coop`。原 RT 代价头与反馈研究属于第 3 版的历史对照，保留其绑定 Local 权重的原始实验协议。

## 单种子接入检查

[种子 1001 的两套原始数据](../handover/results/scheduler_check_1001/paired_120s.json) 采用相同的 TRA-HGDRL 权重、业务、轨道和切换参数。每套调度器运行 120 秒，每秒 500 槽。

| 指标 | APG-Local | CoopGNN |
|---|---:|---:|
| 人均吞吐 Mbps | 20.260 | 21.584 |
| RT 丢包率 | 18.674% | 18.311% |
| 断链率 | 0.0984% | 0.0810% |
| 切换次数 | 793 | 721 |
| 小区 RT 丢包 P95 | 11.711% | 26.674% |
| 最差 5% 小区平均丢包 | 33.399% | 37.806% |
| 最差 10% 时段平均丢包 | 31.586% | 36.285% |

该样本中吞吐提高、切换减少，三项尾部指标恶化。两个模式的原子准入回退次数均为零。决策计时受并行执行影响。五种子结论需等待完整评测。
