#!/usr/bin/env bash
set -euo pipefail

# Turnkey Chapter 4 V2 Upgrade Runner (600 episodes, isolated output directories).
# Reuses the 4 unchanged 600-ep DRL baselines from handover/checkpoints_paper and trains
# the 6 V2-upgraded models (tra_hgdrl + 5 controlled single-factor ablations including dedicated wo_distrl).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SCHEDULER="${SCHEDULER:-mappo_coop}"
case "$SCHEDULER" in
    mappo_coop|mappo_local) ;;
    *) echo "Expected SCHEDULER=mappo_coop or mappo_local" >&2; exit 2 ;;
esac
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3)"
fi

BASE_CKPT_DIR="${BASE_CKPT_DIR:-handover/checkpoints_paper}"
SAVE_DIR="${SAVE_DIR:-handover/checkpoints_paper_v2}"
RESULTS_DIR="${RESULTS_DIR:-handover/results/paper_v2_${SCHEDULER}}"

EPISODES="${EPISODES:-600}"
TRAIN_DURATION="${TRAIN_DURATION:-120}"
VAL_DURATION="${VAL_DURATION:-300}"
UPDATES_PER_EP="${UPDATES_PER_EP:-24}"
PPO_EPOCHS="${PPO_EPOCHS:-3}"
LR="${LR:-1.5e-4}"
TARGET_TAU="${TARGET_TAU:-0.0025}"
EPS_START="${EPS_START:-0.85}"
EPS_END="${EPS_END:-0.03}"
EPS_DECAY_FRAC="${EPS_DECAY_FRAC:-0.75}"
BUFFER_CAP="${BUFFER_CAP:-120000}"
VAL_EVERY="${VAL_EVERY:-25}"
NUM_HEADS="${NUM_HEADS:-4}"
BASE_SEED="${BASE_SEED:-42}"
JOBS="${JOBS:-3}"
THREADS="${THREADS:-2}"
EVAL_THREADS="${EVAL_THREADS:-4}"
RESUME="${RESUME:-1}"
RETRAIN_BASELINES="${RETRAIN_BASELINES:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"

mkdir -p "$SAVE_DIR"

# Copy unchanged 600-ep external DRL baselines unless RETRAIN_BASELINES=1
BASELINES=(ma_hgdqn cell_rl hyst_madqn mappo_ho)
if [ "$RETRAIN_BASELINES" != "1" ]; then
    for b in "${BASELINES[@]}"; do
        if [ -f "$BASE_CKPT_DIR/${b}.pt" ] && [ ! -f "$SAVE_DIR/${b}.pt" ]; then
            cp "$BASE_CKPT_DIR/${b}.pt" "$SAVE_DIR/${b}.pt"
            cp "$BASE_CKPT_DIR/${b}_history.json" "$SAVE_DIR/${b}_history.json"
            echo "[Reuse] Copied unchanged 600-ep baseline ${b} from ${BASE_CKPT_DIR}"
        fi
    done
fi

V2_ALGOS=(
    tra_hgdrl
    wo_risk
    wo_distrl
    wo_hgat
    wo_traffic
    wo_trigger
)
if [ "$RETRAIN_BASELINES" = "1" ]; then
    ALL_TO_TRAIN=("${V2_ALGOS[@]}" "${BASELINES[@]}")
else
    ALL_TO_TRAIN=("${V2_ALGOS[@]}")
fi

echo "====================================================================="
echo " Chapter 4 V2 Optimization Runner (${EPISODES} Episodes, tight_45n)"
echo " Python       : $PYTHON_BIN"
echo " Save Dir     : $SAVE_DIR (isolated; ${BASE_CKPT_DIR} untouched)"
echo " Results Dir  : $RESULTS_DIR"
echo " V2 Upgrades  : ${NUM_HEADS}-Head EdgeGAT + Masked Dueling + Trend Feats + Coord-Aligned Val + Fig 7"
echo " Models       : ${ALL_TO_TRAIN[*]}"
echo " Parallelism  : JOBS=${JOBS} workers x THREADS=${THREADS} CPU threads"
echo "====================================================================="

is_algo_done() {
    local algo="$1"
    local hist_file="$SAVE_DIR/${algo}_history.json"
    local ckpt_file="$SAVE_DIR/${algo}.pt"
    if [ "$RESUME" != "1" ] || [ ! -f "$hist_file" ] || [ ! -f "$ckpt_file" ]; then
        return 1
    fi
    "$PYTHON_BIN" -c "
import json, sys
with open('$hist_file') as f:
    d = json.load(f)
sys.exit(0 if len(d.get('history', [])) >= int($EPISODES) else 1)
"
}

run_one_algo() {
    local algo="$1"
    local seed="$2"
    local log_file="$SAVE_DIR/retrain_${algo}.log"
    if is_algo_done "$algo"; then
        echo "[Skip] ${algo} already completed >= ${EPISODES} episodes in ${SAVE_DIR}"
        return 0
    fi

    local extra_flags=()
    case "$algo" in
        tra_hgdrl|wo_risk|wo_distrl|wo_hgat|wo_traffic|wo_trigger)
            extra_flags=(--num-heads "$NUM_HEADS" --dueling --trend-feats --coord-val)
            ;;
        *)
            extra_flags=()
            ;;
    esac

    echo "[Start] ${algo} (seed=${seed}) -> ${log_file}"
    "$PYTHON_BIN" -m handover.train \
        --algos "$algo" \
        --preset tight_45n \
        --episodes "$EPISODES" \
        --train-duration "$TRAIN_DURATION" \
        --val-duration "$VAL_DURATION" \
        --updates-per-ep "$UPDATES_PER_EP" \
        --ppo-epochs "$PPO_EPOCHS" \
        --lr "$LR" \
        --target-tau "$TARGET_TAU" \
        --eps-start "$EPS_START" \
        --eps-end "$EPS_END" \
        --eps-decay-frac "$EPS_DECAY_FRAC" \
        --buffer-capacity "$BUFFER_CAP" \
        --val-every "$VAL_EVERY" \
        "${extra_flags[@]}" \
        --seed "$seed" \
        --threads "$THREADS" \
        --save-dir "$SAVE_DIR" \
        > "$log_file" 2>&1
    echo "[Done]  ${algo} finished."
}

pids=()
algo_names=()
failed=0

wait_one() {
    local pid="${pids[0]}"
    local name="${algo_names[0]}"
    if ! wait "$pid"; then
        echo "[ERROR] Training failed for ${name}! Check $SAVE_DIR/retrain_${name}.log"
        failed=1
    fi
    pids=("${pids[@]:1}")
    algo_names=("${algo_names[@]:1}")
}

idx=0
for algo in "${ALL_TO_TRAIN[@]}"; do
    seed=$((BASE_SEED + idx))
    idx=$((idx + 1))
    run_one_algo "$algo" "$seed" &
    pids+=($!)
    algo_names+=("$algo")
    if [ "${#pids[@]}" -ge "$JOBS" ]; then
        wait_one
    fi
done

while [ "${#pids[@]}" -gt 0 ]; do
    wait_one
done

if [ "$failed" -ne 0 ]; then
    echo "[Abort] One or more V2 training runs failed. Re-run with RESUME=1 to resume."
    exit 1
fi

echo "[Summary] Rebuilding ${SAVE_DIR}/train_summary.json ..."
"$PYTHON_BIN" - <<PY
import glob, json, os
save_dir = "$SAVE_DIR"
summary = {}
for hp in sorted(glob.glob(os.path.join(save_dir, "*_history.json"))):
    with open(hp) as f:
        d = json.load(f)
    k = d["algo_key"]
    summary[k] = {
        "best_val_ret": float(d["best_val_ret"]),
        "ckpt_path": os.path.join(save_dir, f"{k}.pt"),
        "episodes": len(d.get("history", [])),
    }
with open(os.path.join(save_dir, "train_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(f"Rebuilt train_summary.json with {len(summary)} models.")
PY

if [ "$SKIP_EVAL" = "1" ]; then
    echo "[Done] V2 training complete (SKIP_EVAL=1, skipped Suite 1-6 evaluation)."
    exit 0
fi

echo "[Eval] Running all 6 paper experiment suites into ${RESULTS_DIR} (--overwrite) ..."
export OMP_NUM_THREADS="$EVAL_THREADS"
export MKL_NUM_THREADS="$EVAL_THREADS"
export VECLIB_MAXIMUM_THREADS="$EVAL_THREADS"
"$PYTHON_BIN" -m handover.run_paper_experiments \
    --ckpt-dir "$SAVE_DIR" \
    --out-dir "$RESULTS_DIR" \
    --closed-loop-scheduler "$SCHEDULER" --suites main ablation load_sweep robustness constellation closed_loop \
    --threads "$EVAL_THREADS" \
    --overwrite

echo "[Plot] Generating all 12 figures (incl. Fig 7 Quantile/CVaR mechanism) and PAPER_SUMMARY.md ..."
"$PYTHON_BIN" -m handover.plot_results \
    --ckpt-dir "$SAVE_DIR" \
    --results-dir "$RESULTS_DIR"

echo "[Compare] V1 (current) vs V2 Suite 1 & Ablation summary:"
"$PYTHON_BIN" - <<PY
import json, os
def _row(tag, d, k):
    if k not in d:
        return
    m = d[k]["mean"]
    print(
        f"  {tag:18s} | HO={m['total_handovers']:6.1f} | PP={m['ping_pong_rate']*100:5.2f}% | "
        f"Out={m['outage_rate']*100:5.2f}% | Drop={m['rt_drop_rate']*100:5.2f}% | "
        f"P95={m.get('rt_drop_cell_p95', 0.0)*100:5.2f}% | C5={m.get('rt_drop_cell_cvar05', 0.0)*100:5.2f}% | "
        f"Tput={m['effective_tput_mbps']:5.2f} | Var={m['load_variance']:.3f}"
    )

p1_v1 = "handover/results/paper/suite1_main_600s.json"
p1_v2 = os.path.join("$RESULTS_DIR", "suite1_main_600s.json")
if os.path.exists(p1_v1) and os.path.exists(p1_v2):
    print("--- Suite 1 TRA-HGDRL ---")
    _row("V1 TRA-HGDRL", json.load(open(p1_v1))["results"], "TRA-HGDRL")
    _row("V2 TRA-HGDRL", json.load(open(p1_v2))["results"], "TRA-HGDRL")

p2_v2 = os.path.join("$RESULTS_DIR", "suite2_ablation_600s.json")
if os.path.exists(p2_v2):
    print("--- Suite 2a V2 Ablations ---")
    d2 = json.load(open(p2_v2))["standard"]
    for k in ["TRA-HGDRL", "w/o Coord", "w/o Risk", "w/o DistRL", "w/o HGAT", "w/o Traffic", "w/o Trigger"]:
        _row(k, d2, k)
PY

echo "====================================================================="
echo " V2 isolated run finished! Inspect:"
echo "   1) $RESULTS_DIR/PAPER_SUMMARY.md"
echo "   2) $RESULTS_DIR/figures/fig1b_reward_curves.png"
echo "   3) $RESULTS_DIR/figures/fig7_quantile_cvar_mechanism.png"
echo " See docs/Chapter4_V2_Optimization_Plan.md Step 3 to promote & push."
echo "====================================================================="
