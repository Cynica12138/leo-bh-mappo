#!/usr/bin/env bash
set -euo pipefail

# Turnkey isolated 800-episode Chapter 4 retraining + 6-suite evaluation + plotting runner.
# Writes to handover/checkpoints_paper_800ep and handover/results/paper_800ep so the
# verified 600-episode checkpoints & figures remain completely untouched until compared.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3)"
fi

SAVE_DIR="${SAVE_DIR:-handover/checkpoints_paper_800ep}"
RESULTS_DIR="${RESULTS_DIR:-handover/results/paper_800ep}"
EPISODES="${EPISODES:-800}"
TRAIN_DURATION="${TRAIN_DURATION:-120}"
VAL_DURATION="${VAL_DURATION:-300}"
UPDATES_PER_EP="${UPDATES_PER_EP:-16}"
PPO_EPOCHS="${PPO_EPOCHS:-3}"
LR="${LR:-1.0e-4}"
TARGET_TAU="${TARGET_TAU:-0.0020}"
EPS_START="${EPS_START:-0.90}"
EPS_END="${EPS_END:-0.03}"
EPS_DECAY_FRAC="${EPS_DECAY_FRAC:-0.75}"
BUFFER_CAP="${BUFFER_CAP:-150000}"
VAL_EVERY="${VAL_EVERY:-40}"
BASE_SEED="${BASE_SEED:-42}"
JOBS="${JOBS:-4}"
THREADS="${THREADS:-2}"
EVAL_THREADS="${EVAL_THREADS:-4}"
RESUME="${RESUME:-1}"
SKIP_EVAL="${SKIP_EVAL:-0}"

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"

ALGOS=(
    tra_hgdrl
    ma_hgdqn
    cell_rl
    hyst_madqn
    mappo_ho
    wo_risk
    wo_hgat
    wo_traffic
    wo_trigger
)

echo "====================================================================="
echo " Chapter 4 Isolated 800-Episode Retraining Plan (tight_45n)"
echo " Python       : $PYTHON_BIN"
echo " Save Dir     : $SAVE_DIR (isolated; 600-ep checkpoints_paper untouched)"
echo " Results Dir  : $RESULTS_DIR"
echo " Schedule     : ep=${EPISODES}, train_dur=${TRAIN_DURATION}s, upd/ep=${UPDATES_PER_EP}, lr=${LR}, tau=${TARGET_TAU}"
echo " Exploration  : eps=${EPS_START}->${EPS_END} (decay_frac=${EPS_DECAY_FRAC}), buf=${BUFFER_CAP}, val_every=${VAL_EVERY}"
echo " Parallelism  : JOBS=${JOBS} workers x THREADS=${THREADS} threads (eval threads=${EVAL_THREADS})"
echo "====================================================================="

mkdir -p "$SAVE_DIR"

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
for algo in "${ALGOS[@]}"; do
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
    echo "[Abort] One or more 800-ep training runs failed. Re-run with RESUME=1 to resume."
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
    echo "[Done] 800-ep training complete (SKIP_EVAL=1, skipped Suite 1-6 evaluation)."
    exit 0
fi

echo "[Eval] Running all 6 paper experiment suites into ${RESULTS_DIR} (--overwrite) ..."
export OMP_NUM_THREADS="$EVAL_THREADS"
export MKL_NUM_THREADS="$EVAL_THREADS"
export VECLIB_MAXIMUM_THREADS="$EVAL_THREADS"
"$PYTHON_BIN" -m handover.run_paper_experiments \
    --ckpt-dir "$SAVE_DIR" \
    --out-dir "$RESULTS_DIR" \
    --suites main ablation load_sweep robustness constellation closed_loop \
    --threads "$EVAL_THREADS" \
    --overwrite

echo "[Plot] Generating all 800-ep figures and PAPER_SUMMARY.md into ${RESULTS_DIR} ..."
"$PYTHON_BIN" -m handover.plot_results \
    --ckpt-dir "$SAVE_DIR" \
    --results-dir "$RESULTS_DIR"

echo "[Compare] 600-ep vs 800-ep Suite 1 TRA-HGDRL comparison:"
"$PYTHON_BIN" - <<PY
import json, os
def _show(label, path):
    if not os.path.exists(path):
        print(f"  {label}: missing ({path})")
        return
    d = json.load(open(path))["results"]
    if "TRA-HGDRL" not in d:
        return
    m = d["TRA-HGDRL"]["mean"]
    print(
        f"  {label:8s} | HO={m['total_handovers']:6.1f} | PP={m['ping_pong_rate']*100:5.2f}% | "
        f"Out={m['outage_rate']*100:5.2f}% | Drop={m['rt_drop_rate']*100:5.2f}% | "
        f"P95={m.get('rt_drop_cell_p95', 0.0)*100:5.2f}% | C5={m.get('rt_drop_cell_cvar05', 0.0)*100:5.2f}% | "
        f"Tput={m['effective_tput_mbps']:5.2f} | Var={m['load_variance']:.3f}"
    )
_show("600-ep", "handover/results/paper/suite1_main_600s.json")
_show("800-ep", os.path.join("$RESULTS_DIR", "suite1_main_600s.json"))
PY

echo "====================================================================="
echo " 800-ep isolated run finished! Next check:"
echo "   1) $RESULTS_DIR/figures/fig1b_reward_curves.png"
echo "   2) $RESULTS_DIR/PAPER_SUMMARY.md"
echo " If satisfied, promote & push following docs/Chapter4_Retrain_800ep_Plan.md"
echo "====================================================================="
