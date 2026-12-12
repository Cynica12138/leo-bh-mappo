#!/usr/bin/env bash
set -euo pipefail

# Turnkey Chapter 4 600-episode (or EPISODES=500) retraining + 6-suite evaluation + plotting runner.
# Designed for Mac mini (Apple Silicon) or multi-core Linux workstations.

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

SAVE_DIR="${SAVE_DIR:-handover/checkpoints_paper}"
BACKUP_DIR="${BACKUP_DIR:-handover/checkpoints_paper_backup_120ep}"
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
BASE_SEED="${BASE_SEED:-42}"
JOBS="${JOBS:-3}"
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
echo " Chapter 4 Retraining Plan (${EPISODES} Episodes, tight_45n)"
echo " Python       : $PYTHON_BIN"
echo " Save Dir     : $SAVE_DIR"
echo " Schedule     : ep=${EPISODES}, train_dur=${TRAIN_DURATION}s, upd/ep=${UPDATES_PER_EP}, lr=${LR}, tau=${TARGET_TAU}"
echo " Exploration  : eps=${EPS_START}->${EPS_END} (decay_frac=${EPS_DECAY_FRAC}), buf=${BUFFER_CAP}, val_every=${VAL_EVERY}"
echo " Parallelism  : JOBS=${JOBS} workers x THREADS=${THREADS} CPU threads"
echo "====================================================================="

if [ -d "$SAVE_DIR" ] && [ ! -d "$BACKUP_DIR" ]; then
    echo "[Backup] Copying existing checkpoints to $BACKUP_DIR ..."
    cp -R "$SAVE_DIR" "$BACKUP_DIR"
fi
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

# Run up to JOBS models concurrently with bounded worker queue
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
    echo "[Abort] One or more training runs failed. Fix and re-run with RESUME=1."
    exit 1
fi

# Rebuild train_summary.json atomically from all completed *_history.json files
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
    echo "[Done] Training complete (SKIP_EVAL=1, skipped Suite 1-6 evaluation)."
    exit 0
fi

echo "[Eval] Running all 6 paper experiment suites (--overwrite) ..."
export OMP_NUM_THREADS="$EVAL_THREADS"
export MKL_NUM_THREADS="$EVAL_THREADS"
export VECLIB_MAXIMUM_THREADS="$EVAL_THREADS"
"$PYTHON_BIN" -m handover.run_paper_experiments \
    --ckpt-dir "$SAVE_DIR" \
    --out-dir "handover/results/paper_${SCHEDULER}" \
    --closed-loop-scheduler "$SCHEDULER" --suites main ablation load_sweep robustness constellation closed_loop \
    --threads "$EVAL_THREADS" \
    --overwrite

echo "[Plot] Regenerating all publication figures and PAPER_SUMMARY.md ..."
"$PYTHON_BIN" -m handover.plot_results \
    --ckpt-dir "$SAVE_DIR" \
    --results-dir "handover/results/paper_${SCHEDULER}"

echo "[Test] Running Chapter 4 unit test regression suite ..."
"$PYTHON_BIN" -m unittest discover -s handover/tests -p "test_phase*.py" -v

echo "====================================================================="
echo " All 600-ep training, 6-suite evaluation, plots, and tests PASSED!"
echo " Review handover/results/paper_${SCHEDULER}/PAPER_SUMMARY.md and fig1b_reward_curves.png"
echo "====================================================================="
