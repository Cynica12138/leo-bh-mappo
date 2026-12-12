#!/usr/bin/env bash
set -euo pipefail

# Turnkey Chapter 4 Suite 6 Closed-Loop Fine-Tuning & Evaluation Runner (Mac mini).
# Implements Proposal A + C:
#   - Proposal A: Matched-budget fine-tuning of TRA-HGDRL and all 4 DRL baselines
#     directly inside the frozen Chapter 3 2 ms MAPPO-CoopGNN closed-loop by default (500 slots/s),
#     with 30% surrogate replay mixing (anti-forgetting), disjoint train/val/test seeds,
#     and zero-shot ep=0 validation anchoring.
#   - Proposal C: Upgraded Suite 6 protocol (120 s x 5 seeds [1001..1005]) reporting both
#     full-horizon and post-warmup (t=10..120 s) steady-state metrics for Traditional,
#     Zero-Shot DRL, and Closed-Loop Fine-Tuned (CL-FT) DRL side-by-side.
#
# All outputs go to isolated directories (handover/checkpoints_paper_cl & handover/results/paper_cl);
# handover/checkpoints_paper and handover/results/paper remain completely untouched.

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

INIT_CKPT_DIR="${INIT_CKPT_DIR:-handover/checkpoints_paper}"
FT_SAVE_DIR="${FT_SAVE_DIR:-handover/checkpoints_paper_cl_${SCHEDULER}}"
RESULTS_DIR="${RESULTS_DIR:-handover/results/paper_cl_${SCHEDULER}}"

# Closed-loop fine-tuning hyperparameters (identical budget for all 5 DRL models)
EPISODES="${EPISODES:-100}"
TRAIN_DURATION="${TRAIN_DURATION:-60}"
VAL_DURATION="${VAL_DURATION:-60}"
VAL_EVERY="${VAL_EVERY:-20}"
VAL_SEEDS="${VAL_SEEDS:-9001 9002}"
UPDATES_PER_EP="${UPDATES_PER_EP:-24}"
PPO_EPOCHS="${PPO_EPOCHS:-3}"
LR="${LR:-4.5e-5}"
TARGET_TAU="${TARGET_TAU:-0.0025}"
EPS_START="${EPS_START:-0.12}"
EPS_END="${EPS_END:-0.02}"
EPS_DECAY_FRAC="${EPS_DECAY_FRAC:-0.80}"
BUFFER_CAP="${BUFFER_CAP:-60000}"
SURROGATE_MIX_FRAC="${SURROGATE_MIX_FRAC:-0.30}"
TRAIN_SEED_OFFSET="${TRAIN_SEED_OFFSET:-20000}"
BASE_SEED="${BASE_SEED:-42}"

# Suite 6 evaluation hyperparameters (Proposal C: 120 s x 5 seeds matching Suite 1)
EVAL_DURATION="${EVAL_DURATION:-120}"
EVAL_SEEDS="${EVAL_SEEDS:-1001 1002 1003 1004 1005}"
EVAL_WORKERS="${EVAL_WORKERS:-5}"
EVAL_THREADS="${EVAL_THREADS:-1}"

# Parallelism & control
JOBS="${JOBS:-5}"
THREADS="${THREADS:-1}"
RESUME="${RESUME:-1}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
OVERWRITE_EVAL="${OVERWRITE_EVAL:-0}"
FT_ALGOS_STR="${FT_ALGOS_STR:-tra_hgdrl ma_hgdqn hyst_madqn cell_rl mappo_ho}"

read -r -a FT_ALGOS <<< "$FT_ALGOS_STR"
read -r -a VAL_SEEDS_ARR <<< "$VAL_SEEDS"
read -r -a EVAL_SEEDS_ARR <<< "$EVAL_SEEDS"

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"

mkdir -p "$FT_SAVE_DIR" "$RESULTS_DIR"

echo "========================================================================="
echo " Chapter 4 Suite 6 Closed-Loop Fine-Tuning & Evaluation (Proposal A + C)"
echo " Python          : $PYTHON_BIN"
echo " Init Ckpt Dir   : $INIT_CKPT_DIR (read-only V2 zero-shot checkpoints)"
echo " FT Save Dir     : $FT_SAVE_DIR (isolated)"
echo " Results Dir     : $RESULTS_DIR (isolated)"
echo " Models (5)      : ${FT_ALGOS[*]}"
echo " FT Budget       : ${EPISODES} eps x ${TRAIN_DURATION}s in full 500-slot/s ${SCHEDULER}"
echo " FT Hyperparams  : lr=${LR}, eps=${EPS_START}->${EPS_END}, surr_mix=${SURROGATE_MIX_FRAC}, seed_off=${TRAIN_SEED_OFFSET}"
echo " Val Protocol    : seeds=(${VAL_SEEDS}), dur=${VAL_DURATION}s, every=${VAL_EVERY} eps"
echo " Suite 6 Eval    : dur=${EVAL_DURATION}s, seeds=(${EVAL_SEEDS}), workers=${EVAL_WORKERS}"
echo " Parallelism     : JOBS=${JOBS} workers x THREADS=${THREADS} CPU thread"
echo "========================================================================="

is_ft_done() {
    local algo="$1"
    local hist_file="$FT_SAVE_DIR/${algo}_history.json"
    local ckpt_file="$FT_SAVE_DIR/${algo}.pt"
    if [ "$RESUME" != "1" ] || [ ! -f "$hist_file" ] || [ ! -f "$ckpt_file" ]; then
        return 1
    fi
    "$PYTHON_BIN" -c "
import json, sys
with open('$hist_file') as f:
    d = json.load(f)
hist = d.get('history', [])
max_ep = max((int(r.get('episode', 0)) for r in hist), default=-1)
sys.exit(0 if max_ep >= int($EPISODES) and d.get('service_mode') == '$SCHEDULER' else 1)
"
}

run_one_ft() {
    local algo="$1"
    local seed="$2"
    local log_file="$FT_SAVE_DIR/ft_${algo}.log"
    if is_ft_done "$algo"; then
        echo "[Skip] ${algo} already completed >= ${EPISODES} CL-FT episodes in ${FT_SAVE_DIR}"
        return 0
    fi

    local extra_flags=()
    case "$algo" in
        tra_hgdrl)
            extra_flags=(--coord-train --coord-val --cvar-warmup-frac 0.0 --cvar-anneal-frac 0.0)
            ;;
        *)
            extra_flags=()
            ;;
    esac

    echo "[Start] CL-FT ${algo} (seed=${seed}, offset=${TRAIN_SEED_OFFSET}) -> ${log_file}"
    "$PYTHON_BIN" -m handover.train \
        --algos "$algo" \
        --preset tight_45n \
        --service-mode "$SCHEDULER" \
        --init-ckpt-dir "$INIT_CKPT_DIR" \
        --train-seed-offset "$TRAIN_SEED_OFFSET" \
        --surrogate-mix-frac "$SURROGATE_MIX_FRAC" \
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
        --val-seeds "${VAL_SEEDS_ARR[@]}" \
        ${extra_flags[@]+"${extra_flags[@]}"} \
        --seed "$seed" \
        --threads "$THREADS" \
        --save-dir "$FT_SAVE_DIR" \
        > "$log_file" 2>&1
    echo "[Done]  CL-FT ${algo} finished."
}

if [ "$SKIP_TRAIN" != "1" ]; then
    pids=()
    algo_names=()
    failed=0

    wait_one() {
        local pid="${pids[0]}"
        local name="${algo_names[0]}"
        if ! wait "$pid"; then
            echo "[ERROR] CL-FT failed for ${name}! Check $FT_SAVE_DIR/ft_${name}.log"
            failed=1
        fi
        pids=("${pids[@]:1}")
        algo_names=("${algo_names[@]:1}")
    }

    idx=0
    for algo in "${FT_ALGOS[@]}"; do
        seed=$((BASE_SEED + idx))
        idx=$((idx + 1))
        run_one_ft "$algo" "$seed" &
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
        echo "[Abort] One or more CL-FT runs failed. Re-run with RESUME=1 to continue."
        exit 1
    fi

    echo "[Summary] Rebuilding ${FT_SAVE_DIR}/train_summary.json ..."
    "$PYTHON_BIN" - <<PY
import glob, json, os
save_dir = "$FT_SAVE_DIR"
summary = {}
for hp in sorted(glob.glob(os.path.join(save_dir, "*_history.json"))):
    with open(hp) as f:
        d = json.load(f)
    k = d["algo_key"]
    hist = d.get("history", [])
    zs = next((r["val_ret"] for r in hist if r.get("episode") == 0 and "val_ret" in r), None)
    summary[k] = {
        "zero_shot_val_ret": zs,
        "best_val_ret": float(d["best_val_ret"]),
        "ckpt_path": os.path.join(save_dir, f"{k}.pt"),
        "max_episode": max((int(r.get("episode", 0)) for r in hist), default=0),
    }
with open(os.path.join(save_dir, "train_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
PY
else
    echo "[Skip] Training skipped (SKIP_TRAIN=1)."
fi

if [ "$SKIP_EVAL" = "1" ]; then
    echo "[Done] CL-FT complete (SKIP_EVAL=1, skipped Suite 6 evaluation)."
    exit 0
fi

echo "[Eval] Running Suite 6 (${EVAL_DURATION}s x ${#EVAL_SEEDS_ARR[@]} seeds, 500 slots/s, Zero-Shot + CL-FT) -> ${RESULTS_DIR} ..."
export OMP_NUM_THREADS="$EVAL_THREADS"
export MKL_NUM_THREADS="$EVAL_THREADS"
export VECLIB_MAXIMUM_THREADS="$EVAL_THREADS"

eval_extra=()
if [ "$OVERWRITE_EVAL" = "1" ]; then
    eval_extra+=(--overwrite)
fi

"$PYTHON_BIN" -m handover.run_paper_experiments \
    --closed-loop-scheduler "$SCHEDULER" --suites closed_loop \
    --ckpt-dir "$INIT_CKPT_DIR" \
    --ft-ckpt-dir "$FT_SAVE_DIR" \
    --closed-loop-duration "$EVAL_DURATION" \
    --closed-loop-seeds "${EVAL_SEEDS_ARR[@]}" \
    --closed-loop-workers "$EVAL_WORKERS" \
    --out-dir "$RESULTS_DIR" \
    --threads "$EVAL_THREADS" \
    ${eval_extra[@]+"${eval_extra[@]}"}

echo "[Plot] Generating Fig 6, Fig 6b (Zero-Shot vs CL-FT), Fig 6c (FT Curves), and PAPER_SUMMARY.md ..."
"$PYTHON_BIN" -m handover.plot_results \
    --ckpt-dir "$INIT_CKPT_DIR" \
    --ft-ckpt-dir "$FT_SAVE_DIR" \
    --results-dir "$RESULTS_DIR"

echo "[Leaderboard] Suite 6 Key Comparison (Full ${EVAL_DURATION}s & Post-Warmup t=10..${EVAL_DURATION}s):"
"$PYTHON_BIN" - <<PY
import json, os
p = os.path.join("$RESULTS_DIR", "suite6_mappo_closed_loop.json")
if os.path.exists(p):
    res = json.load(open(p))["results"]
    keys = [
        "Swap-HO", "MCMF-HO",
        "MAPPO-HO", "Hyst-MADQN", "Cell-RL", "MA-HGDQN", "TRA-HGDRL", "MA-HGDQN+Coord",
        "MAPPO-HO (CL-FT)", "Hyst-MADQN (CL-FT)", "Cell-RL (CL-FT)",
        "MA-HGDQN (CL-FT)", "TRA-HGDRL (CL-FT)", "MA-HGDQN+Coord (CL-FT)",
    ]
    print(f"  {'Method':25s} | {'Out%':>6s} | {'Drop%':>6s} | {'PW-Drop%':>8s} | {'C5%':>6s} | {'Tput':>6s} | {'Var':>7s} | {'Jain':>5s}")
    print("  " + "-" * 86)
    for k in keys:
        if k not in res:
            continue
        m = res[k]["mean"]
        print(
            f"  {k:25s} | {m['outage_rate']*100:6.2f} | {m['rt_drop_rate']*100:6.2f} | "
            f"{m.get('post_warmup_rt_drop_rate', m['rt_drop_rate'])*100:8.2f} | "
            f"{m.get('rt_drop_cell_cvar05', 0.0)*100:6.2f} | {m['effective_tput_mbps']:6.2f} | "
            f"{m['load_variance']:7.2f} | {m['jain_fairness']:5.3f}"
        )
PY

echo "========================================================================="
echo " Suite 6 CL-FT run finished! Inspect:"
echo "   1) $RESULTS_DIR/PAPER_SUMMARY.md"
echo "   2) $RESULTS_DIR/figures/fig6_mappo_closed_loop.png"
echo "   3) $RESULTS_DIR/figures/fig6b_closed_loop_adaptation.png"
echo "   4) $RESULTS_DIR/figures/fig6c_cl_ft_convergence.png"
echo " See docs/Chapter4_Suite6_CL_FT_Plan.md for pushing results to a branch."
echo "========================================================================="
