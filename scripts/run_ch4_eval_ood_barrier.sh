#!/usr/bin/env bash
set -euo pipefail

# Turnkey Evaluation-Only Runner for Chapter 4 Unified OOD-Barrier TRA-HGDRL (NO Retraining!).
# Reuses existing 600-ep V2 checkpoints in handover/checkpoints_paper/ with the unified
# OOD Physical Overload-Barrier CoordinatedValuePolicy (x0 = 2.5, lambda_d = 1.5, lambda_rho = 0.75):
#   1) Suite 1-5 (600 s surrogate, all 11 methods + ablations)
#   2) Suite 6 (120 s x 5 seeds [1001..1005], FULL 500 slots/s 2 ms MAPPO closed-loop, 5 workers)
#   3) Regenerates all 12 publication figures + PAPER_SUMMARY.md into isolated handover/results/paper_review_<barrier>_<scheduler>/
#
# Compatible with macOS default Bash 3.2 and supports full resumability (default OVERWRITE=0).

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

CKPT_DIR="${CKPT_DIR:-handover/checkpoints_paper}"
BARRIER="${BARRIER:-adaptive}"
RESULTS_DIR="${RESULTS_DIR:-handover/results/paper_review_${BARRIER}_${SCHEDULER}}"

SURR_THREADS="${SURR_THREADS:-4}"
CLOSED_LOOP_DURATION="${CLOSED_LOOP_DURATION:-120}"
CLOSED_LOOP_SEEDS="${CLOSED_LOOP_SEEDS:-1001 1002 1003 1004 1005}"
CLOSED_LOOP_WORKERS="${CLOSED_LOOP_WORKERS:-5}"
CLOSED_LOOP_THREADS="${CLOSED_LOOP_THREADS:-1}"
OVERWRITE="${OVERWRITE:-0}"

read -r -a CL_SEEDS_ARR <<< "$CLOSED_LOOP_SEEDS"

mkdir -p "$RESULTS_DIR"

overwrite_flag=()
if [ "$OVERWRITE" = "1" ]; then
    overwrite_flag=(--overwrite)
fi

echo "========================================================================="
echo " Chapter 4 Unified OOD-Barrier Evaluation (Eval-Only, Zero Retraining!)"
echo " Python         : $PYTHON_BIN"
echo " Checkpoints    : $CKPT_DIR (existing 600-ep V2 weights)"
echo " Results Dir    : $RESULTS_DIR (isolated; handover/results/paper untouched)"
echo " OOD Barrier    : ${BARRIER} x0=2.5 (smooth_load_norm breakpoint), w_d=1.5, w_rho=0.75"
echo " Suite 1-5      : 600s surrogate (threads=${SURR_THREADS})"
echo " Suite 6        : ${SCHEDULER} ${CLOSED_LOOP_DURATION}s x ${#CL_SEEDS_ARR[@]} seeds (${CLOSED_LOOP_SEEDS}), 500 slots/s, workers=${CLOSED_LOOP_WORKERS}"
echo "========================================================================="

echo "[Step 1/3] Running Suite 1-5 (600 s surrogate) ..."
export OMP_NUM_THREADS="$SURR_THREADS"
export MKL_NUM_THREADS="$SURR_THREADS"
export VECLIB_MAXIMUM_THREADS="$SURR_THREADS"
"$PYTHON_BIN" -m handover.run_paper_experiments \
    --barrier "$BARRIER" \
    --suites main ablation load_sweep robustness constellation \
    --ckpt-dir "$CKPT_DIR" \
    --out-dir "$RESULTS_DIR" \
    --threads "$SURR_THREADS" \
    ${overwrite_flag[@]+"${overwrite_flag[@]}"}

echo "[Step 2/3] Running Suite 6 (${CLOSED_LOOP_DURATION}s x ${#CL_SEEDS_ARR[@]} seeds, FULL 500 slots/s 2 ms MAPPO closed-loop) ..."
export OMP_NUM_THREADS="$CLOSED_LOOP_THREADS"
export MKL_NUM_THREADS="$CLOSED_LOOP_THREADS"
export VECLIB_MAXIMUM_THREADS="$CLOSED_LOOP_THREADS"
"$PYTHON_BIN" -m handover.run_paper_experiments \
    --barrier "$BARRIER" \
    --closed-loop-scheduler "$SCHEDULER" --suites closed_loop \
    --ckpt-dir "$CKPT_DIR" \
    --out-dir "$RESULTS_DIR" \
    --closed-loop-duration "$CLOSED_LOOP_DURATION" \
    --closed-loop-seeds "${CL_SEEDS_ARR[@]}" \
    --closed-loop-workers "$CLOSED_LOOP_WORKERS" \
    --threads "$CLOSED_LOOP_THREADS" \
    ${overwrite_flag[@]+"${overwrite_flag[@]}"}

echo "[Step 3/3] Generating all 12 publication figures & PAPER_SUMMARY.md ..."
"$PYTHON_BIN" -m handover.plot_results \
    --ckpt-dir "$CKPT_DIR" \
    --results-dir "$RESULTS_DIR"

echo ""
echo "[Summary] Key Comparison (Suite 1 Main, Suite 4a 2.0x Shadowing, Suite 6 Real 2ms MAPPO):"
"$PYTHON_BIN" - <<PY
import json, os
rdir = "$RESULTS_DIR"

def _show(title, res, keys, show_pw=False):
    print(f"\n--- {title} ---")
    hdr = f"  {'Method':22s} | {'HO':>6s} | {'PP%':>5s} | {'Out%':>5s} | {'Drop%':>5s}"
    if show_pw:
        hdr += f" | {'PW%':>5s}"
    hdr += f" | {'P95%':>5s} | {'C5%':>5s} | {'Tput':>5s} | {'Var':>7s} | {'Jain':>5s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for k in keys:
        if k not in res:
            continue
        m = res[k]["mean"]
        line = (
            f"  {k:22s} | {m['total_handovers']:6.1f} | {m['ping_pong_rate']*100:5.2f} | "
            f"{m['outage_rate']*100:5.2f} | {m['rt_drop_rate']*100:5.2f}"
        )
        if show_pw:
            line += f" | {m.get('post_warmup_rt_drop_rate', m['rt_drop_rate'])*100:5.2f}"
        line += (
            f" | {m.get('rt_drop_cell_p95', 0.0)*100:5.2f} | {m.get('rt_drop_cell_cvar05', 0.0)*100:5.2f} | "
            f"{m['effective_tput_mbps']:5.2f} | {m['load_variance']:7.2f} | {m['jain_fairness']:5.3f}"
        )
        print(line)

main_keys = ["Swap-HO", "MCMF-HO", "MAPPO-HO", "Hyst-MADQN", "Cell-RL", "MA-HGDQN", "TRA-HGDRL"]
p1 = os.path.join(rdir, "suite1_main_600s.json")
if os.path.exists(p1):
    _show("Suite 1: Main 600s (5 seeds)", json.load(open(p1))["results"], main_keys)

p4 = os.path.join(rdir, "suite4_robustness_600s.json")
if os.path.exists(p4):
    _show("Suite 4a: 2.0x Severe Shadowing (600s, 3 seeds)", json.load(open(p4))["by_shadow"]["2.00"], main_keys)

p6 = os.path.join(rdir, "suite6_mappo_closed_loop.json")
if os.path.exists(p6):
    _show(
        "Suite 6: Real 2ms MAPPO Closed-Loop",
        json.load(open(p6))["results"],
        main_keys + ["MA-HGDQN+Coord", "Linear barrier", "w/o Barrier", "TRA-HGDRL(w/o Coord)", "w/o Risk (inference)", "Gated CVaR", "w/o Risk", "w/o DistRL"],
        show_pw=True,
    )
PY

echo ""
echo "========================================================================="
echo " Unified OOD-Barrier Evaluation Finished! Inspect:"
echo "   1) $RESULTS_DIR/PAPER_SUMMARY.md"
echo "   2) $RESULTS_DIR/figures/fig6_mappo_closed_loop.png"
echo " Push results to an isolated branch for review:"
echo "   git checkout -b codex/ch4-ood-barrier-results"
echo "   git add $RESULTS_DIR"
echo "   git commit -m 'results(ch4): unified OOD-barrier Suite 1-6 results (120s 5-seed Suite 6)'"
echo "   git push -u origin codex/ch4-ood-barrier-results"
echo "   git checkout main"
echo "========================================================================="
