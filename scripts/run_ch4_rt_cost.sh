#!/usr/bin/env bash
# Bash 3.2+ on macOS. No git operations or overwriting of paper checkpoints.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="$(command -v python3)"; fi
MODE="${1:-pilot}"
OUT="${OUT_DIR:-handover/results/rt_cost_pilot}"
BASE="${CKPT_DIR:-handover/checkpoints_paper}"
WORKERS="${WORKERS:-3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for f in "$BASE/wo_risk.pt" checkpoints/mappo-apg-local/mappo_bh.pt; do
    [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
"$PY" -c 'import torch, scipy, numpy, networkx, sgp4'
if [[ "$MODE" == smoke ]]; then OUT="$OUT/smoke_run"; fi
mkdir -p "$OUT"
echo "Mode=$MODE Python=$PY Output=$OUT Workers=$WORKERS"
run_train() {
    "$PY" -u -m handover.train_rt_cost --out "$OUT" --ckpt-dir "$BASE" "$@" 2>&1 | tee -a "$OUT/train.log"
}
run_eval() {
    "$PY" -u -m handover.eval_rt_cost --out "$OUT" --ckpt-dir "$BASE" --workers "$WORKERS" --phase "$1" \
        2>&1 | tee -a "$OUT/$1.log"
}
case "$MODE" in
    smoke)
        "$PY" -m unittest handover.tests.test_phase11_rt_cost -q
        run_train --episodes 3 --duration 40 --updates 8 --validate-every 3
        run_eval smoke
        ;;
    train|pilot)
        run_train --episodes "${EPISODES:-120}" --duration "${DURATION:-120}" \
            --updates "${UPDATES:-32}" --validate-every "${VAL_EVERY:-15}" --micro-every "${MICRO_EVERY:-0}"
        if [[ "$MODE" == pilot ]]; then run_eval validate; fi
        ;;
    validate) run_eval validate ;;
    confirm) run_eval confirm ;;
    *) echo "Usage: bash scripts/run_ch4_rt_cost.sh {smoke|pilot|train|validate|confirm}" >&2; exit 2 ;;
esac
echo "Completed: $OUT"
