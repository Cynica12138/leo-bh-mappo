#!/usr/bin/env bash
# Compatible with the system Bash on macOS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODE="${1:-all}"
PY="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="$(command -v "$PY")" || { echo "Set PYTHON_BIN to your Python executable" >&2; exit 1; }; fi
BASE="${OUT_DIR:-handover/results/rt_cost_feedback}"
WORKERS="${WORKERS:-3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" -c 'import torch, numpy, scipy, networkx, sgp4'
case "$MODE" in
    all|smoke|screen|train|pilot|confirm) ;;
    *) echo "Usage: bash scripts/run_ch4_rt_feedback.sh {all|smoke|screen|train|pilot|confirm}" >&2; exit 2 ;;
esac
mkdir -p "$BASE"
run_stage() {
    echo "Running $1 in $2 with $WORKERS workers"
    "$PY" -u -m handover.eval_rt_feedback "$1" --out "$2" --workers "$WORKERS" 2>&1 | tee -a "$BASE/$1.log"
}
if [[ "$MODE" == smoke || "$MODE" == all ]]; then
    "$PY" -m unittest handover.tests.test_phase11_rt_cost handover.tests.test_phase12_rt_feedback -q
    run_stage smoke "$BASE/check"
fi
if [[ "$MODE" != smoke ]]; then
    run_stage "$MODE" "$BASE/run"
fi
if [[ "$MODE" == all ]]; then
    "$PY" - "$BASE" <<'PY'
import sys
import tarfile
from pathlib import Path
base = Path(sys.argv[1])
out = base / "feedback-review.tar.gz"
with tarfile.open(out, "w:gz") as tar:
    for f in sorted((base / "run").glob("**/*")):
        if f.is_file() and f.suffix in (".json", ".md", ".pt") and not f.parent.name.startswith("cases-"):
            tar.add(f, arcname=str(f.relative_to(base)))
print("Local review bundle:", out)
PY
fi
