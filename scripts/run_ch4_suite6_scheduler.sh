#!/usr/bin/env bash
# Evaluation only. One frozen Chapter 3 scheduler for all Chapter 4 policies.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then PY="$(command -v python3)"; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
scheduler="${SCHEDULER:-mappo_coop}"
workers="${WORKERS:-3}"
ckpt="${CKPT_DIR:-handover/checkpoints_paper}"
out="${OUT_DIR:-handover/results/suite6_scheduler}/$scheduler"
case "${1:-full}" in
    smoke) duration=1; seeds=(1001); out="$out/smoke" ;;
    full) duration=120; seeds=(1001 1002 1003 1004 1005); out="$out/full" ;;
    *) echo "Usage: bash scripts/run_ch4_suite6_scheduler.sh [smoke|full]" >&2; exit 2 ;;
esac
for model in tra_hgdrl ma_hgdqn hyst_madqn cell_rl mappo_ho wo_risk wo_distrl; do
    [[ -s "$ckpt/$model.pt" ]] || { echo "Missing $ckpt/$model.pt" >&2; exit 1; }
done
"$PY" -u -m handover.run_paper_experiments --suites closed_loop \
    --closed-loop-scheduler "$scheduler" --barrier adaptive --ckpt-dir "$ckpt" \
    --closed-loop-seeds "${seeds[@]}" --closed-loop-duration "$duration" \
    --closed-loop-workers "$workers" --threads 1 --out-dir "$out"

"$PY" - "$out" "$scheduler" <<'PY'
from pathlib import Path
import json
import sys
from handover.run_paper_experiments import ALL_MAIN_ORDER
from handover.plot_results import plot_fig6_closed_loop, write_markdown_summary

root = Path(sys.argv[1])
d = json.loads((root / "suite6_mappo_closed_loop.json").read_text())
missing = set(ALL_MAIN_ORDER) - d["results"].keys()
if missing or d["service_mode"] != sys.argv[2] or d["micro_slots_per_s"] != 500:
    raise RuntimeError(f"Invalid Suite 6 protocol or missing policies {missing}")
for name, row in d["results"].items():
    stamp = row["evaluation"]
    if (stamp["mode"] != d["service_mode"] or stamp["scheduler_sha256"] != d["scheduler_sha256"]
            or row["seeds"] != d["seeds"] or len(row["cases"]) != len(d["seeds"])):
        raise RuntimeError(f"Scheduler or seed mismatch for {name}")
plot_fig6_closed_loop(str(root), str(root / "figures"))
write_markdown_summary(str(root), None, None, None, None, None, d)
print(d["scheduler"], len(d["results"]), "policies verified", root)
PY
