#!/usr/bin/env bash
# ============================================================================
# Automated 4-Way OpenROAD Evaluation & Model Training Runner
# Populates all [PENDING ORFS RUN] data in paper/main.tex using real OpenROAD.
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# --- User-overridable PDK / Design Paths ---
export DESIGN_NAME="${DESIGN_NAME:-alu32}"
export CLOCK_PERIOD="${CLOCK_PERIOD:-1.6}"
export TECH_LEF="${TECH_LEF:-}"
export CELL_LEF="${CELL_LEF:-}"
export LIB_FILE="${LIB_FILE:-}"
export NETLIST_V="${NETLIST_V:-}"
export SDC_FILE="${SDC_FILE:-}"
export PLACED_DEF="${PLACED_DEF:-}"

echo "=== [1/4] Checking Tools ==="
command -v openroad >/dev/null 2>&1 || { echo "Error: openroad not in PATH" >&2; exit 1; }
python3 -c "import torch; print('torch:', torch.__version__)"

mkdir -p experiments/dataset_pt weights project_results/sta project_results/figures

echo "=== [2/4] Building .pt Dataset from Sweep Runs ==="
for r in u30_d055 u30_d065 u40_d055 u40_d065 u50_d055 u50_d065; do
    if [[ -d "experiments/results/$r" ]] || [[ -d "$r" ]]; then
        openroad -python experiments/make_dataset.py "$r" experiments/dataset_pt || true
    fi
done

if ls experiments/dataset_pt/*.pt >/dev/null 2>&1; then
    echo "=== [3/4] Training PTDUnifiedModel ==="
    python3 -m ptd_gnn.train \
        --data-dir experiments/dataset_pt \
        --out-ckpt weights/ptd_gnn_best.pt \
        --epochs 100 \
        --device cpu
else
    echo "[WARN] No .pt files in experiments/dataset_pt; skipping training."
fi

if [[ -z "$PLACED_DEF" || -z "$TECH_LEF" || -z "$CELL_LEF" || -z "$LIB_FILE" || -z "$SDC_FILE" ]]; then
    echo "[INFO] Set TECH_LEF, CELL_LEF, LIB_FILE, NETLIST_V, SDC_FILE, PLACED_DEF to run 4-way OpenROAD signoff."
    exit 0
fi

echo "=== [4/4] Running Controlled Modes (paper1, paper2, full, ablations) ==="
for MODE in paper1 paper2 full no_flip no_area_rec no_steiner no_joint_bo uniform_rc; do
    OUT_M="results/runs_${MODE}"
    mkdir -p "$OUT_M"
    python3 openroad_flow/ptd_gnn_openroad_opt.py \
        --def-file "$PLACED_DEF" \
        --lef "$TECH_LEF" --lef "$CELL_LEF" \
        --lib "$LIB_FILE" \
        --sdc "$SDC_FILE" \
        --clock-period "$CLOCK_PERIOD" \
        --mode "$MODE" \
        --checkpoint weights/ptd_gnn_best.pt \
        --congestion-rpt project_results/orfs_reports/congestion.rpt \
        --out-dir "$OUT_M"

    export GUIDANCE_TCL="$OUT_M/ptd_gnn_guidance.tcl"
    export RC_ADJ_TCL="$OUT_M/ptd_gnn_guidance_routing_adj.tcl"
    export OUT_DEF="$OUT_M/routed.def"
    openroad -exit openroad_flow/run_ptd_gnn_flow.tcl | tee "$OUT_M/openroad_run.log"
done

python3 experiments/populate_paper_tables.py
echo "=== DONE: Check paper/main.tex and project_results/sta/final_comparison.md ==="
