#!/usr/bin/env bash
# Run a fresh ORFS variant; existing results are never overwritten.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ORFS_FLOW:?Set ORFS_FLOW to the OpenROAD-flow-scripts/flow directory}"
: "${DESIGN_CONFIG:?Set DESIGN_CONFIG to your existing alu32 config.mk}"
: "${PTD_CLOCK_NS:?Set PTD_CLOCK_NS to clock period of the same original SDC (ns)}"
: "${PTD_SET_RC_TCL:?Set PTD_SET_RC_TCL to the corresponding SKY130HD set_rc.tcl}"
MODE="${1:-full}"
TAG="${2:-ptd_table3_$(date -u +%Y%m%dT%H%M%SZ)}"
case "$MODE" in baseline|paper1|paper2|full) ;; *) echo "Invalid mode: $MODE" >&2; exit 2;; esac
[[ "$TAG" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Use a simple variant tag" >&2; exit 2; }
export PTD_REPO="$ROOT"
export PTD_MODE="$MODE"
export PTD_SEED="${PTD_SEED:-42}"
export PTD_CHECKPOINT="${PTD_CHECKPOINT:-}"
export PTD_OPENROAD="${PTD_OPENROAD:-$(command -v openroad || true)}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
if [[ "$MODE" != baseline ]]; then
  [[ -x "$PTD_OPENROAD" ]] || { echo "Set PTD_OPENROAD to an executable OpenROAD with Python support" >&2; exit 2; }
  [[ -f "$PTD_CHECKPOINT" ]] || {
    [[ "${PTD_ALLOW_UNTRAINED:-0}" == 1 && -z "$PTD_CHECKPOINT" ]] || {
      echo "No trained checkpoint: provide PTD_CHECKPOINT, or explicitly opt into a pilot with PTD_ALLOW_UNTRAINED=1." >&2; exit 2;
    }
    echo "WARNING: heuristic/untrained pilot; not the trained PTD-GNN result" >&2
  }
  grep -q -- '--set-rc-tcl' "$ROOT/openroad_flow/ptd_gnn_openroad_opt.py" || { echo "Apply optimizer_optional.patch first" >&2; exit 2; }
fi
[[ -f "$DESIGN_CONFIG" && -f "$PTD_SET_RC_TCL" && -f "$ORFS_FLOW/Makefile" ]]
ORFS_FLOW="$(realpath "$ORFS_FLOW")"
DESIGN_CONFIG="$(realpath "$DESIGN_CONFIG")"
export PTD_SET_RC_TCL="$(realpath "$PTD_SET_RC_TCL")"
if [[ -n "$PTD_CHECKPOINT" ]]; then export PTD_CHECKPOINT="$(realpath "$PTD_CHECKPOINT")"; fi
export PTD_OPENROAD
# The flow must be executed in the same installation/container that runs its baseline.
export PTD_RUN_DIR="$ROOT/results/table3/$TAG"
PLATFORM="${PLATFORM_NAME:-sky130hd}"
NICK="${DESIGN_NICKNAME_OVERRIDE:-alu32}"
LOGS="$ORFS_FLOW/logs/$PLATFORM/$NICK/$TAG"
REPORTS="$ORFS_FLOW/reports/$PLATFORM/$NICK/$TAG"
ODB="$ORFS_FLOW/results/$PLATFORM/$NICK/$TAG"
for dir in "$PTD_RUN_DIR" "$LOGS" "$REPORTS" "$ODB"; do
  [[ ! -e "$dir" ]] || { echo "Variant already exists: $dir. Use a new tag." >&2; exit 2; }
done
mkdir -p "$PTD_RUN_DIR"
HOOKS=()
if [[ "$MODE" != baseline ]]; then
  for hook in POST_GLOBAL_PLACE_TCL PRE_GLOBAL_ROUTE_TCL POST_GLOBAL_ROUTE_TCL; do
    grep -Rqs "$hook" "$ORFS_FLOW/scripts" || { echo "Your installed ORFS does not advertise $hook; inspect stage scripts." >&2; exit 2; }
  done
  HOOKS+=("POST_GLOBAL_PLACE_TCL=$ROOT/openroad_flow/table3_post_gp.tcl"
          "PRE_GLOBAL_ROUTE_TCL=$ROOT/openroad_flow/table3_pre_grt.tcl"
          "POST_GLOBAL_ROUTE_TCL=$ROOT/openroad_flow/table3_post_grt.tcl")
fi
# These ORFS command line assignments intentionally override hooks. Do not use if your design already requires custom hooks without chaining them.
{
  printf 'mode=%s\nvariant=%s\nclock_period_ns=%s\nseed=%s\n' "$MODE" "$TAG" "$PTD_CLOCK_NS" "$PTD_SEED"
  printf 'config=%s\n' "$DESIGN_CONFIG"
  git -C "$ROOT" rev-parse HEAD || true
  git -C "$(dirname "$ORFS_FLOW")" rev-parse HEAD || true
  sha256sum "$DESIGN_CONFIG" "$PTD_SET_RC_TCL"
  if [[ -n "$PTD_CHECKPOINT" ]]; then sha256sum "$PTD_CHECKPOINT"; else echo 'checkpoint=none'; fi
  if [[ -x "$PTD_OPENROAD" ]]; then "$PTD_OPENROAD" -version; fi
} > "$PTD_RUN_DIR/provenance.txt"
makecmd=(make -C "$ORFS_FLOW" "DESIGN_CONFIG=$DESIGN_CONFIG" "FLOW_VARIANT=$TAG" "${HOOKS[@]}")
if [[ -n "$PTD_OPENROAD" ]]; then makecmd+=("OPENROAD_EXE=$PTD_OPENROAD"); fi
"${makecmd[@]}" finish 2>&1 | tee "$PTD_RUN_DIR/make_finish.log"
if [[ "$MODE" != baseline ]]; then
  for marker in PTD_TABLE3_POST_GP_OK PTD_TABLE3_PRE_GRT_OK PTD_TABLE3_POST_GRT_OK; do
    grep -qF "$marker" "$PTD_RUN_DIR/make_finish.log" || grep -RqsF "$marker" "$LOGS" || { echo "Missing hook marker: $marker" >&2; exit 1; }
  done
fi
for file in 6_report.json 5_1_grt.json 5_2_route.json; do
  [[ -s "$LOGS/$file" ]] || { echo "Missing $LOGS/$file (check WORK_HOME, DESIGN_NICKNAME, and PLATFORM paths)" >&2; exit 1; }
done
[[ -s "$ODB/6_final.odb" ]] || { echo "Missing finished database $ODB/6_final.odb" >&2; exit 1; }
mkdir -p "$PTD_RUN_DIR/orfs_logs" "$PTD_RUN_DIR/orfs_reports"
# Save only the evidence necessary for the result; review permissions before publishing.
for file in 6_report.json 5_1_grt.json 5_2_route.json 5_1_grt.log 5_2_route.log 6_report.log; do
  [[ ! -f "$LOGS/$file" ]] || cp "$LOGS/$file" "$PTD_RUN_DIR/orfs_logs/"
done
for file in 6_finish.rpt 5_route_drc.rpt; do
  [[ ! -f "$REPORTS/$file" ]] || cp "$REPORTS/$file" "$PTD_RUN_DIR/orfs_reports/"
done
touch "$PTD_RUN_DIR/ORFS_FINISH_OK"
echo "Finished. Raw evidence: $PTD_RUN_DIR/orfs_logs"
