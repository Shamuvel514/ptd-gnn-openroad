#!/usr/bin/env bash
# Plain-ORFS sweep on alu32: one run per (utilization, density) pair.
# Each run gets its own FLOW_VARIANT so outputs don't overwrite each other.
ORFS=$HOME/EDA/OpenROAD-flow-scripts/flow
REPO=$HOME/EDA/OpenROAD-flow-scripts/ptd-gnn-openroad
LOGS=$REPO/experiments/results/logs
mkdir -p "$LOGS"
CONFIG=./designs/sky130hd/alu32/config.mk
cd "$ORFS" || exit 1
for u in 30 40 50; do
  for d in 0.55 0.65; do
    V=u${u}_d${d/./}
    echo "== $V"
    make DESIGN_CONFIG=$CONFIG FLOW_VARIANT=$V \
         CORE_UTILIZATION=$u PLACE_DENSITY=$d > "$LOGS/$V.log" 2>&1
    echo "exit=$?" >> "$LOGS/$V.log"
  done
done
