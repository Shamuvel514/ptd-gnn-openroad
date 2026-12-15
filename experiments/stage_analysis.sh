#!/usr/bin/env bash
# Per-stage timing/area report for the ORFS alu32 run.
set -u
FLOW=$HOME/EDA/OpenROAD-flow-scripts/flow
PLAT=$FLOW/platforms/sky130hd
RES=$FLOW/results/sky130hd/alu32/base
OUT=$HOME/EDA/OpenROAD-flow-scripts/ptd-gnn-openroad/project_results/stages
export PATH=$HOME/EDA/OpenROAD-flow-scripts/tools/install/OpenROAD/bin:$PATH
BLIB=$(ls $FLOW/objects/binary_libs/sky130hd/*.blib | head -1)
mkdir -p "$OUT"

STAGES="floorplan:2_1_floorplan.odb
placement:3_5_place_dp.odb
cts:4_1_cts.odb
global_route:5_1_grt.odb
detailed_route:5_2_route.odb
final:6_final.odb"

echo "$STAGES" | while IFS=: read -r NAME ODBFILE; do
  ODB=$RES/$ODBFILE
  SDC=${ODB%.odb}.sdc
  if [ ! -f "$ODB" ]; then echo "[$NAME] missing $ODB"; continue; fi

  cat > "$OUT/$NAME.tcl" << TCL
read_liberty $BLIB
read_db $ODB
read_sdc $SDC
source $PLAT/setRC.tcl
estimate_parasitics -placement
puts "===== STAGE: $NAME ====="
report_wns
report_tns
report_design_area
report_checks -path_delay max -fields {slew cap fanout} -digits 3
report_checks -path_delay min -digits 3
report_check_types -max_slew -max_capacitance -max_fanout -violators
exit
TCL
  openroad -exit "$OUT/$NAME.tcl" > "$OUT/$NAME.txt" 2>&1
  echo "[$NAME] done -> $OUT/$NAME.txt"
  grep -E "^wns|^tns|Design area" "$OUT/$NAME.txt"
done

cp $FLOW/reports/sky130hd/alu32/base/*congestion*.rpt "$OUT/" 2>/dev/null
cp $FLOW/reports/sky130hd/alu32/base/5_route_drc.rpt "$OUT/" 2>/dev/null
cp $FLOW/reports/sky130hd/alu32/base/6_finish.rpt "$OUT/" 2>/dev/null
echo "Done. Stage reports in $OUT"
