# Usage: STAGE_ODB=<path to .odb> STAGE_SDC=<path to .sdc> openroad -exit verify_stage.tcl
set plat $::env(HOME)/EDA/OpenROAD-flow-scripts/flow/platforms/sky130hd
set blib [lindex [glob $::env(HOME)/EDA/OpenROAD-flow-scripts/flow/objects/binary_libs/sky130hd/*.blib] 0]

read_liberty $blib
read_db $::env(STAGE_ODB)
read_sdc $::env(STAGE_SDC)
source $plat/setRC.tcl
estimate_parasitics -placement

puts "=== 1. STA: setup and hold ==="
report_worst_slack -max
report_worst_slack -min
report_tns
report_wns
report_checks -path_delay max -digits 3 -fields {slew cap fanout}
report_checks -path_delay min -digits 3
report_clock_skew

puts "=== 2. STA: electrical violations ==="
report_check_types -max_slew -max_capacitance -max_fanout -violators

puts "=== 3. Placement ==="
check_placement -verbose
report_design_area

puts "=== 4. Routing and antennas ==="
check_antennas

puts "=== END ==="
exit
