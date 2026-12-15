read_liberty /home/sam/EDA/OpenROAD-flow-scripts/flow/objects/binary_libs/sky130hd/sky130_fd_sc_hd__tt_025C_1v80@12800135-1796907963-3ecc2bdd.blib
read_db /home/sam/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base/6_final.odb
read_sdc /home/sam/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base/6_final.sdc
source /home/sam/EDA/OpenROAD-flow-scripts/flow/platforms/sky130hd/setRC.tcl
estimate_parasitics -placement
puts "=== WNS ==="; report_wns
puts "=== TNS ==="; report_tns
puts "=== AREA ==="; report_design_area
puts "=== WORST SETUP PATH ==="
report_checks -path_delay max -fields {slew cap fanout}
puts "=== WORST HOLD PATH ==="
report_checks -path_delay min
exit
