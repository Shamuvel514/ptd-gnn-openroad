read_liberty /home/sam/EDA/OpenROAD-flow-scripts/flow/objects/binary_libs/sky130hd/sky130_fd_sc_hd__tt_025C_1v80@12800135-1796907963-3ecc2bdd.blib
read_db /home/sam/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base/2_1_floorplan.odb
read_sdc /home/sam/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base/2_1_floorplan.sdc
source /home/sam/EDA/OpenROAD-flow-scripts/flow/platforms/sky130hd/setRC.tcl
estimate_parasitics -placement
puts "===== STAGE: floorplan ====="
report_wns
report_tns
report_design_area
report_checks -path_delay max -fields {slew cap fanout} -digits 3
report_checks -path_delay min -digits 3
report_check_types -max_slew -max_capacitance -max_fanout -violators
exit
