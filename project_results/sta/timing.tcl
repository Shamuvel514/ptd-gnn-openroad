set plat $::env(HOME)/EDA/OpenROAD-flow-scripts/flow/platforms/sky130hd
set res  $::env(HOME)/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base
read_lef $plat/lef/sky130_fd_sc_hd.tlef
read_lef $plat/lef/sky130_fd_sc_hd_merged.lef
read_db $res/6_final.odb
read_liberty /home/sam/EDA/OpenROAD-flow-scripts/flow/objects/binary_libs/sky130hd/sky130_fd_sc_hd__tt_025C_1v80@12800135-1796907963-3ecc2bdd.blib
read_sdc $res/6_final.sdc
source $plat/setRC.tcl
estimate_parasitics -placement
report_wns
report_tns
report_design_area
report_checks -path_delay max -fields {slew cap fanout}
exit
