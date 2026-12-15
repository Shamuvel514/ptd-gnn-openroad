set plat $::env(HOME)/EDA/OpenROAD-flow-scripts/flow/platforms/sky130hd
set res  $::env(HOME)/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base
read_lef $plat/lef/sky130_fd_sc_hd.tlef
read_lef $plat/lef/sky130_fd_sc_hd_merged.lef
read_db $res/6_final.odb
puts "DB_OK"
exit
