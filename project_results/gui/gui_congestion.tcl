read_liberty /home/sam/EDA/OpenROAD-flow-scripts/flow/objects/binary_libs/sky130hd/sky130_fd_sc_hd__tt_025C_1v80@12800135-1796907963-3ecc2bdd.blib
read_db /home/sam/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base/5_1_grt.odb
read_sdc /home/sam/EDA/OpenROAD-flow-scripts/flow/results/sky130hd/alu32/base/5_1_grt.sdc
source /home/sam/EDA/OpenROAD-flow-scripts/flow/platforms/sky130hd/setRC.tcl
set_global_routing_layer_adjustment met1 0.1
set_global_routing_layer_adjustment met2 0.1
set_global_routing_layer_adjustment met3 0.1
set_global_routing_layer_adjustment met4 0.1
set_global_routing_layer_adjustment met5 0.1
global_route -congestion_report_file /home/sam/ptd_out/congestion_gui.rpt -congestion_iterations 10 -use_cugr
