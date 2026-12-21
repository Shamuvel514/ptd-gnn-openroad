# ============================================================================
# PTD-GNN-OpenROAD: End-to-End Physical, Timing & PA/RC DRC Optimization Flow
# Native OpenROAD Tcl Flow (tested syntax with OpenROAD 2.0+ commands)
# ============================================================================

# --- User Design Parameters (override via environment or -vars) ---
set DESIGN_NAME     [expr {[info exists ::env(DESIGN_NAME)] ? $::env(DESIGN_NAME) : "aes_cipher_top"}]
set TECH_LEF        [expr {[info exists ::env(TECH_LEF)] ? $::env(TECH_LEF) : "sky130hd.tlef"}]
set CELL_LEF        [expr {[info exists ::env(CELL_LEF)] ? $::env(CELL_LEF) : "sky130_fd_sc_hd.lef"}]
set LIB_FILE        [expr {[info exists ::env(LIB_FILE)] ? $::env(LIB_FILE) : "sky130_fd_sc_hd__tt_025C_1v80.lib"}]
set NETLIST_V       [expr {[info exists ::env(NETLIST_V)] ? $::env(NETLIST_V) : "synth.v"}]
set SDC_FILE        [expr {[info exists ::env(SDC_FILE)] ? $::env(SDC_FILE) : "design.sdc"}]
set PLACED_DEF      [expr {[info exists ::env(PLACED_DEF)] ? $::env(PLACED_DEF) : ""}]
set GUIDANCE_TCL    [expr {[info exists ::env(GUIDANCE_TCL)] ? $::env(GUIDANCE_TCL) : "results/ptd_gnn_guidance.tcl"}]
set RC_ADJ_TCL      [expr {[info exists ::env(RC_ADJ_TCL)] ? $::env(RC_ADJ_TCL) : "results/ptd_gnn_guidance_routing_adj.tcl"}]
set OUT_DEF         [expr {[info exists ::env(OUT_DEF)] ? $::env(OUT_DEF) : "results/routed.def"}]

# --- 1. Load Technology, Netlist, Floorplan & Constraints ---
read_lef $TECH_LEF
read_lef $CELL_LEF
read_liberty $LIB_FILE

if { $PLACED_DEF ne "" && [file exists $PLACED_DEF] } {
    read_def $PLACED_DEF
    read_sdc $SDC_FILE
    make_tracks
} else {
    read_verilog $NETLIST_V
    link_design $DESIGN_NAME
    read_sdc $SDC_FILE
    initialize_floorplan -utilization 55 -aspect_ratio 1.0 -core_space 4.0 -site unithd
    make_tracks
    place_pins -hor_layers met3 -ver_layers met2
    # --- 2. Global Placement (Initial Anchor for PTD-GNN Feature Extraction) ---
    global_placement -density 0.60 -overflow 0.10
}
if { [info exists ::env(SET_RC_TCL)] && [file exists $::env(SET_RC_TCL)] } {
    source $::env(SET_RC_TCL)
} else {
    set_wire_rc -signal -layer met2
    set_wire_rc -clock -layer met3
}
estimate_parasitics -placement

puts "=== \[PTD-GNN\] Pre-Guidance Timing & Area ==="
report_wns
report_tns
report_design_area

# --- 3. Apply PTD-GNN Physical, Timing & PA-2+ Guidance ---
# Applies:
#   (a) GAT^s gate sizing & slack-guarded area recovery (`replace_cell`)
#   (b) GAT^b Steiner-merged congestion-aware buffer trees (`odb::dbInst_create`)
#   (c) PA-2+ Joint BO whitespace perturbation + `set_placement_padding`
#   (d) GAT^t RC-aware `group_path -weight`
if { [file exists $GUIDANCE_TCL] } {
    puts "=== \[PTD-GNN\] Sourcing Guidance Tcl: $GUIDANCE_TCL ==="
    source $GUIDANCE_TCL
}

# Legalize & refine placement under bounded displacement
detailed_placement -max_displacement 5 -disallow_one_site_gaps
check_placement -verbose

# Incremental resizer refinement leveraging PTD-GNN path groups & freed whitespace
estimate_parasitics -placement
repair_design -slew_margin 10 -cap_margin 10 -max_utilization 75
repair_timing -setup -hold
detailed_placement -max_displacement 3

puts "=== \[PTD-GNN\] Post-Detail-Placement Timing & Area ==="
report_wns
report_tns
report_design_area

# --- 4. RC-2+ Congestion-Aware Global Routing & Clean Detailed Routing ---
if { [file exists $RC_ADJ_TCL] } {
    source $RC_ADJ_TCL
    puts "=== \[PTD-GNN\] Applying RC-2+ Global Routing Region Adjustments ==="
    ptd_apply_rc_adjustments
}

# Standard baseline layer reserve + localized RC-2+ adjustments guide detours around hotspots
set_global_routing_layer_adjustment met1-met3 0.20
global_route -congestion_iterations 50 -allow_congestion -verbose

# Restore original routing capacity before detailed routing (Paper 2 Sec. 5.3)
if { [info procs ptd_clear_rc_adjustments] ne "" } {
    puts "=== \[PTD-GNN\] Restoring Original Routing Resources for Detailed Routing ==="
    ptd_clear_rc_adjustments
}

set DRC_RPT "[file dirname $OUT_DEF]/drc_report.rpt"
if { [catch { detailed_route -output_drc $DRC_RPT -verbose 1 } _drt_err] } {
    puts "=== \[PTD-GNN\] WARNING: detailed_route exited with: $_drt_err ==="
}

# --- 5. Post-Route Signoff Parasitic Extraction & Reporting ---
estimate_parasitics -global_routing
puts "=== \[PTD-GNN\] Final Post-Route PPA Summary ==="
report_wns
report_tns
report_design_area
write_def $OUT_DEF
