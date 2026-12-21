# ============================================================================
# ORFS Native Hook Script for PTD-GNN-OpenROAD
# Drop directly into OpenROAD-flow-scripts config.mk via:
#   export POST_GP_TCL = $(PWD)/../ptd-gnn-openroad/openroad_flow/run_orfs_ptd_hook.tcl
# ============================================================================

set PTD_GUIDANCE_DIR [expr {[info exists ::env(PTD_GUIDANCE_DIR)] ? $::env(PTD_GUIDANCE_DIR) : "results/ptd_gnn"}]
set PTD_GUIDANCE_TCL "$PTD_GUIDANCE_DIR/ptd_gnn_guidance.tcl"
set PTD_RC_ADJ_TCL   "$PTD_GUIDANCE_DIR/ptd_gnn_guidance_routing_adj.tcl"

proc ptd_orfs_post_gp_hook {} {
    global PTD_GUIDANCE_TCL
    if { [file exists $PTD_GUIDANCE_TCL] } {
        puts "\[PTD-GNN-ORFS\] Applying pre-detailed-placement physical, timing & PA guidance..."
        source $PTD_GUIDANCE_TCL
        estimate_parasitics -placement
    } else {
        puts "\[PTD-GNN-ORFS\] Warning: $PTD_GUIDANCE_TCL not found; skipping pre-DPL guidance."
    }
}

proc ptd_orfs_pre_grt_hook {} {
    global PTD_RC_ADJ_TCL
    if { [file exists $PTD_RC_ADJ_TCL] } {
        source $PTD_RC_ADJ_TCL
        if { [info procs ptd_apply_ndr] ne "" } {
            puts "\[PTD-GNN-ORFS\] Applying critical-net NDR spacing..."
            ptd_apply_ndr
        }
        if { [info procs ptd_apply_rc_adjustments] ne "" } {
            puts "\[PTD-GNN-ORFS\] Applying directional RC-2++ global routing adjustments..."
            ptd_apply_rc_adjustments
        }
    }
}

proc ptd_orfs_post_grt_hook {} {
    if { [info procs ptd_clear_rc_adjustments] ne "" } {
        puts "\[PTD-GNN-ORFS\] Restoring original routing capacity before detailed_route..."
        ptd_clear_rc_adjustments
    }
}

# Execute automatically if sourced directly at POST_GP stage
if { ![info exists ::env(PTD_HOOK_LIBRARY_ONLY)] } {
    ptd_orfs_post_gp_hook
}
