set path [file join $::env(PTD_RUN_DIR) ptd_gnn_guidance_routing_adj.tcl]
if {![file isfile $path]} {error "Missing PTD routing guidance: $path"}
uplevel #0 [list source $path]
foreach proc_name {ptd_apply_ndr ptd_apply_rc_adjustments} {
    if {[llength [info procs $proc_name]] != 1} {error "Missing $proc_name"}
    $proc_name
}
puts "PTD_TABLE3_PRE_GRT_OK"
