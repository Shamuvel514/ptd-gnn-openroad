# Runs on ORFS's own placed design, not a saved unrelated placement.
set repo $::env(PTD_REPO)
set out $::env(PTD_RUN_DIR)
file mkdir $out
write_def [file join $out input_gp.def]
write_sdc [file join $out input_gp.sdc]
set cmd [list $::env(PTD_OPENROAD) -exit -python [file join $repo openroad_flow ptd_gnn_openroad_opt.py] --def-file [file join $out input_gp.def] --sdc [file join $out input_gp.sdc] --clock-period $::env(PTD_CLOCK_NS) --mode $::env(PTD_MODE) --out-dir $out --seed $::env(PTD_SEED)]
foreach lef [list $::env(TECH_LEF) $::env(SC_LEF)] {lappend cmd --lef $lef}
if {[info exists ::env(ADDITIONAL_LEFS)]} {foreach lef $::env(ADDITIONAL_LEFS) {lappend cmd --lef $lef}}
foreach lib $::env(LIB_FILES) {lappend cmd --lib $lib}
lappend cmd --set-rc-tcl $::env(PTD_SET_RC_TCL)
if {$::env(PTD_CHECKPOINT) ne ""} {lappend cmd --checkpoint $::env(PTD_CHECKPOINT)}
if {[catch {exec {*}$cmd > [file join $out guidance.log] 2>@1} msg opts]} {
    error "PTD guidance generation failed: $msg; inspect $out/guidance.log"
}
foreach file {ptd_gnn_guidance.tcl ptd_gnn_guidance_routing_adj.tcl runtime_stats.json} {
    if {![file isfile [file join $out $file]]} {error "PTD did not produce $file"}
}
# The supplied patch makes formerly catch-wrapped guidance operations fail visibly.
# Source at global scope; script uses top-level OpenROAD variables.
uplevel #0 [list source [file join $out ptd_gnn_guidance.tcl]]
estimate_parasitics -placement
puts "PTD_TABLE3_POST_GP_OK"
