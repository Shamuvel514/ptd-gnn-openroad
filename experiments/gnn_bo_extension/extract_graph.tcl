read_db $::env(PTD_INPUT_ODB)
set block [ord::get_db_block]
set dbu [$block getDbUnitsPerMicron]
set fp [open $::env(PTD_GRAPH_TSV) w]
set i 0
set ids [dict create]
foreach inst [$block getInsts] {
    set master [$inst getMaster]
    set loc [$inst getLocation]
    set w [expr {double([$master getWidth])/$dbu}]
    set h [expr {double([$master getHeight])/$dbu}]
    dict set ids [$inst getName] $i
    puts $fp "C\t$i\t[expr {double([lindex $loc 0])/$dbu}]\t[expr {double([lindex $loc 1])/$dbu}]\t$w\t$h"
    incr i
}
foreach net [$block getNets] {
    if {[$net getSigType] eq "POWER" || [$net getSigType] eq "GROUND"} { continue }
    set cells {}
    foreach term [$net getITerms] {
        set inst [$term getInst]
        set name [$inst getName]
        if {[dict exists $ids $name]} { lappend cells [dict get $ids $name] }
    }
    set cells [lsort -unique -integer $cells]
    if {[llength $cells] < 2} { continue }
    puts $fp "N\t$i"
    foreach j $cells { puts $fp "E\t$j\t$i" }
    incr i
}
close $fp
