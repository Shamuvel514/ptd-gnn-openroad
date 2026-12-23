read_db $::env(INPUT_ODB)
set block [ord::get_db_block]
set dbu [$block getDbUnitsPerMicron]
set out $::env(OUTPUT_DIR)
file mkdir $out
set fp [open [file join $out cells.tsv] w]
puts $fp "instance\tmaster\tx\ty\tarea"
foreach inst [$block getInsts] {
    set m [$inst getMaster]
    set loc [$inst getLocation]
    set x [expr {double([lindex $loc 0])/$dbu}]
    set y [expr {double([lindex $loc 1])/$dbu}]
    set area [expr {double([$m getWidth])*[$m getHeight]/$dbu/$dbu}]
    puts $fp "[$inst getName]\t[$m getName]\t$x\t$y\t$area"
}
close $fp
set fp [open [file join $out masters.tsv] w]
puts $fp "master\tarea"
foreach lib [[ord::get_db] getLibs] {
    foreach m [$lib getMasters] {
        set area [expr {double([$m getWidth])*[$m getHeight]/$dbu/$dbu}]
        puts $fp "[$m getName]\t$area"
    }
}
close $fp
set core [$block getCoreArea]
set fp [open [file join $out core.tsv] w]
puts $fp "[expr {double([$core xMin])/$dbu}]\t[expr {double([$core yMin])/$dbu}]\t[expr {double([$core xMax])/$dbu}]\t[expr {double([$core yMax])/$dbu}]"
close $fp
set fp [open [file join $out pins.tsv] w]
puts $fp "net\tinstance\tpin\tdirection"
foreach net [$block getNets] {
    if {[$net isSpecial] || [$net getSigType] eq "CLOCK"} { continue }
    foreach iterm [$net getITerms] {
        set it [$iterm getInst]
        set mt [$iterm getMTerm]
        set s [$mt getIoType]
        if {$s ne "INPUT" && $s ne "OUTPUT"} {continue}
        puts $fp "[$net getName]\t[$it getName]\t[$mt getName]\t$s"
    }
}
close $fp
puts "GRAPH_EXPORT_OK $out"
