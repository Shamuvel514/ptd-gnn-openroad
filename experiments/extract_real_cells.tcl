read_db $::env(INPUT_ODB)

set block [ord::get_db_block]
set dbu [$block getDbUnitsPerMicron]

set fp [open $::env(OUTPUT_TSV) w]

puts $fp "instance\tmaster\tx_um\ty_um\twidth_um\theight_um\tarea_um2\torientation\tstatus"

set count 0

foreach inst [$block getInsts] {

    set master [$inst getMaster]

    set name [$inst getName]
    set cell [$master getName]

    set location [$inst getLocation]

    set x [expr {double([lindex $location 0]) / $dbu}]
    set y [expr {double([lindex $location 1]) / $dbu}]

    set width [expr {double([$master getWidth]) / $dbu}]
    set height [expr {double([$master getHeight]) / $dbu}]

    set area [expr {$width * $height}]

    set orient [$inst getOrient]
    set status [$inst getPlacementStatus]

    puts $fp "$name\t$cell\t$x\t$y\t$width\t$height\t$area\t$orient\t$status"

    incr count
}

close $fp

puts "EXTRACTED CELLS: $count"
puts "SAVED: $::env(OUTPUT_TSV)"
