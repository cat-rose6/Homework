read_db {/content/Qwen35_Task3R2_jizaw2x3/r1_input.odb}
read_liberty {/content/Qwen35_Task3H_R3_SKY130_Work/source/sky130_fd_sc_hd__tt_025C_1v80.lib}
read_sdc {/content/Qwen35_Task3R2_jizaw2x3/r1_input.sdc}
set_thread_count 2
set_propagated_clock [all_clocks]
proc netname {term} {
    set n [$term getNet]
    if {$n eq "NULL"} {return "__UNCONNECTED__"}
    return [$n getName]
}
proc snapshot {b} {
    set result [dict create]
    foreach i [$b getInsts] {
        set name [$i getName]
        dict set result [list INST $name] [[$i getMaster] getName]
        foreach t [$i getITerms] {
            dict set result [list ITERM $name [[$t getMTerm] getName]] [netname $t]
        }
    }
    foreach t [$b getBTerms] {dict set result [list BTERM [$t getName]] [netname $t]}
    return $result
}

set_routing_layers -signal met1-met5 -clock met3-met5
set b [ord::get_db_block]
set old [snapshot $b]
if {[llength [$b getInsts]] != 25558} {error "Wrong R1 database"}
puts "R_INPUT_RECORDS [dict size $old]"
puts "BASELINE_ANTENNA_BEGIN"
check_antennas -report_file baseline_antenna.rpt
puts "BASELINE_ANTENNA_END"
# Same post-DRT sequence as pinned ORFS detail_route.tcl.
set changed [repair_antennas -ratio_margin 20]
puts "REPAIR_RETURN $changed"
if {!$changed} {
    puts "NO_REPAIR_RETURNED"
    puts EXPERIMENT_DONE
    exit
}
# Supply patterns inherited from the verified PDN platform.
foreach p {^VDD$ ^VDDPE$ ^VDDCE$ VPWR VPB} {add_global_connection -net VDD -inst_pattern {.*} -pin_pattern $p}
foreach p {^VSS$ ^VSSE$ VGND VNB} {add_global_connection -net VSS -inst_pattern {.*} -pin_pattern $p}
global_connect
check_placement -verbose
detailed_route -output_drc repaired_drc.rpt -verbose 1
write_db repaired.odb
write_def repaired.def
write_sdc repaired.sdc
puts "R_DRVS [detailed_route_num_drvs]"
puts "R_ROUTED [expr {[design_is_routed -verbose] ? 1 : 0}]"
set b [ord::get_db_block]
set new [snapshot $b]
dict for {key value} $old {
    if {![dict exists $new $key] || [dict get $new $key] ne $value} {error "Changed original connectivity: $key"}
}
puts "R_ORIGINAL_RECORDS [dict size $old]"
set added 0
set bad 0
foreach i [$b getInsts] {
    if {![dict exists $old [list INST [$i getName]]]} {
        incr added
        set master [[$i getMaster] getName]
        if {![string match sky130_fd_sc_hd__diode_* $master]} {error "Unexpected new cell $master"}
        foreach t [$i getITerms] {
            set m [$t getMTerm]; set pn [$m getName]; set expected ""
            if {[$m getSigType] eq "POWER" || $pn in {VDD VDDPE VDDCE VPWR VPB}} {set expected VDD}
            if {[$m getSigType] eq "GROUND" || $pn in {VSS VSSE VGND VNB}} {set expected VSS}
            if {$expected ne "" && [netname $t] ne $expected} {incr bad}
        }
    }
}
puts "R_ADDED_DIODES $added"
puts "R_BAD_SUPPLY $bad"
set total 0
set missing 0
set f [open repaired_required_nets.txt w]
foreach n [$b getNets] {
    if {[$n getSigType] in {POWER GROUND}} {continue}
    if {[llength [$n getITerms]]+[llength [$n getBTerms]] < 2} {continue}
    incr total
    puts $f [$n getName]
    if {[$n getWire] eq "NULL"} {incr missing}
}
close $f
puts "R_REQUIRED $total"
puts "R_MISSING $missing"
check_placement -verbose
foreach name {VDD VSS} {
    puts "GRID_${name}_BEGIN"
    check_power_grid -net $name -error_file "repaired_grid_${name}_errors.rpt"
    puts "GRID_${name}_END"
}
puts "FINAL_ANTENNA_BEGIN"
check_antennas -report_file repaired_antenna.rpt
puts "FINAL_ANTENNA_END"
puts EXPERIMENT_DONE
