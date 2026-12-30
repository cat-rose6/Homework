proc read_mapped_saif {scope path} {
    set source [open $path rb]
    set temp ""
    try {
        if {[file extension $path] eq ".gz"} {zlib push gunzip $source}
        set prefix ""
        while {[gets $source line] >= 0} {
            if {[regexp {^\s*\(INSTANCE\s} $line]} {break}
            if {[regsub {^(\s*\()PROGRAM_VERSION([ \t]+")} $line {\1VERSION\2} line]} {
                set channel [file tempfile temp]
                try {
                    fconfigure $channel -translation binary
                    puts -nonewline $channel "$prefix$line\n"
                    chan copy $source $channel
                } finally {close $channel}
                break
            }
            append prefix $line "\n"
        }
        if {$temp eq ""} {set input $path} else {set input $temp}
        read_saif -scope $scope $input
    } finally {
        close $source
        if {$temp ne ""} {file delete $temp}
    }
}

set lanes $::env(LANES)
set prefix yosys_l$lanes
set out results/$prefix
read_liberty /opt/eda2/gpdk045/gsclib045_all_v4.4/gsclib045/timing/slow_vdd1v0_basicCells.lib
read_verilog $out/mapped.v
link_design llm_accel
set_cmd_units -time ns -capacitance fF
read_sdc $out/mapped.sdc
set regs [all_registers -clock core_clk -cells]
report_checks -path_delay max -digits 5 > ${prefix}_timing.rpt
report_checks -path_delay max -from $regs -to $regs -digits 5 > ${prefix}_reg_timing.rpt
read_mapped_saif tb_llm_accel/dut $out/activity/qk_head256_context129_l${lanes}_d64_20000ps.saif
report_activity_annotation > ${prefix}_activity.rpt
report_power -digits 6 > ${prefix}_power.rpt
