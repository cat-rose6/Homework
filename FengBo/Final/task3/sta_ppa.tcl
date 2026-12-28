# OpenROAD / OpenSTA 静态时序与功耗签核脚本 (Google SkyWater 130nm: sky130hd, TT 1.8V 25C)
set pdk /OpenROAD-flow-scripts/flow/platforms/sky130hd
set bb_v  [expr {[info exists ::env(BB_VERILOG)]  ? $::env(BB_VERILOG)  : "/work/task3/result/sram_bb.v"}]
set net_v [expr {[info exists ::env(NET_VERILOG)] ? $::env(NET_VERILOG) : "/work/task3/result/accelerator_synth.v"}]
set top   [expr {[info exists ::env(TOP_MODULE)]  ? $::env(TOP_MODULE)  : "accelerator_top"}]

read_lef $pdk/lef/sky130_fd_sc_hd.tlef
read_lef $pdk/lef/sky130_fd_sc_hd_merged.lef
read_liberty $pdk/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
if {[file exists $bb_v] && [file size $bb_v] > 0} {
    read_verilog $bb_v
}
read_verilog $net_v
link_design $top

# 130nm 线负载与时钟约束 (100 MHz / 10 ns; sky130hd 电容单位为 pF，0.005 pF = 5 fF)
set_wire_load_model -name Medium
create_clock -name clk -period 10.0 [get_ports clk]
set_input_transition 0.15 [all_inputs]
set_input_delay  -clock clk 1.00 [all_inputs -no_clocks]
set_output_delay -clock clk 1.00 [all_outputs]
set_load 0.005 [all_outputs]

# 4KB 片上 SRAM 黑盒边界约束 (SkyWater 130nm OpenRAM 读访问 2.50 ns / 建立 0.50 ns)
set sram_rd [get_pins -quiet {u_wgt_buf/rdata*}]
if {[llength $sram_rd] > 0} {
    set_input_delay -clock clk 2.50 $sram_rd
}
set sram_in [get_pins -quiet {u_wgt_buf/we u_wgt_buf/waddr* u_wgt_buf/wdata* u_wgt_buf/re u_wgt_buf/raddr*}]
if {[llength $sram_in] > 0} {
    set_output_delay -clock clk 0.50 $sram_in
}

puts "=== OpenROAD Design Area (SkyWater 130nm sky130hd) ==="
report_design_area

puts "\n=== OpenROAD Minimum Clock Period (Fmax) ==="
report_clock_min_period

puts "\n=== OpenROAD Critical Path (Setup Max) ==="
report_checks -path_delay max -fields {slew cap input_pins net fanout} -digits 3

puts "\n=== OpenROAD Power Report (100 MHz / 10 ns, activity=0.2) ==="
set_power_activity -input -activity 0.20
report_power -digits 4
