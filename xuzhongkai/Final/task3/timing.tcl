read_liberty $::env(LIB)
read_verilog $::env(NET)
link_design engine
create_clock -name core -period 80 [get_ports clk]
set_input_delay 2 -clock core [lsearch -all -inline -not -exact [all_inputs] [lindex [get_ports clk] 0]]
set_output_delay 2 -clock core [all_outputs]
set_load 0.01 [all_outputs]
set_power_activity -input -activity 0.1 -duty 0.5
report_checks -path_delay max -digits 4
report_power -digits 6
exit
