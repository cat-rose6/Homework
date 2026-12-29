# TASK 3C — illustrative, PRE-LAYOUT Nangate45 typical corner constraints
# Design is NOT routed: no SPEF, extracted wires, CTS or clock insertion model.
# Time unit: ns; capacitance unit: pF (according to Nangate45 Liberty).
create_clock -name core_clk -period 10.0 [get_ports clk]
set_clock_uncertainty -setup 0.1 [get_clocks core_clk]
set_false_path -from [get_ports rst_n]
# Nonclock, nonreset primary inputs; wildcard matches bus bit ports.
foreach name {cmd_valid cmd_op k_length weight_is_int4 seq_len head_dim requant_multiplier_q16 dequant_scale_q8 bus_valid bus_write bus_target bus_addr bus_wdata} {
    set p [get_ports ${name}*]
    set_input_delay -max 1.0 -clock core_clk $p
    set_input_delay -min 0.2 -clock core_clk $p
    set_input_transition 0.05 $p
}
set_output_delay -max 1.0 -clock core_clk [all_outputs]
set_output_delay -min 0.0 -clock core_clk [all_outputs]
set_load 0.01 [all_outputs]
