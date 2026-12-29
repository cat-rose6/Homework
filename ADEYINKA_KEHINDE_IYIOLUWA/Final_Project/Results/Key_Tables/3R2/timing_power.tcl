read_db {/content/Qwen35_Task3R2_jizaw2x3/repaired.odb}
read_liberty {/content/Qwen35_Task3H_R3_SKY130_Work/source/sky130_fd_sc_hd__tt_025C_1v80.lib}
read_sdc {/content/Qwen35_Task3R2_jizaw2x3/repaired.sdc}
set_thread_count 2
set_propagated_clock [all_clocks]
read_spef {/content/Qwen35_Task3R2_jizaw2x3/repaired.spef}
report_parasitic_annotation -report_unannotated
report_worst_slack -max -digits 3
report_tns -max -digits 3
report_checks -path_delay max -group_path_count 3 -digits 3
report_worst_slack -min -digits 3
report_tns -min -digits 3
report_checks -path_delay min -group_path_count 3 -digits 3
set_power_activity -input -activity 0.1 -duty 0.5
report_power
puts EXPERIMENT_DONE
