read_db {/content/Qwen35_Task3R2_jizaw2x3/repaired.odb}
read_liberty {/content/Qwen35_Task3H_R3_SKY130_Work/source/sky130_fd_sc_hd__tt_025C_1v80.lib}
read_sdc {/content/Qwen35_Task3R2_jizaw2x3/repaired.sdc}
set_thread_count 2
set_propagated_clock [all_clocks]
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file {/content/Qwen35_Task3R2_jizaw2x3/rcx_patterns.rules}
write_spef {/content/Qwen35_Task3R2_jizaw2x3/repaired.spef}
puts EXPERIMENT_DONE
