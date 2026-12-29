// Task 3A: fixed and identical reduced-buffer workload dimensions.
// This wrapper is NOT a full Qwen3.5 inference accelerator.
module task3a_lane4_top (
    input wire clk, rst_n,
    input wire cmd_valid,
    input wire [1:0] cmd_op,
    input wire [11:0] k_length,
    input wire weight_is_int4,
    input wire [7:0] seq_len, head_dim,
    input wire [15:0] requant_multiplier_q16, dequant_scale_q8,
    input wire bus_valid, bus_write,
    input wire [3:0] bus_target,
    input wire [15:0] bus_addr,
    input wire [7:0] bus_wdata,
    output wire bus_ready,
    output wire bus_error, bus_rvalid,
    output wire [31:0] bus_rdata,
    output wire busy, done, cmd_error,
    output wire [1:0] last_op,
    output wire [31:0] active_cycles, mac_count,
    output wire [31:0] accepted_writes, accepted_reads
);
    qwen35_shared_io_top #(
        .K_MAX(8), .N_OUT(8), .N_INPUTS(2),
        .MAX_SEQ(4), .MAX_DIM(8), .LANES(4)
    ) core (
        .clk(clk),
        .rst_n(rst_n),
        .cmd_valid(cmd_valid),
        .cmd_op(cmd_op),
        .k_length(k_length),
        .weight_is_int4(weight_is_int4),
        .seq_len(seq_len),
        .head_dim(head_dim),
        .requant_multiplier_q16(requant_multiplier_q16),
        .dequant_scale_q8(dequant_scale_q8),
        .bus_valid(bus_valid),
        .bus_write(bus_write),
        .bus_target(bus_target),
        .bus_addr(bus_addr),
        .bus_wdata(bus_wdata),
        .bus_ready(bus_ready),
        .bus_error(bus_error),
        .bus_rvalid(bus_rvalid),
        .bus_rdata(bus_rdata),
        .busy(busy),
        .done(done),
        .cmd_error(cmd_error),
        .last_op(last_op),
        .active_cycles(active_cycles),
        .mac_count(mac_count),
        .accepted_writes(accepted_writes),
        .accepted_reads(accepted_reads)
    );
endmodule
