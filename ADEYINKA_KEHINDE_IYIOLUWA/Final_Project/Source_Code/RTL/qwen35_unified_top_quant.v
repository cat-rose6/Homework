// Task 2F: integrated fixed-point output path wrapping verified Task2D compute cores.
// This is an RTL integration experiment; parameters are controlled externally.
// Not calibrated Qwen inference, softmax, DeltaNet, or full PPA.
module qwen35_unified_top_quant #(
    parameter integer K_MAX=16, N_OUT=8, N_INPUTS=2,
    MAX_SEQ=8, MAX_DIM=16, LANES=4
)(
    input wire clk, rst_n,
    input wire cmd_valid,
    input wire [1:0] cmd_op,
    input wire [11:0] k_length,
    input wire weight_is_int4,
    input wire [7:0] seq_len, head_dim,
    input wire act_we, input wire [15:0] act_addr, input wire [7:0] act_data,
    input wire weight_we, input wire [15:0] weight_addr, input wire [7:0] weight_data,
    input wire q_we, input wire [15:0] q_addr, input wire [7:0] q_data,
    input wire k_we, input wire [15:0] k_addr, input wire [7:0] k_data,
    input wire p_we, input wire [15:0] p_addr, input wire [7:0] p_data,
    input wire v_we, input wire [15:0] v_addr, input wire [7:0] v_data,
    input wire [15:0] result_addr,
    input wire [15:0] requant_multiplier_q16,
    input wire [15:0] dequant_scale_q8,
    output wire signed [31:0] result_data,
    output wire signed [7:0] result_quantized,
    output wire signed [31:0] result_dequantized_q8,
    output wire result_clipped,
    output wire busy,done,cmd_error,
    output wire [1:0] last_op,
    output wire [31:0] active_cycles,mac_count
);
   qwen35_unified_top #(.K_MAX(K_MAX),.N_OUT(N_OUT),.N_INPUTS(N_INPUTS),
      .MAX_SEQ(MAX_SEQ),.MAX_DIM(MAX_DIM),.LANES(LANES)) core(
      .clk(clk),.rst_n(rst_n),.cmd_valid(cmd_valid),.cmd_op(cmd_op),
      .k_length(k_length),.weight_is_int4(weight_is_int4),
      .seq_len(seq_len),.head_dim(head_dim),
      .act_we(act_we),.act_addr(act_addr),.act_data(act_data),
      .weight_we(weight_we),.weight_addr(weight_addr),.weight_data(weight_data),
      .q_we(q_we),.q_addr(q_addr),.q_data(q_data),
      .k_we(k_we),.k_addr(k_addr),.k_data(k_data),
      .p_we(p_we),.p_addr(p_addr),.p_data(p_data),
      .v_we(v_we),.v_addr(v_addr),.v_data(v_data),
      .result_addr(result_addr),.result_data(result_data),
      .busy(busy),.done(done),.cmd_error(cmd_error),
      .last_op(last_op),.active_cycles(active_cycles),.mac_count(mac_count)
   );
   // Attention kernels still use signed A8 x A8, irrespective of GEMV weight format.
   wire output_is_int4 = (last_op == 2'd0) && weight_is_int4;
   qwen35_requant_dequant requant(
      .accumulator(result_data),.multiplier_q16(requant_multiplier_q16),
      .mode_int4(output_is_int4),.dequant_scale_q8(dequant_scale_q8),
      .quantized(result_quantized),.dequantized_q8(result_dequantized_q8),
      .clipped(result_clipped)
   );
endmodule
