// Task 2B: mixed precision GEMV core with N parallel PEs and on-chip buffers.
// Real signed W4/W8 x A8 integer arithmetic, 32-bit accumulation.
// W4 weights are packed as 2 signed nibbles per byte (low nibble first).
// This computes integer GEMV only; it is NOT full attention, scaling,
// quant/dequant, Gated DeltaNet, nor end-to-end Qwen inference.
module qwen35_gemv_pe (
    input wire clk, input wire rst_n,
    input wire clear, input wire mac_en,
    input wire signed [7:0] activation,
    input wire [7:0] weight_byte,
    input wire use_int4, input wire nibble_high,
    output reg signed [31:0] accumulator
);
    wire [3:0] nibble = nibble_high ? weight_byte[7:4] : weight_byte[3:0];
    wire signed [7:0] w4 = {{4{nibble[3]}}, nibble};
    wire signed [7:0] weight = use_int4 ? w4 : $signed(weight_byte);
    wire signed [15:0] product = $signed(activation) * $signed(weight);
    wire signed [31:0] product_ext = {{16{product[15]}}, product};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) accumulator <= 32'sd0;
        else if (clear) accumulator <= 32'sd0;
        else if (mac_en) accumulator <= accumulator + product_ext;
    end
endmodule

module qwen35_gemv #(
    parameter integer K_MAX = 3584,
    parameter integer N_OUT = 8,
    parameter integer N_INPUTS = 2,
    parameter integer LANES = 4
)(
    input wire clk, input wire rst_n,
    input wire start,
    input wire [11:0] k_length,
    input wire weight_is_int4,
    input wire act_we, input wire [15:0] act_addr, input wire [7:0] act_data,
    input wire weight_we, input wire [15:0] weight_addr, input wire [7:0] weight_data,
    input wire [4:0] result_addr,
    output wire signed [31:0] result_data,
    output reg busy, output reg done,
    output reg [31:0] active_cycles, output reg [31:0] mac_count
);
    // RAM inference depends on the target technology and selected synthesis flow.
    reg [7:0] act_buffer [0:N_INPUTS*K_MAX-1];
    reg [7:0] weight_buffer [0:N_OUT*K_MAX-1];
    reg signed [31:0] result_buffer [0:N_INPUTS*N_OUT-1];
    assign result_data = result_buffer[result_addr];

    localparam [1:0] S_IDLE=2'd0, S_RUN=2'd1, S_STORE=2'd2;
    reg [1:0] state;
    reg [11:0] k_idx;
    reg [11:0] K_latched;
    reg mode4;
    reg [15:0] vec_base, weight_group_base;
    reg [3:0] row_base, vector_id;
    wire [7:0] act_this_cycle = act_buffer[vec_base + k_idx];
    wire [LANES*32-1:0] packed_accumulators;
    wire clear_pe = (state == S_STORE) || (state == S_IDLE && start && !busy);
    wire mac_en = state == S_RUN;

    genvar lane;
    generate for(lane=0;lane<LANES;lane=lane+1) begin: PE
        wire [15:0] base8 = weight_group_base + lane * K_latched;
        wire [15:0] base4 = weight_group_base + lane * (K_latched >> 1);
        wire [15:0] widx = mode4 ? (base4 + (k_idx >> 1)) : (base8 + k_idx);
        wire [7:0] weight_this_cycle = weight_buffer[widx];
        wire signed [31:0] lane_sum;
        qwen35_gemv_pe u_pe (
            .clk(clk), .rst_n(rst_n), .clear(clear_pe), .mac_en(mac_en),
            .activation(act_this_cycle), .weight_byte(weight_this_cycle),
            .use_int4(mode4), .nibble_high(k_idx[0]), .accumulator(lane_sum)
        );
        assign packed_accumulators[lane*32 +: 32] = lane_sum;
    end endgenerate

    integer j;
    // Buffer writes have no asynchronous reset, allowing memory inference.
    always @(posedge clk) begin
        if (act_we && !busy) act_buffer[act_addr] <= act_data;
        if (weight_we && !busy) weight_buffer[weight_addr] <= weight_data;
    end
    integer q;
    always @(posedge clk) begin
        if (state == S_STORE)
            for (q=0;q<LANES;q=q+1)
                result_buffer[vector_id*N_OUT + row_base+q] <= packed_accumulators[q*32 +: 32];
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; busy <= 0; done <= 0;
            k_idx <= 0; K_latched <= 0; mode4 <= 0;
            vec_base <= 0; weight_group_base <= 0;
            row_base <= 0; vector_id <= 0;
            active_cycles <= 0; mac_count <= 0;
        end else begin
            case (state)
                S_IDLE: if (start && !busy && k_length > 0 && k_length <= K_MAX && !k_length[0]) begin
                    state <= S_RUN; busy <= 1; done <= 0;
                    K_latched <= k_length; mode4 <= weight_is_int4;
                    k_idx <= 0; vec_base <= 0; weight_group_base <= 0;
                    row_base <= 0; vector_id <= 0;
                    active_cycles <= 0; mac_count <= 0;
                end
                S_RUN: begin
                    active_cycles <= active_cycles + 1;
                    mac_count <= mac_count + LANES;
                    if (k_idx == K_latched-1) begin
                        state <= S_STORE;
                    end else k_idx <= k_idx + 1;
                end
                S_STORE: begin
                    active_cycles <= active_cycles + 1;
                    k_idx <= 0;
                    if (row_base + LANES >= N_OUT) begin
                        row_base <= 0;
                        weight_group_base <= 0;
                        vec_base <= vec_base + K_latched;
                        if (vector_id == N_INPUTS-1) begin
                            busy <= 0; done <= 1; state <= S_IDLE;
                        end else begin
                            vector_id <= vector_id + 1;
                            state <= S_RUN;
                        end
                    end else begin
                        row_base <= row_base + LANES;
                        weight_group_base <= weight_group_base +
                            (mode4 ? LANES*(K_latched >> 1) : LANES*K_latched);
                        state <= S_RUN;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
