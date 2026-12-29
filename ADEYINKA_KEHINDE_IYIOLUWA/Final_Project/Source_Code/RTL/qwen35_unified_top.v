// Task 2D: unified job-controller and output interface.
// Integrates separate existing GEMV and attention integer kernels.
// IMPORTANT: this is NOT a shared MAC array, not a fully functional
// attention block (no softmax/masking/scaling), and not whole-model inference.
module qwen35_unified_top #(
    parameter integer K_MAX=16,
    parameter integer N_OUT=8,
    parameter integer N_INPUTS=2,
    parameter integer MAX_SEQ=8,
    parameter integer MAX_DIM=16,
    parameter integer LANES=4
)(
    input wire clk, rst_n,
    input wire cmd_valid,
    input wire [1:0] cmd_op, // 0=GEMV, 1=QK^T, 2=P*V, 3=invalid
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
    output wire signed [31:0] result_data,
    output reg busy, done, cmd_error,
    output reg [1:0] last_op,
    output wire [31:0] active_cycles, mac_count
);
    localparam [1:0] IDLE=2'd0, WAIT_GEMV=2'd1, WAIT_ATTN=2'd2;
    reg [1:0] state;
    wire valid_gemv = (k_length != 0 && k_length <= K_MAX && !k_length[0] &&
                       ((N_OUT % LANES)==0) && (LANES>0));
    wire valid_attention = (seq_len != 0 && seq_len <= MAX_SEQ &&
                            head_dim != 0 && head_dim <= MAX_DIM &&
                            (LANES>0) &&
                            ((cmd_op == 2'd2 ? head_dim : seq_len) % LANES == 0));
    wire launch_gemv = (state==IDLE) && cmd_valid && cmd_op==2'd0 && valid_gemv;
    wire launch_attention = (state==IDLE) && cmd_valid &&
                            (cmd_op==2'd1 || cmd_op==2'd2) && valid_attention;

    wire signed [31:0] gemv_result, attn_result;
    wire gemv_busy,gemv_done,attn_busy,attn_done;
    wire [31:0] gemv_cycles,gemv_macs,attn_cycles,attn_macs;
    qwen35_gemv #(.K_MAX(K_MAX),.N_OUT(N_OUT),.N_INPUTS(N_INPUTS),.LANES(LANES)) gemv_core(
        .clk(clk),.rst_n(rst_n),.start(launch_gemv),
        .k_length(k_length),.weight_is_int4(weight_is_int4),
        .act_we(act_we && !busy),.act_addr(act_addr),.act_data(act_data),
        .weight_we(weight_we && !busy),.weight_addr(weight_addr),.weight_data(weight_data),
        .result_addr(result_addr[4:0]),.result_data(gemv_result),
        .busy(gemv_busy),.done(gemv_done),.active_cycles(gemv_cycles),.mac_count(gemv_macs)
    );
    qwen35_attention_matmul #(.MAX_SEQ(MAX_SEQ),.MAX_DIM(MAX_DIM),.LANES(LANES)) attention_core(
        .clk(clk),.rst_n(rst_n),.start(launch_attention),
        .mode_pv(cmd_op == 2'd2),.seq_len(seq_len),.head_dim(head_dim),
        .q_we(q_we && !busy),.q_addr(q_addr),.q_data(q_data),
        .k_we(k_we && !busy),.k_addr(k_addr),.k_data(k_data),
        .p_we(p_we && !busy),.p_addr(p_addr),.p_data(p_data),
        .v_we(v_we && !busy),.v_addr(v_addr),.v_data(v_data),
        .result_addr(result_addr),.result_data(attn_result),
        .busy(attn_busy),.done(attn_done),.active_cycles(attn_cycles),.mac_count(attn_macs)
    );
    assign result_data = (last_op==2'd0) ? gemv_result : attn_result;
    assign active_cycles = (last_op==2'd0) ? gemv_cycles : attn_cycles;
    assign mac_count = (last_op==2'd0) ? gemv_macs : attn_macs;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE;busy<=0;done<=0;cmd_error<=0;last_op<=0;
        end else begin
            case (state)
                IDLE: if (cmd_valid) begin
                    done<=0;cmd_error<=0;
                    if (launch_gemv) begin
                        state<=WAIT_GEMV;busy<=1;last_op<=2'd0;
                    end else if (launch_attention) begin
                        state<=WAIT_ATTN;busy<=1;last_op<=cmd_op;
                    end else begin
                        cmd_error<=1;busy<=0;
                    end
                end
                WAIT_GEMV: if (gemv_done) begin
                    busy<=0;done<=1;state<=IDLE;
                end
                WAIT_ATTN: if (attn_done) begin
                    busy<=0;done<=1;state<=IDLE;
                end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
