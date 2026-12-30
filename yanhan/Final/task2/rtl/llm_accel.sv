// Batch-one matrix/vector engine. Each lane owns one result; all lanes share
// one vector byte per reduction step. The host packs the matrix word as
//   GEMV (0): W[output_lane, k]   and x[k]
//   QK^T (1): K[key_lane, k]      and q[k]
//   P*V  (2): V[token_k, lane]    and p[k]
// QK operates per head, before attention scaling, masking and software
// softmax. For V scales that vary by cached token, the host folds each V
// scale into P before quantizing this vector. All bytes use symmetric INT8.
module llm_accel #(
    parameter integer LANES = 8,
    parameter integer DEPTH = 64,
    localparam integer ADDR_W = DEPTH > 1 ? $clog2(DEPTH) : 1,
    localparam integer LANE_W = LANES > 1 ? $clog2(LANES) : 1,
    localparam integer LEN_W = $clog2(DEPTH+1),
    localparam integer COUNT_W = $clog2(LANES+1)
) (
    input  logic clk,
    input  logic rst_n,

    input  logic cmd_valid,
    output logic cmd_ready,
    input  logic [1:0] cmd_op,
    input  logic [LEN_W-1:0] cmd_len,
    input  logic [COUNT_W-1:0] cmd_lanes,
    input  logic cmd_first, cmd_last,

    input  logic load_valid,
    output logic load_ready,
    input  logic [ADDR_W-1:0] load_addr,
    input  logic signed [7:0] load_vec,
    input  logic [LANES*8-1:0] load_mat,
    input  logic load_use_fixed,
    input  logic signed [31:0] load_fixed,
    input  logic [23:0] load_multiplier,
    input  logic [5:0] load_shift,

    // Before the first result, set every active lane's dequantization scale.
    // The separate scale port shares load_ready and can run along with load.
    input  logic scale_valid,
    input  logic [LANE_W-1:0] scale_lane,
    input  logic [23:0] scale_multiplier,
    input  logic [5:0] scale_shift,

    output logic out_valid,
    input  logic out_ready,
    output logic [LANE_W-1:0] out_lane,
    output logic [1:0] out_op,
    output logic signed [31:0] out_raw,
    output logic signed [31:0] out_scaled,
    output logic done,
    output logic error
);
    typedef enum logic [1:0] {IDLE, RUN, EMIT} state_t;
    state_t state;
    logic [1:0] op;
    logic [LEN_W-1:0] length, issued;
    logic [COUNT_W-1:0] active_lanes;
    logic last_tile, partial_valid;
    logic [LANE_W-1:0] emit_lane;
    logic legal_cmd, accept_cmd, issue, rd_valid, rd_last;

    logic signed [7:0] vec_mem [0:DEPTH-1];
    logic [LANES*8-1:0] mat_mem [0:DEPTH-1];
    logic [23:0] scale_num_mem [0:LANES-1];
    logic [5:0] scale_shift_mem [0:LANES-1];
    logic signed [7:0] quantized_vec, vec_q;
    logic [LANES*8-1:0] mat_q;
    logic [LANES*32-1:0] lane_sums;

    assign cmd_ready = rst_n && state == IDLE;
    assign load_ready = cmd_ready && !cmd_valid;
    assign legal_cmd = (cmd_op != 2'd3) && (cmd_len != 0) &&
                       (cmd_len <= DEPTH) && (cmd_lanes != 0) &&
                       (cmd_lanes <= LANES) && (cmd_first ||
                       (partial_valid && cmd_op == op && cmd_lanes == active_lanes));
    assign accept_cmd = cmd_ready && cmd_valid && legal_cmd;
    assign issue = (state == RUN) && (issued < length);
    assign out_valid = (state == EMIT);
    assign out_lane = emit_lane;
    assign out_op = op;
    assign out_raw = $signed(lane_sums[emit_lane*32 +: 32]);

    fixed_scale_rne #(.OUT_WIDTH(8), .SYMMETRIC(1'b1)) input_quantizer (
        .value(load_fixed), .multiplier(load_multiplier), .shift(load_shift),
        .scaled(quantized_vec)
    );
    fixed_scale_rne output_dequantizer (
        .value(out_raw), .multiplier(scale_num_mem[emit_lane]),
        .shift(scale_shift_mem[emit_lane]), .scaled(out_scaled)
    );

    // Synchronous single-port reads/writes; the schedule never overlaps
    // loads with execution. Memory arrays need no reset or global clearing.
    always_ff @(posedge clk) begin
        if (load_ready && load_valid && load_addr < DEPTH) begin
            vec_mem[load_addr] <= load_use_fixed ? quantized_vec : load_vec;
            mat_mem[load_addr] <= load_mat;
        end else if (issue) begin
            vec_q <= vec_mem[issued[ADDR_W-1:0]];
            mat_q <= mat_mem[issued[ADDR_W-1:0]];
        end
        if (load_ready && scale_valid && scale_lane < LANES) begin
            scale_num_mem[scale_lane] <= scale_multiplier;
            scale_shift_mem[scale_lane] <= scale_shift;
        end
    end

    for (genvar lane = 0; lane < LANES; lane = lane+1) begin : pe_array
        dot_pe pe (
            .clk(clk), .rst_n(rst_n), .clear(accept_cmd && cmd_first),
            .enable(rd_valid && lane < active_lanes), .vec(vec_q),
            .mat($signed(mat_q[lane*8 +: 8])),
            .accumulator(lane_sums[lane*32 +: 32])
        );
    end

    // A non-final tile leaves its INT32 partials in the PEs. A first tile
    // starts a fresh group. Invalid commands pulse done+error and leave the
    // previous partial group intact, allowing a corrected command to follow.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            issued <= '0;
            length <= '0;
            active_lanes <= '0;
            op <= '0;
            last_tile <= 1'b0;
            partial_valid <= 1'b0;
            rd_valid <= 1'b0;
            rd_last <= 1'b0;
            emit_lane <= '0;
            done <= 1'b0;
            error <= 1'b0;
        end else begin
            done <= 1'b0;
            error <= 1'b0;
            rd_valid <= issue;
            rd_last <= issue && issued == length - 1'b1;
            case (state)
                IDLE: if (cmd_valid) begin
                    if (legal_cmd) begin
                        op <= cmd_op;
                        length <= cmd_len;
                        active_lanes <= cmd_lanes;
                        last_tile <= cmd_last;
                        partial_valid <= 1'b0;
                        issued <= '0;
                        emit_lane <= '0;
                        state <= RUN;
                    end else begin
                        done <= 1'b1;
                        error <= 1'b1;
                    end
                end
                RUN: begin
                    if (issue)
                        issued <= issued + 1'b1;
                    if (rd_valid && rd_last) begin
                        if (last_tile)
                            state <= EMIT;
                        else begin
                            partial_valid <= 1'b1;
                            done <= 1'b1;
                            state <= IDLE;
                        end
                    end
                end
                EMIT: if (out_ready) begin
                    if (emit_lane == active_lanes - 1'b1) begin
                        state <= IDLE;
                        done <= 1'b1;
                    end else begin
                        emit_lane <= emit_lane + 1'b1;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
