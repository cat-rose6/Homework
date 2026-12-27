`timescale 1ns/1ps

module icg_cell (
    input  wire clk,
    input  wire en,
    input  wire te,
    output wire gclk
);
    reg en_latched;
    always @(clk or en or te) begin
        if (!clk)
            en_latched = en | te;
    end
    assign gclk = clk & en_latched;
endmodule

module radix4_booth_mul8x8 (
    input  wire signed [7:0]  a,
    input  wire signed [7:0]  b,
    output wire signed [15:0] p
);
    wire signed [15:0] a_ext  = {{8{a[7]}}, a};
    wire signed [15:0] a_x2   = a_ext <<< 1;
    wire signed [15:0] neg_a  = -a_ext;
    wire signed [15:0] neg_a2 = -a_x2;

    wire [2:0] g0 = {b[1], b[0], 1'b0};
    wire [2:0] g1 = {b[3], b[2], b[1]};
    wire [2:0] g2 = {b[5], b[4], b[3]};
    wire [2:0] g3 = {b[7], b[6], b[5]};

    reg signed [15:0] pp0, pp1, pp2, pp3;

    always @(*) begin
        case (g0)
            3'b001, 3'b010: pp0 = a_ext;
            3'b011:         pp0 = a_x2;
            3'b100:         pp0 = neg_a2;
            3'b101, 3'b110: pp0 = neg_a;
            default:        pp0 = 16'sd0;
        endcase
        case (g1)
            3'b001, 3'b010: pp1 = a_ext;
            3'b011:         pp1 = a_x2;
            3'b100:         pp1 = neg_a2;
            3'b101, 3'b110: pp1 = neg_a;
            default:        pp1 = 16'sd0;
        endcase
        case (g2)
            3'b001, 3'b010: pp2 = a_ext;
            3'b011:         pp2 = a_x2;
            3'b100:         pp2 = neg_a2;
            3'b101, 3'b110: pp2 = neg_a;
            default:        pp2 = 16'sd0;
        endcase
        case (g3)
            3'b001, 3'b010: pp3 = a_ext;
            3'b011:         pp3 = a_x2;
            3'b100:         pp3 = neg_a2;
            3'b101, 3'b110: pp3 = neg_a;
            default:        pp3 = 16'sd0;
        endcase
    end

    wire signed [15:0] s01 = pp0 + (pp1 <<< 2);
    wire signed [15:0] s23 = (pp2 <<< 4) + (pp3 <<< 6);
    assign p = s01 + s23;
endmodule

module mac_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear_acc,
    input  wire               pe_en,
    input  wire               te,
    input  wire               mode_w4,
    input  wire signed [7:0]  act_in,
    input  wire signed [7:0]  wgt_in,
    output reg  signed [23:0] acc_out,
    output wire               zero_skipped
);
    wire signed [7:0] wgt_eff = mode_w4 ? {{4{wgt_in[3]}}, wgt_in[3:0]} : wgt_in;
    wire is_zero = (act_in == 8'sd0) || (wgt_eff == 8'sd0);
    assign zero_skipped = pe_en & is_zero;

    wire active_mac = pe_en & ~is_zero;
    wire signed [7:0] act_iso = active_mac ? act_in  : 8'sd0;
    wire signed [7:0] wgt_iso = active_mac ? wgt_eff : 8'sd0;

    wire signed [15:0] prod;
    radix4_booth_mul8x8 u_booth (
        .a (act_iso),
        .b (wgt_iso),
        .p (prod)
    );

    wire gclk;
    icg_cell u_icg (
        .clk  (clk),
        .en   (clear_acc | active_mac),
        .te   (te),
        .gclk (gclk)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 24'sd0;
        end else if (clear_acc) begin
            acc_out <= 24'sd0;
        end else if (active_mac) begin
            acc_out <= acc_out + {{8{prod[15]}}, prod};
        end
    end
endmodule

module act_wgt_tile_buf #(
    parameter integer DEPTH      = 256,
    parameter integer ADDR_WIDTH = 8
) (
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  act_we,
    input  wire [ADDR_WIDTH-1:0] act_waddr,
    input  wire [63:0]           act_wdata,
    input  wire                  wgt_we,
    input  wire [ADDR_WIDTH-1:0] wgt_waddr,
    input  wire [63:0]           wgt_wdata,
    input  wire                  rd_en,
    input  wire [ADDR_WIDTH-1:0] rd_addr,
    output wire [63:0]           act_tile_out,
    output wire [63:0]           wgt_tile_out
);
    reg [63:0] act_buf [0:DEPTH-1];
    reg [63:0] wgt_buf [0:DEPTH-1];

    always @(posedge clk) begin
        if (act_we)
            act_buf[act_waddr] <= act_wdata;
        if (wgt_we)
            wgt_buf[wgt_waddr] <= wgt_wdata;
    end

    assign act_tile_out = (rst_n && rd_en) ? act_buf[rd_addr] : 64'd0;
    assign wgt_tile_out = (rst_n && rd_en) ? wgt_buf[rd_addr] : 64'd0;
endmodule

module qdu_deq_pipe2 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire               dir_deq,
    input  wire               deq_shift_dir,
    input  wire signed [23:0] acc_in,
    input  wire signed [7:0]  q_in,
    input  wire        [7:0]  scale_cfg,
    input  wire        [5:0]  shift_cfg,
    output reg  signed [7:0]  q_out,
    output reg  signed [23:0] deq_out
);
    reg signed [32:0] s1_q_prod;
    reg signed [16:0] s1_deq_prod;
    reg        [4:0]  s1_shift;
    reg               s1_dir_deq;
    reg               s1_shift_dir;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_q_prod    <= 33'sd0;
            s1_deq_prod  <= 17'sd0;
            s1_shift     <= 5'd0;
            s1_dir_deq   <= 1'b0;
            s1_shift_dir <= 1'b0;
        end else if (en) begin
            s1_q_prod    <= acc_in * $signed({1'b0, scale_cfg});
            s1_deq_prod  <= q_in   * $signed({1'b0, scale_cfg});
            s1_shift     <= shift_cfg[4:0];
            s1_dir_deq   <= dir_deq;
            s1_shift_dir <= deq_shift_dir;
        end
    end

    wire signed [32:0] q_shifted = s1_q_prod >>> s1_shift;
    reg  signed [7:0]  q_clamped;
    always @(*) begin
        if (q_shifted > 33'sd127)
            q_clamped = 8'sd127;
        else if (q_shifted < -33'sd128)
            q_clamped = -8'sd128;
        else
            q_clamped = q_shifted[7:0];
    end

    wire signed [31:0] deq_ext = {{15{s1_deq_prod[16]}}, s1_deq_prod};
    wire signed [31:0] deq_shifted = s1_shift_dir
        ? (deq_ext >>> s1_shift)
        : (deq_ext <<< s1_shift);

    reg signed [23:0] deq_clamped;
    always @(*) begin
        if (deq_shifted > 32'sd8388607)
            deq_clamped = 24'sd8388607;
        else if (deq_shifted < -32'sd8388608)
            deq_clamped = -24'sd8388608;
        else
            deq_clamped = deq_shifted[23:0];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_out   <= 8'sd0;
            deq_out <= 24'sd0;
        end else if (en) begin
            if (!s1_dir_deq)
                q_out <= q_clamped;
            else
                deq_out <= deq_clamped;
        end
    end
endmodule

module qwen_accel_v3 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire         te,
    input  wire         tile_ack,
    input  wire         use_tile_buf,
    input  wire         dir_deq,
    input  wire         deq_shift_dir,

    input  wire         imem_we,
    input  wire [3:0]   imem_waddr,
    input  wire [15:0]  imem_wdata,

    input  wire         act_we,
    input  wire [7:0]   act_waddr,
    input  wire [63:0]  act_wdata,
    input  wire         wgt_we,
    input  wire [7:0]   wgt_waddr,
    input  wire [63:0]  wgt_wdata,

    input  wire [63:0]  act_bus,
    input  wire [63:0]  wgt_bus,
    input  wire [63:0]  deq_in_bus,

    input  wire [2:0]   row_sel,
    output wire         req_data,
    output wire         tile_done,
    output wire         halted,
    output wire [3:0]   pc_out,
    output wire [1:0]   cur_opcode,
    output wire [6:0]   zero_skip_count,
    output wire [191:0] acc_row_out,
    output wire [63:0]  qdu_row_out,
    output wire [191:0] deq_row_out
);
    localparam [1:0] OP_CFG_QDU   = 2'b00;
    localparam [1:0] OP_GEMV_W4A8 = 2'b01;
    localparam [1:0] OP_ATTN_INT8 = 2'b10;
    localparam [1:0] OP_HALT      = 2'b11;

    localparam [2:0] ST_IDLE   = 3'd0;
    localparam [2:0] ST_FETCH  = 3'd1;
    localparam [2:0] ST_DECODE = 3'd2;
    localparam [2:0] ST_CLEAR  = 3'd3;
    localparam [2:0] ST_EXEC   = 3'd4;
    localparam [2:0] ST_DRAIN  = 3'd5;
    localparam [2:0] ST_HALT   = 3'd6;

    reg [15:0] icmem [0:15];
    integer idx;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (idx = 0; idx < 16; idx = idx + 1)
                icmem[idx] <= 16'hC000;
        end else if (imem_we) begin
            icmem[imem_waddr] <= imem_wdata;
        end
    end

    reg [2:0]  state;
    reg [3:0]  pc;
    reg [15:0] ir;
    reg [7:0]  qdu_scale;
    reg [5:0]  qdu_shift;
    reg        mode_w4;
    reg [7:0]  k_cnt;
    reg [7:0]  k_target;
    reg [1:0]  drain_cnt;
    reg        clear_acc;
    reg        tile_done_r;
    reg        halted_r;

    assign pc_out     = pc;
    assign cur_opcode = ir[15:14];
    assign req_data   = (state == ST_EXEC);
    assign tile_done  = tile_done_r;
    assign halted     = halted_r;

    wire pe_en = (state == ST_EXEC);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= ST_IDLE;
            pc          <= 4'd0;
            ir          <= 16'h0000;
            qdu_scale   <= 8'd1;
            qdu_shift   <= 6'd0;
            mode_w4     <= 1'b1;
            k_cnt       <= 8'd0;
            k_target    <= 8'd0;
            drain_cnt   <= 2'd0;
            clear_acc   <= 1'b0;
            tile_done_r <= 1'b0;
            halted_r    <= 1'b0;
        end else begin
            clear_acc <= 1'b0;

            case (state)
                ST_IDLE: begin
                    tile_done_r <= 1'b0;
                    halted_r    <= 1'b0;
                    if (start) begin
                        pc    <= 4'd0;
                        state <= ST_FETCH;
                    end
                end

                ST_FETCH: begin
                    tile_done_r <= 1'b0;
                    ir          <= icmem[pc];
                    state       <= ST_DECODE;
                end

                ST_DECODE: begin
                    case (ir[15:14])
                        OP_CFG_QDU: begin
                            qdu_scale <= ir[13:6];
                            qdu_shift <= ir[5:0];
                            pc        <= pc + 4'd1;
                            state     <= ST_FETCH;
                        end
                        OP_GEMV_W4A8: begin
                            mode_w4   <= 1'b1;
                            k_target  <= ir[13:6];
                            k_cnt     <= 8'd0;
                            clear_acc <= 1'b1;
                            state     <= ST_CLEAR;
                        end
                        OP_ATTN_INT8: begin
                            mode_w4   <= 1'b0;
                            k_target  <= ir[13:6];
                            k_cnt     <= 8'd0;
                            clear_acc <= 1'b1;
                            state     <= ST_CLEAR;
                        end
                        OP_HALT: begin
                            halted_r <= 1'b1;
                            state    <= ST_HALT;
                        end
                    endcase
                end

                ST_CLEAR: begin
                    clear_acc <= 1'b0;
                    k_cnt     <= 8'd0;
                    state     <= ST_EXEC;
                end

                ST_EXEC: begin
                    if (k_cnt == k_target) begin
                        k_cnt     <= 8'd0;
                        drain_cnt <= 2'd0;
                        state     <= ST_DRAIN;
                    end else begin
                        k_cnt <= k_cnt + 8'd1;
                    end
                end

                ST_DRAIN: begin
                    if (drain_cnt < 2'd2) begin
                        drain_cnt <= drain_cnt + 2'd1;
                    end else begin
                        tile_done_r <= 1'b1;
                        if (tile_ack) begin
                            tile_done_r <= 1'b0;
                            pc          <= pc + 4'd1;
                            state       <= ST_FETCH;
                        end
                    end
                end

                ST_HALT: begin
                    halted_r <= 1'b1;
                    if (!start)
                        state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

    wire [63:0] act_buf_out, wgt_buf_out;
    act_wgt_tile_buf #(.DEPTH(256), .ADDR_WIDTH(8)) u_tile_buf (
        .clk          (clk),
        .rst_n        (rst_n),
        .act_we       (act_we),
        .act_waddr    (act_waddr),
        .act_wdata    (act_wdata),
        .wgt_we       (wgt_we),
        .wgt_waddr    (wgt_waddr),
        .wgt_wdata    (wgt_wdata),
        .rd_en        (use_tile_buf && pe_en),
        .rd_addr      (k_cnt),
        .act_tile_out (act_buf_out),
        .wgt_tile_out (wgt_buf_out)
    );

    wire [63:0] act_mux = use_tile_buf ? act_buf_out : act_bus;
    wire [63:0] wgt_mux = use_tile_buf ? wgt_buf_out : wgt_bus;

    wire signed [7:0] act_vec [0:7];
    wire signed [7:0] wgt_vec [0:7];
    genvar gi;
    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : g_unpack
            assign act_vec[gi] = act_mux[gi*8 +: 8];
            assign wgt_vec[gi] = mode_w4
                ? {{4{wgt_mux[gi*4 + 3]}}, wgt_mux[gi*4 +: 4]}
                : wgt_mux[gi*8 +: 8];
        end
    endgenerate

    wire signed [23:0] acc_grid [0:7][0:7];
    wire [63:0]        zskip_grid;

    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : g_row
            for (c = 0; c < 8; c = c + 1) begin : g_col
                mac_pe u_pe (
                    .clk          (clk),
                    .rst_n        (rst_n),
                    .clear_acc    (clear_acc),
                    .pe_en        (pe_en),
                    .te           (te),
                    .mode_w4      (mode_w4),
                    .act_in       (act_vec[r]),
                    .wgt_in       (wgt_vec[c]),
                    .acc_out      (acc_grid[r][c]),
                    .zero_skipped (zskip_grid[r*8 + c])
                );
            end
        end
    endgenerate

    reg [6:0] zcnt;
    integer zi;
    always @(*) begin
        zcnt = 7'd0;
        for (zi = 0; zi < 64; zi = zi + 1)
            zcnt = zcnt + {6'd0, zskip_grid[zi]};
    end
    assign zero_skip_count = zcnt;

    wire signed [23:0] sel_acc [0:7];
    wire signed [7:0]  qdu_vec [0:7];
    wire signed [23:0] deq_vec [0:7];

    generate
        for (c = 0; c < 8; c = c + 1) begin : g_qdu
            assign sel_acc[c] = acc_grid[row_sel][c];
            assign acc_row_out[c*24 +: 24] = sel_acc[c];
            qdu_deq_pipe2 u_qdu (
                .clk           (clk),
                .rst_n         (rst_n),
                .en            (1'b1),
                .dir_deq       (dir_deq),
                .deq_shift_dir (deq_shift_dir),
                .acc_in        (sel_acc[c]),
                .q_in          (deq_in_bus[c*8 +: 8]),
                .scale_cfg     (qdu_scale),
                .shift_cfg     (qdu_shift),
                .q_out         (qdu_vec[c]),
                .deq_out       (deq_vec[c])
            );
            assign qdu_row_out[c*8 +: 8]   = qdu_vec[c];
            assign deq_row_out[c*24 +: 24] = deq_vec[c];
        end
    endgenerate
endmodule
