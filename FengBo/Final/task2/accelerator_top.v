`timescale 1ns/1ps

// 加速器顶层模块
module accelerator_top #(
    parameter NUM_PE  = 16,
    parameter DATA_W  = 8,
    parameter ACC_W   = 32,
    parameter SCALE_W = 16,
    parameter DEPTH   = 256,
    parameter ADDR_W  = 8,
    parameter LANE_W  = 4
) (
    input  wire                       clk,
    input  wire                       rst_n,

    // 控制与配置端口
    input  wire                       start,
    input  wire [1:0]                 op_mode,
    input  wire [ADDR_W:0]            k_len,
    input  wire [ADDR_W-1:0]          out_base,
    input  wire                       acc_keep,
    input  wire signed [SCALE_W-1:0]  scale_m,
    input  wire [4:0]                 shift,
    output wire                       busy,
    output wire                       done,

    // 激活缓存写端口（act_q_en=1 时先经 quant_unit 量化再写入）
    input  wire                       act_we,
    input  wire                       act_q_en,
    input  wire [ADDR_W-1:0]          act_waddr,
    input  wire signed [15:0]         act_wdata,

    // 权重与 KV 缓存写端口
    input  wire                       wgt_we,
    input  wire [ADDR_W-1:0]          wgt_waddr,
    input  wire [NUM_PE*DATA_W-1:0]   wgt_wdata,

    // 输出缓存读端口与反量化输出端口
    input  wire                       out_re,
    input  wire [ADDR_W-1:0]          out_raddr,
    output wire signed [DATA_W-1:0]   out_rdata,
    output wire signed [15:0]         deq_out,
    output wire                       deq_valid
);
    // 状态机内部连线
    wire [1:0]                cur_mode;
    wire                      rd_en;
    wire [ADDR_W-1:0]         rd_addr;
    wire                      pe_en;
    wire                      pe_clr;
    wire                      q_en;
    wire [LANE_W-1:0]         q_lane;
    wire                      out_we;
    wire [ADDR_W-1:0]         out_waddr;

    // 缓存与阵列数据连线
    wire [DATA_W-1:0]         act_rdata;
    wire [NUM_PE*DATA_W-1:0]  wgt_rdata;
    wire [NUM_PE*ACC_W-1:0]   acc_vec;

    // 输入在线量化与输出反量化复用 quant_unit（3 级流水对齐）
    wire                      act_q_req;
    reg  [2:0]                act_q_pipe;
    reg  [ADDR_W-1:0]         act_waddr_d1;
    reg  [ADDR_W-1:0]         act_waddr_d2;
    reg  [ADDR_W-1:0]         act_waddr_d3;
    wire                      quant_en;
    wire signed [ACC_W-1:0]   acc_lane;
    wire signed [ACC_W-1:0]   act_ext;
    wire signed [ACC_W-1:0]   quant_din;
    wire signed [DATA_W-1:0]  quant_q_out;
    wire                      quant_valid;
    wire [4:0]                eff_shift;

    assign act_q_req = (!busy) && act_we && act_q_en;
    assign acc_lane  = $signed(acc_vec[q_lane*ACC_W +: ACC_W]);
    assign act_ext   = $signed({{(ACC_W-16){act_wdata[15]}}, act_wdata});
    assign quant_en  = busy ? q_en : act_q_req;
    assign quant_din = busy ? acc_lane : act_ext;

    // QK^T 模式（op_mode=1）额外右移 4 位，实现 /sqrt(256) 缩放
    assign eff_shift = (busy && (cur_mode == 2'd1)) ?
                       ((shift > 5'd27) ? 5'd31 : (shift + 5'd4)) : shift;

    assign deq_valid = busy && quant_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            act_q_pipe   <= 3'b000;
            act_waddr_d1 <= {ADDR_W{1'b0}};
            act_waddr_d2 <= {ADDR_W{1'b0}};
            act_waddr_d3 <= {ADDR_W{1'b0}};
        end else begin
            act_q_pipe   <= {act_q_pipe[1:0], act_q_req};
            act_waddr_d1 <= act_waddr;
            act_waddr_d2 <= act_waddr_d1;
            act_waddr_d3 <= act_waddr_d2;
        end
    end

    wire              act_buf_we    = act_q_pipe[2] ? 1'b1 : ((!busy) && act_we && (!act_q_en));
    wire [ADDR_W-1:0] act_buf_waddr = act_q_pipe[2] ? act_waddr_d3 : act_waddr;
    wire [DATA_W-1:0] act_buf_wdata = act_q_pipe[2] ? quant_q_out : act_wdata[DATA_W-1:0];

    ctrl_fsm #(
        .NUM_PE (NUM_PE),
        .ADDR_W (ADDR_W),
        .LANE_W (LANE_W)
    ) u_ctrl (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start),
        .op_mode   (op_mode),
        .k_len     (k_len),
        .out_base  (out_base),
        .acc_keep  (acc_keep),
        .busy      (busy),
        .done      (done),
        .cur_mode  (cur_mode),
        .rd_en     (rd_en),
        .rd_addr   (rd_addr),
        .pe_en     (pe_en),
        .pe_clr    (pe_clr),
        .q_en      (q_en),
        .q_lane    (q_lane),
        .out_we    (out_we),
        .out_waddr (out_waddr)
    );

    // 激活 / Q / P 缓存（256B 寄存器缓冲）
    reg_buf #(
        .WIDTH  (DATA_W),
        .DEPTH  (DEPTH),
        .ADDR_W (ADDR_W)
    ) u_act_buf (
        .clk   (clk),
        .we    (act_buf_we),
        .waddr (act_buf_waddr),
        .wdata (act_buf_wdata),
        .re    (rd_en),
        .raddr (rd_addr),
        .rdata (act_rdata)
    );

    // 权重 / K / V 缓存
    sram_buf #(
        .WIDTH  (NUM_PE*DATA_W),
        .DEPTH  (DEPTH),
        .ADDR_W (ADDR_W)
    ) u_wgt_buf (
        .clk   (clk),
        .we    ((!busy) && wgt_we),
        .waddr (wgt_waddr),
        .wdata (wgt_wdata),
        .re    (rd_en),
        .raddr (rd_addr),
        .rdata (wgt_rdata)
    );

    // 输出缓存（256B 寄存器缓冲）
    reg_buf #(
        .WIDTH  (DATA_W),
        .DEPTH  (DEPTH),
        .ADDR_W (ADDR_W)
    ) u_out_buf (
        .clk   (clk),
        .we    (out_we),
        .waddr (out_waddr),
        .wdata (quant_q_out),
        .re    (out_re),
        .raddr (out_raddr),
        .rdata (out_rdata)
    );

    pe_array #(
        .NUM_PE (NUM_PE),
        .DATA_W (DATA_W),
        .ACC_W  (ACC_W)
    ) u_pe_array (
        .clk     (clk),
        .rst_n   (rst_n),
        .en      (pe_en),
        .clr     (pe_clr),
        .act_in  (act_rdata),
        .wgt_vec (wgt_rdata),
        .acc_vec (acc_vec)
    );

    quant_unit #(
        .IN_W    (ACC_W),
        .DATA_W  (DATA_W),
        .SCALE_W (SCALE_W)
    ) u_quant (
        .clk     (clk),
        .rst_n   (rst_n),
        .en      (quant_en),
        .din     (quant_din),
        .scale_m (scale_m),
        .shift   (eff_shift),
        .deq_out (deq_out),
        .q_out   (quant_q_out),
        .valid   (quant_valid)
    );
endmodule
