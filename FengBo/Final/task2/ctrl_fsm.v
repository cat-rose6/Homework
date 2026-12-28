`timescale 1ns/1ps

// 主控状态机
module ctrl_fsm #(
    parameter NUM_PE = 16,               // PE 数量
    parameter ADDR_W = 8,                // 缓存地址位宽
    parameter LANE_W = 4                 // 通道编号位宽 (2^4=16)
) (
    input  wire              clk,        // 时钟
    input  wire              rst_n,      // 低电平复位
    input  wire              start,      // 启动脉冲
    input  wire [1:0]        op_mode,    // 运算模式 0:GEMV 1:QK^T 2:PV
    input  wire [ADDR_W:0]   k_len,      // 点积长度 (1~256)
    input  wire [ADDR_W-1:0] out_base,   // 输出缓存起始地址
    input  wire              acc_keep,   // 1:延续上次累加 0:清零重算

    output wire              busy,       // 忙碌标志
    output reg               done,       // 计算完成脉冲
    output reg  [1:0]        cur_mode,   // 当前锁存的运算模式
    output reg               rd_en,      // 激活/权重缓存读使能
    output reg  [ADDR_W-1:0] rd_addr,    // 激活/权重缓存读地址
    output reg               pe_en,      // PE 阵列使能
    output reg               pe_clr,     // PE 累加器清零
    output reg               q_en,       // 量化单元使能
    output reg  [LANE_W-1:0] q_lane,     // 当前量化的 PE 通道号 (0~15)
    output reg               out_we,     // 输出缓存写使能
    output reg  [ADDR_W-1:0] out_waddr   // 输出缓存写地址
);
    localparam [1:0] S_IDLE  = 2'd0;     // 空闲态
    localparam [1:0] S_COMP  = 2'd1;     // 计算态
    localparam [1:0] S_QUANT = 2'd2;     // 量化写回态
    localparam [1:0] S_DONE  = 2'd3;     // 完成态

    reg [1:0]        state;              // 当前状态
    reg [ADDR_W:0]   k_len_r;            // 锁存的点积长度
    reg [ADDR_W:0]   k_cnt;              // 点积拍数计数器
    reg [ADDR_W-1:0] out_base_r;         // 锁存的输出起始地址
    reg              acc_keep_r;         // 锁存的续加标志
    reg              q_en_d1, q_en_d2;   // 量化三级流水线对齐使能
    reg [ADDR_W-1:0] waddr_d1, waddr_d2; // 量化三级流水线对齐地址

    assign busy = (state != S_IDLE);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            done       <= 1'b0;
            cur_mode   <= 2'd0;
            k_len_r    <= {(ADDR_W+1){1'b0}};
            k_cnt      <= {(ADDR_W+1){1'b0}};
            out_base_r <= {ADDR_W{1'b0}};
            acc_keep_r <= 1'b0;
            q_en_d1    <= 1'b0;
            q_en_d2    <= 1'b0;
            waddr_d1   <= {ADDR_W{1'b0}};
            waddr_d2   <= {ADDR_W{1'b0}};
            rd_en      <= 1'b0;
            rd_addr    <= {ADDR_W{1'b0}};
            pe_en      <= 1'b0;
            pe_clr     <= 1'b0;
            q_en       <= 1'b0;
            q_lane     <= {LANE_W{1'b0}};
            out_we     <= 1'b0;
            out_waddr  <= {ADDR_W{1'b0}};
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    rd_en   <= 1'b0;
                    pe_en   <= 1'b0;
                    pe_clr  <= 1'b0;
                    q_en    <= 1'b0;
                    q_en_d1 <= 1'b0;
                    q_en_d2 <= 1'b0;
                    out_we  <= 1'b0;
                    if (start && (k_len != {(ADDR_W+1){1'b0}})) begin
                        state      <= S_COMP;
                        cur_mode   <= op_mode;
                        k_len_r    <= k_len;
                        k_cnt      <= {(ADDR_W+1){1'b0}};
                        out_base_r <= out_base;
                        acc_keep_r <= acc_keep;
                        rd_en      <= 1'b1;
                        rd_addr    <= {ADDR_W{1'b0}};
                    end
                end

                S_COMP: begin
                    pe_en  <= rd_en;
                    pe_clr <= rd_en && (k_cnt == {(ADDR_W+1){1'b0}}) && (!acc_keep_r);
                    if (rd_en) begin
                        if (k_cnt + 1'b1 < k_len_r) begin
                            k_cnt   <= k_cnt + 1'b1;
                            rd_addr <= k_cnt[ADDR_W-1:0] + 1'b1;
                        end else begin
                            rd_en <= 1'b0;
                        end
                    end else begin
                        state  <= S_QUANT;
                        q_en   <= 1'b1;
                        q_lane <= {LANE_W{1'b0}};
                    end
                end

                S_QUANT: begin
                    q_en_d1   <= q_en;
                    waddr_d1  <= out_base_r + {{(ADDR_W-LANE_W){1'b0}}, q_lane};
                    q_en_d2   <= q_en_d1;
                    waddr_d2  <= waddr_d1;
                    out_we    <= q_en_d2;
                    out_waddr <= waddr_d2;
                    if (q_en) begin
                        if (q_lane < NUM_PE - 1) begin
                            q_lane <= q_lane + 1'b1;
                        end else begin
                            q_en <= 1'b0;
                        end
                    end else if (!q_en_d1 && !q_en_d2) begin
                        state <= S_DONE;
                        done  <= 1'b1;
                    end
                end

                S_DONE: begin
                    state <= S_IDLE;
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule
