`timescale 1ns/1ps

// 三级流水线量化与反量化单元
module quant_unit #(
    parameter IN_W    = 32,
    parameter DATA_W  = 8,
    parameter SCALE_W = 16
) (
    input  wire                       clk,
    input  wire                       rst_n,
    input  wire                       en,
    input  wire signed [IN_W-1:0]     din,
    input  wire signed [SCALE_W-1:0]  scale_m,
    input  wire [4:0]                 shift,
    output reg  signed [15:0]         deq_out,
    output reg  signed [DATA_W-1:0]   q_out,
    output reg                        valid
);
    // 第 1 级流水：输入打拍，隔离前级多路选择器
    reg                           en_s1;
    reg signed [IN_W-1:0]         din_s1;
    reg signed [SCALE_W-1:0]      scale_s1;
    reg [4:0]                     shift_s1;

    // 第 2 级流水：乘法打拍
    reg                           en_s2;
    reg signed [IN_W+SCALE_W-1:0] prod_s2;
    reg [4:0]                     shift_s2;

    wire signed [IN_W+SCALE_W-1:0] shifted;
    assign shifted = prod_s2 >>> shift_s2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            en_s1    <= 1'b0;
            din_s1   <= {IN_W{1'b0}};
            scale_s1 <= {SCALE_W{1'b0}};
            shift_s1 <= 5'd0;
            en_s2    <= 1'b0;
            prod_s2  <= {(IN_W+SCALE_W){1'b0}};
            shift_s2 <= 5'd0;
            deq_out  <= 16'sd0;
            q_out    <= {DATA_W{1'b0}};
            valid    <= 1'b0;
        end else begin
            // Stage 1: 锁存输入并做操作数隔离
            en_s1 <= en;
            if (en) begin
                din_s1   <= din;
                scale_s1 <= scale_m;
                shift_s1 <= shift;
            end

            // Stage 2: 32x16 乘法寄存
            en_s2 <= en_s1;
            if (en_s1) begin
                prod_s2  <= din_s1 * scale_s1;
                shift_s2 <= shift_s1;
            end

            // Stage 3: 右移与饱和截断
            valid <= en_s2;
            if (en_s2) begin
                // 截断到 INT16
                if (shifted > 48'sd32767)
                    deq_out <= 16'sd32767;
                else if (shifted < -48'sd32768)
                    deq_out <= -16'sd32768;
                else
                    deq_out <= shifted[15:0];

                // 截断到对称 INT8 [-127, 127]
                if (shifted > 48'sd127)
                    q_out <= 8'sd127;
                else if (shifted < -48'sd127)
                    q_out <= -8'sd127;
                else
                    q_out <= shifted[DATA_W-1:0];
            end
        end
    end
endmodule
