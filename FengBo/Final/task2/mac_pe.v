`timescale 1ns/1ps

// INT8 乘加单元
module mac_pe #(
    parameter DATA_W = 8, //输入8位
    parameter ACC_W  = 32  //累加器32位 防溢出
) (
    input  wire                      clk,
    input  wire                      rst_n,
    input  wire                      en,
    input  wire                      clr,
    input  wire signed [DATA_W-1:0]  wgt_in, //权重
    input  wire signed [DATA_W-1:0]  act_in, //激活值
    output reg  signed [ACC_W-1:0]   acc_out //累加结果
);
    wire signed [2*DATA_W-1:0] prod;
    assign prod = wgt_in * act_in;

    always @(posedge clk or negedge rst_n) begin //寄存器
        if (!rst_n) begin //复位
            acc_out <= {ACC_W{1'b0}};
        end 
        else if (en) begin //使能
            if (clr)
                acc_out <= prod;
            else
                acc_out <= acc_out + prod;
        end
    end
endmodule
