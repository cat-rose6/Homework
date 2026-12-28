`timescale 1ns/1ps

// 并行 16 个 mac_pe
module pe_array #(
    parameter NUM_PE = 16,
    parameter DATA_W = 8,
    parameter ACC_W  = 32
) (
    input  wire                       clk,
    input  wire                       rst_n,
    input  wire                       en,
    input  wire                       clr,
    input  wire signed [DATA_W-1:0]   act_in,
    input  wire [NUM_PE*DATA_W-1:0]   wgt_vec,
    output wire [NUM_PE*ACC_W-1:0]    acc_vec
);
    genvar i;
    generate
        for (i = 0; i < NUM_PE; i = i + 1) begin : gen_pe
            mac_pe #(
                .DATA_W (DATA_W),
                .ACC_W  (ACC_W)
            ) u_mac_pe (
                .clk     (clk),
                .rst_n   (rst_n),
                .en      (en),
                .clr     (clr),
                .wgt_in  (wgt_vec[i*DATA_W +: DATA_W]),
                .act_in  (act_in),
                .acc_out (acc_vec[i*ACC_W +: ACC_W])
            );
        end
    endgenerate
endmodule
