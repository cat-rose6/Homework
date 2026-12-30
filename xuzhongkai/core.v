`timescale 1ns/1ps
// Lecture 7: four-instruction, single-cycle processor.
module decoder(input [2:0] op, output mov, load, store, mac);
    assign mov   = (op == 3'b000);
    assign load  = (op == 3'b001);
    assign store = (op == 3'b010);
    assign mac   = (op == 3'b011);
endmodule

module ai_core_top(
    input clk, reset, run,
    // While paused, load program/data or read data through the host port.
    input write_i, write_d,
    input [4:0] addr,
    input [15:0] din,
    output [15:0] dout,
    output reg [4:0] pc,
    output reg signed [15:0] acc
);
    reg [15:0] imem [0:31], dmem [0:31];
    reg signed [15:0] rf [0:15];
    wire [15:0] ins = imem[pc];
    wire [3:0] rd = ins[12:9];
    wire signed [15:0] a = rf[ins[8:5]];
    wire signed [15:0] b = rf[ins[4:1]];
    wire mov, load, store, mac;
    decoder dec(ins[15:13], mov, load, store, mac);

    // Word addressing modulo 32. STORE has no offset.
    wire [4:0] data_addr = load ? a[4:0] + ins[4:0] : a[4:0];
    wire [15:0] imm = {{7{ins[8]}}, ins[8:0]};
    wire signed [31:0] product = a * b;
    // funct=1 seeds the accumulator from rs1 (lecture 7, slide 15).
    wire [15:0] next_acc = ins[0] ? a : acc + product[15:0];
    wire [15:0] wb = mov ? imm : load ? dmem[data_addr] : next_acc;
    assign dout = dmem[addr];

    integer k;
    always @(posedge clk) begin
        if (reset) begin
            pc <= 0;
            acc <= 0;
            for (k=0; k<16; k=k+1) rf[k] <= 0;
        end else if (!run) begin
            if (write_i) imem[addr] <= din;
            if (write_d) dmem[addr] <= din;
        end else begin
            pc <= pc + 5'd1;
            if ((mov || load || mac) && rd != 0) rf[rd] <= wb;
            if (mac) acc <= next_acc;
            if (store) dmem[data_addr] <= b;
        end
    end
endmodule
