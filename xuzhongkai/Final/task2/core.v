`timescale 1ns/1ps
// One command computes LANES independent dot products. K = 16 * tiles.
// No input stalls: drive x, weights and scale on their respective request cycles.
// Load the next activation bank during MAC, or serialize for the control experiment.
module engine #(parameter LANES=4, parameter OVERLAP=1)(
 input clk, reset, start, input [8:0] tiles,
 input signed [7:0] x, input [8*LANES-1:0] weights,
 input [15:0] scale, // unsigned Q0.16 multiplier
 output x_req, w_req, valid, output reg [3:0] lane,
 output signed [31:0] raw, output signed [15:0] scaled, output done
);
 localparam IDLE=0, FILL=1, DOT=2, DRAIN=3;
 reg [1:0] state;
 reg [8:0] left;
 reg [3:0] pos;
 reg bank;
 reg signed [7:0] buf_x[0:31];
 reg signed [31:0] acc[0:LANES-1];
 wire signed [7:0] act=buf_x[{bank,pos}];
 assign x_req=(state==FILL) || (OVERLAP && state==DOT && left>1);
 assign w_req=(state==DOT);
 assign valid=(state==DRAIN);
 assign done=valid && lane==LANES-1;
 assign raw=acc[lane];
 // Arithmetic shift rounds toward minus infinity; saturate to signed 16 bits.
 wire signed [48:0] full=raw * $signed({1'b0,scale});
 wire signed [32:0] shifted=full[48:16];
 assign scaled=(shifted>32767) ? 16'h7fff :
               (shifted< -32768) ? 16'h8000 : shifted[15:0];
 genvar j;
 generate for(j=0;j<LANES;j=j+1) begin: pe
   wire signed [7:0] wt=weights[8*j+:8];
   wire signed [15:0] product=act*wt;
   always @(posedge clk)
     if(reset || (state==IDLE && start)) acc[j]<=0;
     else if(w_req) acc[j]<=acc[j]+product;
 end endgenerate

 always @(posedge clk) begin
   if(reset) begin
     state<=IDLE; pos<=0; bank<=0; left<=0; lane<=0;
   end else begin
     if(x_req) buf_x[{bank ^ w_req,pos}]<=x;
     case(state)
       IDLE: if(start && tiles!=0) begin
         state<=FILL; pos<=0; bank<=0; left<=tiles; lane<=0;
       end
       FILL: begin
         pos<=pos+1'b1;
         if(pos==15) state<=DOT;
       end
       DOT: begin
         pos<=pos+1'b1;
         if(pos==15) begin
           if(left==1) state<=DRAIN;
           else begin
             left<=left-1'b1;
             bank<=~bank;
             state<=OVERLAP ? DOT : FILL;
           end
         end
       end
       DRAIN: if(done) state<=IDLE; else lane<=lane+1'b1;
     endcase
   end
 end
endmodule
