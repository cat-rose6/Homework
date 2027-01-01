`timescale 1ns/1ps
module tb #(parameter L=4,B=1);
 reg clk=0,reset=1,start=0;
 always #40 clk=~clk;
 reg [8:0] tiles;
 reg signed [7:0] x;
 reg [8*L-1:0] weights;
 reg [15:0] scale;
 wire x_req,w_req,valid,done;
 wire [3:0] lane;
 wire signed [31:0] raw;
 wire signed [15:0] scaled;
 engine #(L,B) dut(clk,reset,start,tiles,x,weights,scale,x_req,w_req,valid,lane,raw,scaled,done);
 integer fd,n,cmd,k,i,j,nx,nw,no,cycles,total;
 reg [7:0] xx[0:8191];
 reg [8*L-1:0] ww[0:8191];
 reg [15:0] ss[0:L-1];
 reg signed [31:0] gold[0:L-1];
 reg signed [15:0] ref16[0:L-1];
 initial begin
   fd=$fopen("stream.hex","r");
   if(!fd) $fatal(1,"no stream");
   @(negedge clk);reset=0;total=0;
   while(!$feof(fd)) begin
     n=$fscanf(fd,"%h",cmd);
     if(n==1) begin
       tiles=cmd; k=tiles*16;
       for(i=0;i<k;i=i+1)
         if($fscanf(fd,"%h %h",xx[i],ww[i])!=2) $fatal(1,"short data");
       for(j=0;j<L;j=j+1)
         if($fscanf(fd,"%h %h %h",ss[j],gold[j],ref16[j])!=3) $fatal(1,"short reference");
       nx=0;nw=0;no=0;cycles=1;
       start=1; @(negedge clk); start=0;
       while(no<L) begin
         if(cycles>2*k+L+2) $fatal(1,"timeout");
         if(x_req) begin x=xx[nx];nx=nx+1;end
         if(w_req) begin weights=ww[nw];nw=nw+1;end
         if(valid) begin
           scale=ss[no]; #1;
           if(lane!==no || raw!==gold[no] || scaled!==ref16[no] || done!==(no==L-1))
             $fatal(1,"case %d lane %d: raw %d vs %d scaled %d vs %d",total,no,raw,gold[no],scaled,ref16[no]);
           no=no+1;
         end
         @(negedge clk);cycles=cycles+1;
       end
       if(nx!=k || nw!=k || cycles!=1+(B?16:k)+k+L) $fatal(1,"traffic or cycles");
       total=total+1;
       $display("OK %0d",cycles);
     end
   end
   if(total==0) $fatal(1,"no commands");
   $finish;
 end
endmodule
