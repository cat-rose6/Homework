module MAC_ALU #(
  parameter REG_DATA_WIDTH=16
)  (
  input  funct, clk, en,
  input  [REG_DATA_WIDTH-1:0]rs1,rs2,
  output [REG_DATA_WIDTH-1:0]rd
);
  wire [REG_DATA_WIDTH-1:0] product;
  wire [REG_DATA_WIDTH-1:0] addend1,addend2;
  reg  [REG_DATA_WIDTH-1:0] psum;
  
  assign product = $signed(rs1)*$signed(rs2);
  assign addend1 = funct?0:product;
  assign addend2 = funct?rs2:psum;
  assign rd      = addend1+addend2;
  
  always @ (posedge clk) 
  begin if(en)
	      psum <= rd;
  end

endmodule
