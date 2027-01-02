//spec1. inst_wen拉高，会向ICM_DATA内加载指令数据，

module LITERISC #(
    parameter PC_WIDTH=16,
    parameter ISA_WIDTH=16
)(
    input clk,
    input rst_n,
    input inst_wen,
    input [15:0] instr_in
);
    localparam LD_OP = 1 ;
    localparam ST_OP = 2 ;
    localparam MV_OP = 3 ;
    localparam MAC_OP = 4;
    //RF signal
    wire RegWEn;
    wire [3:0]  rs1_addr;
    wire [3:0]  rs2_addr;
    wire [3:0]  rd_addr;
    wire [15:0] rs1_data;
    wire [15:0] rs2_data;
    wire [15:0] rd_data;  
    //data_mem signal
    wire                    dmem_wen;
    wire [4:0]              dmem_addr;
    wire [15:0]             dmem_din, dmem_dout;
    //inst_mem signal
    wire [ISA_WIDTH-1:0]    input_inst;
    wire [ISA_WIDTH-1:0]    current_inst;
    reg [PC_WIDTH-1:0]      pc;
    //mac_signal
    wire mac_funct;
    wire mac_en;
    wire [15:0] mac_rs1;
    wire [15:0] mac_rs2;
    wire [15:0] mac_rd;
    //adder_signal
    wire [15:0] add_rs1;
    wire [4:0]  add_rs2;
    wire [15:0] add_rd;
    //decoder_out
    wire inst_ld;
    wire inst_st;
    wire inst_mv;
    wire inst_mac;
    //imm gen
    wire [8:0] imm_src;
    
    assign input_inst = instr_in;
    //decoder
    assign inst_ld = (current_inst[15:13] == LD_OP);
    assign inst_st = (current_inst[15:13] == ST_OP);
    assign inst_mv = (current_inst[15:13] == MV_OP);
    assign inst_mac= (current_inst[15:13] == MAC_OP);
    assign RegWEn = inst_ld | inst_mv | inst_mac;
    //rf
    assign rs1_addr = current_inst[4:1];
    assign rs2_addr = current_inst[8:5];
    assign rd_addr  = current_inst[12:9];
    assign rd_data  = inst_mv ?  {7'b0, imm_src} :
                      inst_ld ?  dmem_dout       :
                      inst_mac ? mac_rd : 0;
    //imm_gen
    assign imm_src = current_inst[8:0];
    //adder for ld
    assign add_rs1 = rs2_data;
    assign add_rs2 = imm_src[4:0];
    //mac
    assign mac_funct = current_inst[0];
    assign mac_en  = inst_mac;
    assign mac_rs1 = rs1_data;
    assign mac_rs2 = rs2_data;
    //dmem
    assign dmem_wen  = inst_st;
    assign dmem_addr = inst_ld ? add_rd : rs1_data;
    assign dmem_din  = rs2_data;
   
   
    //adder
    assign add_rd = add_rs1 + {11'b0, add_rs2};


    always@(posedge clk or negedge rst_n)
	if (!rst_n) begin
		pc<=0;
    end
	else begin
		pc<=pc+1;
    end
    
    localparam IMEM_DEPTH = 2 ** PC_WIDTH;
    dcmem #(
        .MEM_ADDR_WIDTH( PC_WIDTH ),
        .MEM_DATA_WIDTH( ISA_WIDTH ),
        .MEM_NUMBER(IMEM_DEPTH)
    )inst_mem1(.clk(clk),
              .MemWEn(inst_wen),
              .addr(pc),
              .dataw(input_inst),
              .datar(current_inst));

    dcmem #(
    )data_mem1(.clk(clk),
              .MemWEn(dmem_wen),
              .addr(dmem_addr),
              .dataw(dmem_din),
              .datar(dmem_dout));

    regfile u_rf(
        .clk(clk),
        .rst_n(rst_n),
        .RegWEn(RegWEn),
        .rs1_addr(rs1_addr),
        .rs2_addr(rs2_addr),
        .rd_addr(rd_addr),
        .rd_data(rd_data),
        .rs1_data(rs1_data),
        .rs2_data(rs2_data)
    );

    MAC_ALU U_MAC_ALU(
        .clk   (clk),
        .funct (mac_funct),
        .en (mac_en),
        .rs1(mac_rs1),
        .rs2(mac_rs2),
        .rd (mac_rd)
    );
endmodule
