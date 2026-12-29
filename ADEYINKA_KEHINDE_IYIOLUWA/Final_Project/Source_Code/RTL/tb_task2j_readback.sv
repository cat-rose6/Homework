`timescale 1ns/1ps
module tb_task2i_shared_bus;
parameter integer PE_COUNT=4;
localparam integer K_MAX=16,N_OUT=8,N_INPUTS=2,MAX_SEQ=8,MAX_DIM=16;
reg clk=0;always #5 clk=~clk;
reg rst_n=0,cmd_valid=0,weight_is_int4=0;
reg [1:0] cmd_op=0;
reg [11:0] k_length=0;
reg [7:0] seq_len=0,head_dim=0;
reg [15:0] requant_multiplier_q16=0,dequant_scale_q8=0;
reg bus_valid=0,bus_write=0;
reg [3:0] bus_target=0;
reg [15:0] bus_addr=0;
reg [7:0] bus_wdata=0;
wire bus_ready,bus_error,bus_rvalid;
wire [31:0] bus_rdata;
wire busy,done,cmd_error;
wire [1:0] last_op;
wire [31:0] active_cycles,mac_count,accepted_writes,accepted_reads;
qwen35_shared_io_top #(.K_MAX(K_MAX),.N_OUT(N_OUT),.N_INPUTS(N_INPUTS),
    .MAX_SEQ(MAX_SEQ),.MAX_DIM(MAX_DIM),.LANES(PE_COUNT)) dut (.*);
reg [7:0] a_ref[0:N_INPUTS*K_MAX-1],w_ref[0:N_OUT*K_MAX-1];
reg [7:0] q_ref[0:MAX_SEQ*MAX_DIM-1],k_ref[0:MAX_SEQ*MAX_DIM-1];
reg [7:0] p_ref[0:MAX_SEQ*MAX_SEQ-1],v_ref[0:MAX_SEQ*MAX_DIM-1];
reg [31:0] g_ref[0:N_INPUTS*N_OUT-1],qg_ref[0:MAX_SEQ*MAX_SEQ-1],vg_ref[0:MAX_SEQ*MAX_DIM-1];
reg [7:0] quant_expected[0:256],clip_expected[0:256];
reg [31:0] dequant_expected[0:256];
reg [8*512-1:0] a_file,w_file,g_file,q_file,k_file,p_file,v_file,qg_file,vg_file;
reg [8*512-1:0] quant_file,dequant_file,clip_file;
integer K,N,D,MODE4,nw,i,guard,outputs,qlen,total_load_words;
integer READ_MODE,expected_reads;
integer start_cycle,end_cycle,load_end,job_start,read_start;
integer cycle_ctr=0;
always @(posedge clk) if (rst_n) cycle_ctr <= cycle_ctr+1;

task put_word;
    input [3:0] dest;
    input integer addr;
    input [7:0] value;
    begin
        @(negedge clk);
        if (bus_ready !== 1'b1) $fatal(1,"BUS not ready for input");
        bus_valid=1;bus_write=1;bus_target=dest;bus_addr=addr;bus_wdata=value;
        @(posedge clk);#1;
        if (bus_error !== 0) $fatal(1,"Write rejected target=%0d addr=%0d",dest,addr);
    end
endtask

task get_word;
    input [3:0] source;
    input integer addr;
    input [31:0] reference;
    begin
        @(negedge clk);
        if (bus_ready !== 1'b1) $fatal(1,"BUS not ready for read");
        bus_valid=1;bus_write=0;bus_target=source;bus_addr=addr;
        @(posedge clk);#1;
        if (bus_rvalid !== 1'b1 || bus_error !== 1'b0)
            $fatal(1,"Read handshake invalid source=%0d addr=%0d",source,addr);
        if (bus_rdata !== reference)
            $fatal(1,"READ mismatch source=%0d addr=%0d got=%h expected=%h",source,addr,bus_rdata,reference);
    end
endtask

task check_output;
    input integer addr;
    input [31:0] accumulator;
    reg [31:0] signed_quant;
    begin
        signed_quant={{24{quant_expected[outputs][7]}},quant_expected[outputs]};
        if (READ_MODE == 1 || READ_MODE == 4)
            get_word(4'd6,addr,accumulator);
        if (READ_MODE == 2 || READ_MODE == 4)
            get_word(4'd7,addr,signed_quant);
        if (READ_MODE == 4) begin
            get_word(4'd8,addr,dequant_expected[outputs]);
            get_word(4'd9,addr,{31'd0,clip_expected[outputs][0]});
        end
        outputs=outputs+1;
    end
endtask

task launch_and_wait;
    input [1:0] op;
    input integer cycles;
    input integer macs;
    begin
        @(negedge clk);bus_valid=0;cmd_op=op;cmd_valid=1;job_start=cycle_ctr;
        @(negedge clk);cmd_valid=0;
        guard=0;
        while(done !== 1'b1 && guard < cycles+30) begin
            @(negedge clk);guard=guard+1;
        end
        if(done !== 1'b1) $fatal(1,"Timeout on op %0d",op);
        if(cmd_error || busy || last_op !== op) $fatal(1,"Command error op %0d",op);
        if(active_cycles !== cycles || mac_count !== macs)
            $fatal(1,"Compute wrong op=%0d cycles=%0d/%0d macs=%0d/%0d",op,active_cycles,cycles,mac_count,macs);
        $display("TIMING_JOB op=%0d elapsed_cycles=%0d active_cycles=%0d",op,cycle_ctr-job_start,active_cycles);
    end
endtask

initial begin
    outputs=0;
    if (!$value$plusargs("READMODE=%d", READ_MODE))
        $fatal(1,"Missing READMODE (1=raw,2=quant,4=all)");
    if (READ_MODE!=1 && READ_MODE!=2 && READ_MODE!=4)
        $fatal(1,"Invalid READMODE");
    expected_reads=(READ_MODE==4)?4:1;
    if(!$value$plusargs("L=%d",K)||!$value$plusargs("N=%d",N)||
       !$value$plusargs("D=%d",D)||!$value$plusargs("MODE4=%d",MODE4)||
       !$value$plusargs("A_FILE=%s",a_file)||!$value$plusargs("W_FILE=%s",w_file)||
       !$value$plusargs("G_FILE=%s",g_file)||!$value$plusargs("Q_FILE=%s",q_file)||
       !$value$plusargs("K_FILE=%s",k_file)||!$value$plusargs("P_FILE=%s",p_file)||
       !$value$plusargs("V_FILE=%s",v_file)||!$value$plusargs("QG_FILE=%s",qg_file)||
       !$value$plusargs("VG_FILE=%s",vg_file)||!$value$plusargs("QLEN=%d",qlen)||
       !$value$plusargs("QUANT_FILE=%s",quant_file)||
       !$value$plusargs("DEQUANT_FILE=%s",dequant_file)||
       !$value$plusargs("CLIP_FILE=%s",clip_file)) $fatal(1,"Missing input files or dimensions");
    if(K < 2 || K > K_MAX || K%2!=0 || N<1 || N>MAX_SEQ || D<1 || D>MAX_DIM ||
       (N%PE_COUNT)!=0 || (D%PE_COUNT)!=0 || (MODE4!=0 && MODE4!=1)) $fatal(1,"Invalid test sizes");
    nw=MODE4 ? N_OUT*K/2 : N_OUT*K;
    if(qlen != N_INPUTS*N_OUT+N*N+N*D) $fatal(1,"Wrong quant output count");
    $readmemh(quant_file,quant_expected,0,qlen-1);
    $readmemh(dequant_file,dequant_expected,0,qlen-1);
    $readmemh(clip_file,clip_expected,0,qlen-1);
    $readmemh(a_file,a_ref,0,N_INPUTS*K-1);
    $readmemh(w_file,w_ref,0,nw-1);
    $readmemh(g_file,g_ref,0,N_INPUTS*N_OUT-1);
    $readmemh(q_file,q_ref,0,N*D-1);
    $readmemh(k_file,k_ref,0,N*D-1);
    $readmemh(p_file,p_ref,0,N*N-1);
    $readmemh(v_file,v_ref,0,N*D-1);
    $readmemh(qg_file,qg_ref,0,N*N-1);
    $readmemh(vg_file,vg_ref,0,N*D-1);
    repeat(4) @(negedge clk);rst_n=1;start_cycle=cycle_ctr;

    for(i=0;i<N_INPUTS*K;i=i+1)put_word(4'd0,i,a_ref[i]);
    for(i=0;i<nw;i=i+1)put_word(4'd1,i,w_ref[i]);
    for(i=0;i<N*D;i=i+1)put_word(4'd2,i,q_ref[i]);
    for(i=0;i<N*D;i=i+1)put_word(4'd3,i,k_ref[i]);
    for(i=0;i<N*D;i=i+1)put_word(4'd5,i,v_ref[i]);
    for(i=0;i<N*N;i=i+1)put_word(4'd4,i,p_ref[i]);
    @(negedge clk);bus_valid=0;load_end=cycle_ctr;
    total_load_words=N_INPUTS*K+nw+3*N*D+N*N;
    if(accepted_writes !== total_load_words)
        $fatal(1,"Write count wrong %0d/%0d",accepted_writes,total_load_words);
    $display("TIMING_BUS_LOAD cycles=%0d words=%0d",load_end-start_cycle,total_load_words);

    k_length=K;weight_is_int4=MODE4;seq_len=N;head_dim=D;
    requant_multiplier_q16=MODE4?16'd4096:16'd1024;
    dequant_scale_q8=16'd32;
    launch_and_wait(2'd0,N_INPUTS*(N_OUT/PE_COUNT)*(K+1),N_INPUTS*N_OUT*K);
    for(i=0;i<N_INPUTS*N_OUT;i=i+1)check_output(i,g_ref[i]);
    requant_multiplier_q16=16'd1024;dequant_scale_q8=16'd64;
    launch_and_wait(2'd1,N*(N/PE_COUNT)*(D+1),N*N*D);
    for(i=0;i<N*N;i=i+1)check_output(i,qg_ref[i]);
    requant_multiplier_q16=16'd2048;dequant_scale_q8=16'd128;
    launch_and_wait(2'd2,N*(D/PE_COUNT)*(N+1),N*N*D);
    for(i=0;i<N*D;i=i+1)check_output(i,vg_ref[i]);
    @(negedge clk);bus_valid=0;end_cycle=cycle_ctr;
    if (outputs != qlen || accepted_reads !== expected_reads*qlen)
        $fatal(1,"Read count mismatch outputs=%0d/%0d accepted_reads=%0d",outputs,qlen,accepted_reads);
    $display("TIMING_BUS_TOTAL cycles=%0d accepted_writes=%0d accepted_reads=%0d outputs=%0d read_mode=%0d",end_cycle-start_cycle,accepted_writes,accepted_reads,outputs,READ_MODE);
    // Reject invalid mapped destination and protect the memory map.
    @(negedge clk);bus_valid=1;bus_write=1;bus_target=4'd15;bus_addr=0;bus_wdata=8'd77;
    @(posedge clk);#1;
    if(bus_error !== 1'b1) $fatal(1,"Unmapped write not rejected");
    @(negedge clk);bus_valid=0;cmd_op=2'd3;cmd_valid=1;
    @(negedge clk);cmd_valid=0;
    if(busy || !cmd_error || done) $fatal(1,"Invalid compute command not rejected");
    $display("PASS READBACK POLICY K=%0d N=%0d D=%0d W%0d lanes=%0d outputs=%0d read_mode=%0d",K,N,D,MODE4?4:8,PE_COUNT,outputs,READ_MODE);
    $finish;
end
endmodule
