`timescale 1ns/1ps
module tb;
    reg clk=0, reset=1, run=0, write_i=0, write_d=0;
    reg [4:0] addr=0;
    reg [15:0] din=0;
    wire [15:0] dout;
    wire [4:0] pc;
    wire signed [15:0] acc;
    ai_core_top dut(clk,reset,run,write_i,write_d,addr,din,dout,pc,acc);
    always #5 clk = ~clk;

    // Set inputs on falling edges; all state changes occur on rising edges.
    task put(input is_code, input [4:0] index, input [15:0] value);
        begin
            addr=index; din=value; write_i=is_code; write_d=!is_code;
            @(negedge clk);
            write_i=0; write_d=0;
        end
    endtask

    integer count=0;
    task neuron(input integer x1,x2,w1,w2,bias);
        integer step;
        reg signed [15:0] expected, partial;
        begin
            reset=1; @(negedge clk); reset=0;
            put(0,8,x1); put(0,9,x2); put(0,10,w1);
            put(0,11,w2); put(0,12,bias);
            expected=x1*w1+x2*w2+bias;
            put(0,20,~expected); // A missing STORE must fail even for zero.
            run=1;
            for (step=0;step<11;step=step+1) begin
                @(negedge clk);
                if (pc !== step+1) $fatal(1,"PC error");
                case (step)
                    7: partial=bias;
                    8: partial=bias+x1*w1;
                    9,10: partial=expected;
                    default: partial=0;
                endcase
                if (acc !== partial) $fatal(1,"ACC error at PC %0d",step);
                if (step<10 && dout !== ~expected) $fatal(1,"early STORE");
                if (count==0) $display("PC=%0d ACC=%0d",step,acc);
            end
            run=0;
            if (dout !== expected || dut.rf[8] !== expected)
                $fatal(1,"expected %0d, got %0d",expected,$signed(dout));
            count=count+1;
            $display("Case %0d PASS: Y=%0d",count,$signed(dout));
        end
    endtask

    initial begin
        if ($test$plusargs("wave")) begin
            $dumpfile("lab02.vcd"); $dumpvars(0,tb);
        end
        @(negedge clk); reset=0;
        // Instruction words are entered directly to test the decoder.
        put(1, 0,16'h0208); // MOV R1,8
        put(1, 1,16'h0414); // MOV R2,20
        put(1, 2,16'h2620); // LOAD R3,[R1+0]
        put(1, 3,16'h2821); // LOAD R4,[R1+1]
        put(1, 4,16'h2A22); // LOAD R5,[R1+2]
        put(1, 5,16'h2C23); // LOAD R6,[R1+3]
        put(1, 6,16'h2E24); // LOAD R7,[R1+4]
        put(1, 7,16'h70E1); // MAC R8,R7,R0,1
        put(1, 8,16'h706A); // MAC R8,R3,R5,0
        put(1, 9,16'h708C); // MAC R8,R4,R6,0
        put(1,10,16'h4050); // STORE [R2],R8
        neuron(2,3,4,5,1);
        neuron(-3,4,5,-2,6);
        neuron(0,0,7,-9,-8);
        neuron(10,10,4,-4,0);
        neuron(200,0,200,0,1);
        neuron(-32768,1,1,-1,0);

        // R0 write blocking, 9-bit sign extension, wrapping address,
        // and holding the accumulator across a non-MAC instruction.
        reset=1; @(negedge clk); reset=0;
        put(0,0,16'd11);
        put(1,0,16'h0007); // MOV R0,7 (ignored)
        put(1,1,16'h03FF); // MOV R1,-1
        put(1,2,16'h2421); // LOAD R2,[R1+1]
        put(1,3,16'h6641); // MAC R3,R2,R0,1
        put(1,4,16'h0804); // MOV R4,4
        put(1,5,16'h6628); // MAC R3,R1,R4,0
        run=1; repeat(6) @(negedge clk); run=0;
        if (dut.rf[0] !== 0 || dut.rf[1] !== 16'hffff ||
            dut.rf[2] !== 11 || acc !== 7) $fatal(1,"ISA checks failed");
        $display("ISA checks PASS");
        $finish;
    end
endmodule
