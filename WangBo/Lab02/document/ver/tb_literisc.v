`timescale 1ns/1ps

// Minimal testbench using only the existing LITERISC interface.
//
// No special loading feature is assumed:
//   1. Reset, then assert inst_wen.
//   2. Write image words to addresses 0..12, special NOP words to 13..16,
//      and zero to every remaining address up to 65535.  PC is the write
//      address; after 65536 writes it naturally wraps back to zero.
//   3. Deassert inst_wen and let the core execute by itself.
//   4. Wait a small, fixed number of clocks and check the result and NOP state.

module tb_literisc;
    localparam integer IMEM_DEPTH    = 65536;
    localparam integer DMEM_DEPTH    = 32;
    localparam integer PROGRAM_WORDS = 13;
    localparam integer NOP_WORDS     = 4;
    localparam integer ZERO_NOPS     = 2;

    reg         clk;
    reg         rst_n;
    reg         inst_wen;
    reg  [15:0] instr_in;

    reg  [15:0] rf_snapshot   [0:15];
    reg  [15:0] dmem_snapshot [0:DMEM_DEPTH-1];
    reg  [15:0] psum_snapshot;
    reg  [8*56-1:0] nop_label [0:NOP_WORDS-1];

    integer errors;
    integer imem_mismatches;
    integer i;
    integer j;
    integer errors_before;
    reg [15:0] expected_word;

    LITERISC dut (
        .clk      (clk),
        .rst_n    (rst_n),
        .inst_wen (inst_wen),
        .instr_in (instr_in)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    // IMEM contents: 13 image instructions, four invalid-opcode NOPs with
    // non-zero payloads, then zero for every remaining address.
    function [15:0] imem_word;
        input integer index;
        begin
            case (index)
                0:  imem_word = 16'h6200; // MOV   R1, [ADB]      ; ADB=0
                1:  imem_word = 16'h2420; // Load  R2, R1, $0     ; R2=b
                2:  imem_word = 16'h8A41; // MAC   R5, R2, /, $1
                3:  imem_word = 16'h6202; // MOV   R1, [ADX]      ; ADX=2
                4:  imem_word = 16'h6404; // MOV   R2, [ADW]      ; ADW=4
                5:  imem_word = 16'h2620; // Load  R3, R1, $0     ; X1
                6:  imem_word = 16'h2840; // Load  R4, R2, $0     ; W1
                7:  imem_word = 16'h8A68; // MAC   R5, R3, R4, $0
                8:  imem_word = 16'h2621; // Load  R3, R1, $1     ; X2
                9:  imem_word = 16'h2841; // Load  R4, R2, $1     ; W2
                10: imem_word = 16'h8A68; // MAC   R5, R3, R4, $0
                11: imem_word = 16'h6206; // MOV   R1, [ADY]      ; ADY=6
                12: imem_word = 16'h40A2; // Store /, R1, R5      ; y=R5
                13: imem_word = 16'hAFFF; // NOP, opcode 5
                14: imem_word = 16'hCFFF; // NOP, opcode 6
                15: imem_word = 16'hEFFF; // NOP, opcode 7
                16: imem_word = 16'h1FFF; // NOP, opcode 0 with non-zero payload
                default: imem_word = 16'h0000; // NOP, opcode 0
            endcase
        end
    endfunction

    task capture_state;
        begin
            for (j = 0; j < 16; j = j + 1)
                rf_snapshot[j] = dut.u_rf.rf[j];
            for (j = 0; j < DMEM_DEPTH; j = j + 1)
                dmem_snapshot[j] = dut.data_mem1.RAM[j];
            psum_snapshot = dut.U_MAC_ALU.psum;
        end
    endtask

    task check_state_same;
        input [8*56-1:0] label;
        integer errors_start;
        begin
            errors_start = errors;
            for (j = 0; j < 16; j = j + 1) begin
                if (dut.u_rf.rf[j] !== rf_snapshot[j]) begin
                    $display("[FAIL] %0s: rf[%0d] changed %h -> %h",
                             label, j, rf_snapshot[j], dut.u_rf.rf[j]);
                    errors = errors + 1;
                end
            end
            for (j = 0; j < DMEM_DEPTH; j = j + 1) begin
                if (dut.data_mem1.RAM[j] !== dmem_snapshot[j]) begin
                    $display("[FAIL] %0s: dmem[%0d] changed %h -> %h",
                             label, j, dmem_snapshot[j], dut.data_mem1.RAM[j]);
                    errors = errors + 1;
                end
            end
            if (dut.U_MAC_ALU.psum !== psum_snapshot) begin
                $display("[FAIL] %0s: psum changed %h -> %h",
                         label, psum_snapshot, dut.U_MAC_ALU.psum);
                errors = errors + 1;
            end
            if (errors == errors_start)
                $display("[PASS] %0s: RF/DMEM/MAC.psum unchanged", label);
        end
    endtask

    task check_image_result;
        integer errors_start;
        begin
            errors_start = errors;
            if (dut.pc !== 16'h000D) begin
                $display("[FAIL] image: pc = %h, expected 000D", dut.pc);
                errors = errors + 1;
            end
            if (dut.U_MAC_ALU.psum !== 16'h0020) begin
                $display("[FAIL] image: psum = %h, expected 0020", dut.U_MAC_ALU.psum);
                errors = errors + 1;
            end
            for (j = 0; j < 16; j = j + 1) begin
                case (j)
                    1:       expected_word = 16'h0006;
                    2:       expected_word = 16'h0004;
                    3:       expected_word = 16'hFFFC;
                    4:       expected_word = 16'hFFFA;
                    5:       expected_word = 16'h0020;
                    default: expected_word = 16'h0000;
                endcase
                if (dut.u_rf.rf[j] !== expected_word) begin
                    $display("[FAIL] image: rf[%0d] = %h, expected %h",
                             j, dut.u_rf.rf[j], expected_word);
                    errors = errors + 1;
                end
            end
            for (j = 0; j < DMEM_DEPTH; j = j + 1) begin
                case (j)
                    0:       expected_word = 16'hFFF9;
                    2:       expected_word = 16'h0003;
                    3:       expected_word = 16'hFFFC;
                    4:       expected_word = 16'h0005;
                    5:       expected_word = 16'hFFFA;
                    6:       expected_word = 16'h0020;
                    default: expected_word = 16'h0000;
                endcase
                if (dut.data_mem1.RAM[j] !== expected_word) begin
                    $display("[FAIL] image: dmem[%0d] = %h, expected %h",
                             j, dut.data_mem1.RAM[j], expected_word);
                    errors = errors + 1;
                end
            end
            if (errors == errors_start)
                $display("[PASS] image program: y = -7 + 3*5 + (-4)*(-6) = 0020");
        end
    endtask

    initial begin
        rst_n    = 1'b0;
        inst_wen = 1'b0;
        instr_in = 16'h0000;
        errors   = 0;
        imem_mismatches = 0;

        nop_label[0] = "NOP opcode=5 (word AFFF)";
        nop_label[1] = "NOP opcode=6 (word CFFF)";
        nop_label[2] = "NOP opcode=7 (word EFFF)";
        nop_label[3] = "NOP opcode=0 (word 1FFF)";

        // Data used by the image program.  All other DMEM words are zero.
        for (i = 0; i < DMEM_DEPTH; i = i + 1)
            dut.data_mem1.RAM[i] = 16'h0000;
        dut.data_mem1.RAM[0] = 16'hFFF9; // b  = -7
        dut.data_mem1.RAM[2] = 16'h0003; // X1 =  3
        dut.data_mem1.RAM[3] = 16'hFFFC; // X2 = -4
        dut.data_mem1.RAM[4] = 16'h0005; // W1 =  5
        dut.data_mem1.RAM[5] = 16'hFFFA; // W2 = -6
        dut.data_mem1.RAM[6] = 16'hBEEF; // initial y

        // Reset for two clocks.
        repeat (2) @(posedge clk);

        // Put the first word on the bus at the same falling edge that
        // releases reset.  Every following rising edge writes one address.
        @(negedge clk);
        rst_n    = 1'b1;
        inst_wen = 1'b1;
        instr_in = imem_word(0);

        for (i = 0; i < IMEM_DEPTH; i = i + 1) begin
            if (i != 0) begin
                @(negedge clk);
                instr_in = imem_word(i);
            end

            @(posedge clk);
            #1;

            if (dut.inst_mem1.RAM[i] !== imem_word(i)) begin
                if (imem_mismatches < 4)
                    $display("[FAIL] IMEM[%0d] = %h, expected %h",
                             i, dut.inst_mem1.RAM[i], imem_word(i));
                imem_mismatches = imem_mismatches + 1;
            end
        end

        if (imem_mismatches == 0)
            $display("[PASS] filled all 65536 IMEM words through inst_wen/instr_in");
        else begin
            $display("[FAIL] IMEM had %0d mismatches (first four shown above)",
                     imem_mismatches);
            errors = errors + 1;
        end
        if (dut.pc !== 16'h0000) begin
            $display("[FAIL] pc after filling IMEM = %h, expected 0000", dut.pc);
            errors = errors + 1;
        end

        // Lower the write enable.  Do not reset or load anything else: let
        // the core start from the wrapped PC and execute the image itself.
        @(negedge clk);
        inst_wen = 1'b0;
        instr_in = 16'h0000;

        // Only 13 clocks are needed for the 13 image instructions.
        repeat (PROGRAM_WORDS) begin
            @(posedge clk);
            #1;
        end
        check_image_result();

        // Four clocks execute AFFF, CFFF, EFFF and 1FFF at PC 13..16.
        for (i = 0; i < NOP_WORDS; i = i + 1) begin
            capture_state();
            @(posedge clk);
            #1;
            check_state_same(nop_label[i]);
            if (dut.pc !== (16'h000E + i)) begin
                $display("[FAIL] NOP: pc = %h, expected %h",
                         dut.pc, 16'h000E + i);
                errors = errors + 1;
            end
        end

        // Two more clocks execute the zero words at PC 17 and 18.
        for (i = 0; i < ZERO_NOPS; i = i + 1) begin
            capture_state();
            @(posedge clk);
            #1;
            check_state_same("NOP opcode=0 (word 0000)");
            if (dut.pc !== (16'h0012 + i)) begin
                $display("[FAIL] zero NOP: pc = %h, expected %h",
                         dut.pc, 16'h0012 + i);
                errors = errors + 1;
            end
        end

        $display("[INFO] final: pc=%h R5=%h psum=%h y=%h",
                 dut.pc, dut.u_rf.rf[5], dut.U_MAC_ALU.psum,
                 dut.data_mem1.RAM[6]);
        $display("=== TEST SUMMARY ===");
        if (errors == 0) begin
            $display("TEST PASSED: all checks succeeded (0 errors)");
            $finish;
        end
        else begin
            $display("TEST FAILED: %0d error(s)", errors);
            $fatal(1, "LITERISC testbench failed");
        end
    end
endmodule
