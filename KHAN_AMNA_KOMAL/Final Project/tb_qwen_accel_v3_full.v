`timescale 1ns/1ps

module tb_qwen_accel_v3_full;
    reg         clk, rst_n, start, te, tile_ack, use_tile_buf, dir_deq, deq_shift_dir;
    reg         imem_we;
    reg [3:0]   imem_waddr;
    reg [15:0]  imem_wdata;
    reg         act_we, wgt_we;
    reg [7:0]   act_waddr, wgt_waddr;
    reg [63:0]  act_wdata, wgt_wdata, act_bus, wgt_bus, deq_in_bus;
    reg [2:0]   row_sel;

    wire         req_data, tile_done, halted;
    wire [3:0]   pc_out;
    wire [1:0]   cur_opcode;
    wire [6:0]   zero_skip_count;
    wire [191:0] acc_row_out, deq_row_out;
    wire [63:0]  qdu_row_out;

    qwen_accel_v3 dut (
        .clk(clk), .rst_n(rst_n), .start(start), .te(te), .tile_ack(tile_ack),
        .use_tile_buf(use_tile_buf), .dir_deq(dir_deq), .deq_shift_dir(deq_shift_dir),
        .imem_we(imem_we), .imem_waddr(imem_waddr), .imem_wdata(imem_wdata),
        .act_we(act_we), .act_waddr(act_waddr), .act_wdata(act_wdata),
        .wgt_we(wgt_we), .wgt_waddr(wgt_waddr), .wgt_wdata(wgt_wdata),
        .act_bus(act_bus), .wgt_bus(wgt_bus), .deq_in_bus(deq_in_bus),
        .row_sel(row_sel), .req_data(req_data), .tile_done(tile_done),
        .halted(halted), .pc_out(pc_out), .cur_opcode(cur_opcode),
        .zero_skip_count(zero_skip_count), .acc_row_out(acc_row_out),
        .qdu_row_out(qdu_row_out), .deq_row_out(deq_row_out)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer r, c, k;
    integer pass_cnt = 0;
    integer fail_cnt = 0;
    reg signed [7:0]  A_mat [0:15][0:7];
    reg signed [7:0]  W_mat [0:15][0:7];
    reg signed [23:0] exp_acc [0:7][0:7];
    reg signed [7:0]  exp_qdu [0:7][0:7];
    reg signed [32:0] tmp_q;
    reg signed [23:0] got_acc;
    reg signed [7:0]  got_qdu;

    localparam [7:0] Q_SCALE = 8'd3;
    localparam [5:0] Q_SHIFT = 6'd2;

    task load_tile_and_compute_golden(input integer k_len, input integer is_w4, input integer seed);
        reg [63:0] a_word, w_word;
        reg signed [7:0] aval, wval;
        begin
            for (r = 0; r < 8; r = r + 1)
                for (c = 0; c < 8; c = c + 1)
                    exp_acc[r][c] = 24'sd0;

            for (k = 0; k < k_len; k = k + 1) begin
                a_word = 64'd0;
                w_word = 64'd0;
                for (r = 0; r < 8; r = r + 1) begin
                    aval = (((k + r + seed) % 5) == 0) ? 8'sd0 : $signed(((k * 3 + r + seed) % 7) - 3);
                    A_mat[k][r] = aval;
                    a_word[r*8 +: 8] = aval;
                end
                for (c = 0; c < 8; c = c + 1) begin
                    if (is_w4) begin
                        wval = (((k + c + seed) % 4) == 0) ? 8'sd0 : $signed(((k + c * 2 + seed) % 7) - 3);
                        W_mat[k][c] = wval;
                        w_word[c*4 +: 4] = wval[3:0];
                    end else begin
                        wval = $signed(((k * 2 + c * 3 + seed) % 15) - 7);
                        W_mat[k][c] = wval;
                        w_word[c*8 +: 8] = wval;
                    end
                end
                @(negedge clk);
                act_we = 1'b1; act_waddr = k[7:0]; act_wdata = a_word;
                wgt_we = 1'b1; wgt_waddr = k[7:0]; wgt_wdata = w_word;
                @(posedge clk);

                for (r = 0; r < 8; r = r + 1)
                    for (c = 0; c < 8; c = c + 1)
                        exp_acc[r][c] = exp_acc[r][c] + (A_mat[k][r] * W_mat[k][c]);
            end
            @(negedge clk);
            act_we = 1'b0; wgt_we = 1'b0;

            for (r = 0; r < 8; r = r + 1) begin
                for (c = 0; c < 8; c = c + 1) begin
                    tmp_q = (exp_acc[r][c] * $signed({1'b0, Q_SCALE})) >>> Q_SHIFT;
                    if (tmp_q > 33'sd127)       exp_qdu[r][c] = 8'sd127;
                    else if (tmp_q < -33'sd128) exp_qdu[r][c] = -8'sd128;
                    else                        exp_qdu[r][c] = tmp_q[7:0];
                end
            end
        end
    endtask

    task check_rows(input integer num_rows, input [127:0] tag);
        begin
            for (r = 0; r < num_rows; r = r + 1) begin
                @(negedge clk);
                row_sel = r[2:0];
                repeat (3) @(posedge clk);
                #1;
                for (c = 0; c < 8; c = c + 1) begin
                    got_acc = acc_row_out[c*24 +: 24];
                    got_qdu = qdu_row_out[c*8  +: 8];
                    if (got_acc === exp_acc[r][c]) pass_cnt = pass_cnt + 1;
                    else begin
                        fail_cnt = fail_cnt + 1;
                        $display("FAIL %0s ACC[%0d][%0d]: got=%0d exp=%0d", tag, r, c, got_acc, exp_acc[r][c]);
                    end
                    if (got_qdu === exp_qdu[r][c]) pass_cnt = pass_cnt + 1;
                    else begin
                        fail_cnt = fail_cnt + 1;
                        $display("FAIL %0s QDU[%0d][%0d]: got=%0d exp=%0d", tag, r, c, got_qdu, exp_qdu[r][c]);
                    end
                end
            end
        end
    endtask

    initial begin
        rst_n = 0; start = 0; te = 0; tile_ack = 0; use_tile_buf = 1;
        dir_deq = 0; deq_shift_dir = 0; imem_we = 0; imem_waddr = 0; imem_wdata = 0;
        act_we = 0; act_waddr = 0; act_wdata = 0; wgt_we = 0; wgt_waddr = 0; wgt_wdata = 0;
        act_bus = 0; wgt_bus = 0; deq_in_bus = 0; row_sel = 0;

        repeat (2) @(posedge clk);
        @(negedge clk);
        rst_n = 1;

        @(negedge clk); imem_we = 1; imem_waddr = 4'd0; imem_wdata = {2'b00, Q_SCALE, Q_SHIFT}; @(posedge clk);
        @(negedge clk); imem_waddr = 4'd1; imem_wdata = {2'b01, 8'd15, 6'd0}; @(posedge clk);
        @(negedge clk); imem_waddr = 4'd2; imem_wdata = {2'b10, 8'd7,  6'd0}; @(posedge clk);
        @(negedge clk); imem_waddr = 4'd3; imem_wdata = {2'b10, 8'd7,  6'd0}; @(posedge clk);
        @(negedge clk); imem_waddr = 4'd4; imem_wdata = 16'hC000; @(posedge clk);
        @(negedge clk); imem_we = 0;

        load_tile_and_compute_golden(16, 1, 1);
        @(negedge clk); start = 1;
        wait (tile_done === 1'b1);
        check_rows(8, "GEMV_W4A8");
        $display("PC=1 GEMV_W4A8 done. Cumulative PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);

        load_tile_and_compute_golden(8, 0, 5);
        @(negedge clk); tile_ack = 1; @(posedge clk);
        @(negedge clk); tile_ack = 0;
        wait (tile_done === 1'b0);
        wait (tile_done === 1'b1);
        check_rows(2, "ATTN_QKT");
        $display("PC=2 ATTN_INT8 QxK^T done. Cumulative PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);

        load_tile_and_compute_golden(8, 0, 11);
        @(negedge clk); tile_ack = 1; @(posedge clk);
        @(negedge clk); tile_ack = 0;
        wait (tile_done === 1'b0);
        wait (tile_done === 1'b1);
        check_rows(2, "ATTN_PV");
        $display("PC=3 ATTN_INT8 PxV done. Cumulative PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);

        @(negedge clk); tile_ack = 1; @(posedge clk);
        @(negedge clk); tile_ack = 0;
        wait (halted === 1'b1);
        $display("FINAL RESULT: %0d / %0d BIT-EXACT PASS (FAIL=%0d)", pass_cnt, pass_cnt + fail_cnt, fail_cnt);
        if (fail_cnt != 0) $fatal(1, "Verification failed!");
        $finish;
    end
endmodule
