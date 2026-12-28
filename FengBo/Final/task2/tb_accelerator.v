`timescale 1ns/1ps

// 加速器行为级功能仿真测试平台（覆盖 Qwen3.5-0.8B 典型算子与维度）
module tb_accelerator;
    localparam NUM_PE  = 16;
    localparam DATA_W  = 8;
    localparam ACC_W   = 32;
    localparam SCALE_W = 16;
    localparam DEPTH   = 256;
    localparam ADDR_W  = 8;

    reg                       clk, rst_n;
    reg                       start;
    reg  [1:0]                op_mode;
    reg  [ADDR_W:0]           k_len;
    reg  [ADDR_W-1:0]         out_base;
    reg                       acc_keep;
    reg  signed [SCALE_W-1:0] scale_m;
    reg  [4:0]                shift;
    wire                      busy, done;

    reg                       act_we, act_q_en;
    reg  [ADDR_W-1:0]         act_waddr;
    reg  signed [15:0]        act_wdata;
    reg                       wgt_we;
    reg  [ADDR_W-1:0]         wgt_waddr;
    reg  [NUM_PE*DATA_W-1:0]  wgt_wdata;

    reg                       out_re;
    reg  [ADDR_W-1:0]         out_raddr;
    wire signed [DATA_W-1:0]  out_rdata;
    wire signed [15:0]        deq_out;
    wire                      deq_valid;

    accelerator_top u_dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start),
        .op_mode   (op_mode),
        .k_len     (k_len),
        .out_base  (out_base),
        .acc_keep  (acc_keep),
        .scale_m   (scale_m),
        .shift     (shift),
        .busy      (busy),
        .done      (done),
        .act_we    (act_we),
        .act_q_en  (act_q_en),
        .act_waddr (act_waddr),
        .act_wdata (act_wdata),
        .wgt_we    (wgt_we),
        .wgt_waddr (wgt_waddr),
        .wgt_wdata (wgt_wdata),
        .out_re    (out_re),
        .out_raddr (out_raddr),
        .out_rdata (out_rdata),
        .deq_out   (deq_out),
        .deq_valid (deq_valid)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer i, k, t, kg;
    integer err_cnt, case_err, deq_idx, tile_cyc, total_cyc;
    integer max_abs_acc;
    reg signed [15:0] deq_cap [0:NUM_PE-1];
    reg signed [31:0] golden_acc [0:NUM_PE-1];
    reg signed [31:0] exp_s, a_val, w_val;
    reg signed [15:0] exp_deq;
    reg signed [7:0]  exp_q;

    always @(posedge clk) begin
        if (deq_valid && deq_idx < NUM_PE) begin
            deq_cap[deq_idx] = deq_out;
            deq_idx = deq_idx + 1;
        end
    end

    // 执行单分块计算并统计从 start 拉高至 done 拉高的准确时钟周期数
    task run_tile;
        input [1:0]        mode_i;
        input [ADDR_W:0]   klen_i;
        input [ADDR_W-1:0] base_i;
        input              keep_i;
        input signed [15:0] m_i;
        input [4:0]        sh_i;
        begin
            deq_idx = 0;
            @(negedge clk);
            op_mode  = mode_i;
            k_len    = klen_i;
            out_base = base_i;
            acc_keep = keep_i;
            scale_m  = m_i;
            shift    = sh_i;
            start    = 1'b1;
            tile_cyc = 0;
            @(posedge clk);
            @(negedge clk);
            start = 1'b0;
            while (!done) begin
                @(posedge clk);
                tile_cyc = tile_cyc + 1;
            end
        end
    endtask

    // 校验 16 个通道的 16 位反量化输出与 8 位输出缓存读回值
    task check_outputs;
        input [ADDR_W-1:0] base_i;
        input [4:0]        eff_sh_i;
        input [255:0]      tag;
        begin
            if (deq_idx !== NUM_PE) begin
                $display("FAIL %0s: deq_idx=%0d", tag, deq_idx);
                case_err = case_err + 1;
            end
            for (i = 0; i < NUM_PE; i = i + 1) begin
                @(negedge clk);
                out_re    = 1'b1;
                out_raddr = base_i + i[ADDR_W-1:0];
                @(posedge clk);
                #1;
                exp_s = golden_acc[i] >>> eff_sh_i;
                if (exp_s > 32'sd32767)       exp_deq = 16'sd32767;
                else if (exp_s < -32'sd32768) exp_deq = -16'sd32768;
                else                          exp_deq = exp_s[15:0];
                if (exp_s > 32'sd127)         exp_q = 8'sd127;
                else if (exp_s < -32'sd127)   exp_q = -8'sd127;
                else                          exp_q = exp_s[7:0];
                if (out_rdata !== exp_q || deq_cap[i] !== exp_deq) begin
                    $display("FAIL %0s lane %0d: q=%0d(exp %0d) deq=%0d(exp %0d)",
                             tag, i, out_rdata, exp_q, deq_cap[i], exp_deq);
                    case_err = case_err + 1;
                end
            end
            @(negedge clk);
            out_re = 1'b0;
            err_cnt = err_cnt + case_err;
        end
    endtask

    initial begin
        rst_n = 0; start = 0; op_mode = 0; k_len = 0; out_base = 0; acc_keep = 0;
        scale_m = 16'sd1; shift = 5'd0;
        act_we = 0; act_q_en = 0; act_waddr = 0; act_wdata = 0;
        wgt_we = 0; wgt_waddr = 0; wgt_wdata = 0;
        out_re = 0; out_raddr = 0;
        err_cnt = 0; deq_idx = 0;

        #12;
        rst_n = 1;

        // 测试 1：在线激活量化（16->8 位）+ 256 维单分块矩阵乘向量
        case_err = 0;
        for (i = 0; i < NUM_PE; i = i + 1) golden_acc[i] = 0;
        @(negedge clk);
        scale_m = 16'sd1;
        shift   = 5'd2;
        for (k = 0; k < DEPTH; k = k + 1) begin
            a_val = ((k % 17) - 8);
            act_we    = 1'b1;
            act_q_en  = 1'b1;
            act_waddr = k[ADDR_W-1:0];
            act_wdata = a_val[13:0] * 16'sd4;
            wgt_we    = 1'b1;
            wgt_waddr = k[ADDR_W-1:0];
            for (i = 0; i < NUM_PE; i = i + 1) begin
                w_val = ((i + k) % 9) - 4;
                wgt_wdata[i*8 +: 8] = w_val[7:0];
                golden_acc[i] = golden_acc[i] + a_val * w_val;
            end
            @(posedge clk);
            @(negedge clk);
        end
        act_we = 1'b0; act_q_en = 1'b0; wgt_we = 1'b0;
        repeat (3) @(posedge clk);
        run_tile(2'd0, 9'd256, 8'd0, 1'b0, 16'sd1, 5'd3);
        check_outputs(8'd0, 5'd3, "Test1");
        $display("TEST1 OnlineQuant+GEMV(K=256): tiles=1, cycles=%0d, errors=%0d", tile_cyc, case_err);

        // 测试 2：1024 维隐藏层线性投影（4 个分块连续累加）
        case_err = 0;
        total_cyc = 0;
        for (i = 0; i < NUM_PE; i = i + 1) golden_acc[i] = 0;
        for (t = 0; t < 4; t = t + 1) begin
            for (k = 0; k < DEPTH; k = k + 1) begin
                kg = t * DEPTH + k;
                a_val = (kg % 23) - 11;
                @(negedge clk);
                act_we    = 1'b1;
                act_q_en  = 1'b0;
                act_waddr = k[ADDR_W-1:0];
                act_wdata = a_val[15:0];
                wgt_we    = 1'b1;
                wgt_waddr = k[ADDR_W-1:0];
                for (i = 0; i < NUM_PE; i = i + 1) begin
                    w_val = ((i * 3 + kg) % 15) - 7;
                    wgt_wdata[i*8 +: 8] = w_val[7:0];
                    golden_acc[i] = golden_acc[i] + a_val * w_val;
                end
                @(posedge clk);
            end
            @(negedge clk);
            act_we = 1'b0; wgt_we = 1'b0;
            run_tile(2'd0, 9'd256, 8'd16, (t != 0), 16'sd1, 5'd5);
            total_cyc = total_cyc + tile_cyc;
        end
        check_outputs(8'd16, 5'd5, "Test2");
        $display("TEST2 GEMV(K=1024): tiles=4, cycles=%0d, errors=%0d", total_cyc, case_err);

        // 测试 3：3584 维前馈降维层长内积（14 分块累加 + 32 位防溢出验证）
        case_err = 0;
        total_cyc = 0;
        max_abs_acc = 0;
        for (i = 0; i < NUM_PE; i = i + 1) golden_acc[i] = 0;
        for (t = 0; t < 14; t = t + 1) begin
            for (k = 0; k < DEPTH; k = k + 1) begin
                a_val = 32'sd127;
                @(negedge clk);
                act_we    = 1'b1;
                act_q_en  = 1'b0;
                act_waddr = k[ADDR_W-1:0];
                act_wdata = 16'sd127;
                wgt_we    = 1'b1;
                wgt_waddr = k[ADDR_W-1:0];
                for (i = 0; i < NUM_PE; i = i + 1) begin
                    w_val = (i[0] == 1'b0) ? (32'sd100 + i) : -(32'sd100 + i);
                    wgt_wdata[i*8 +: 8] = w_val[7:0];
                    golden_acc[i] = golden_acc[i] + a_val * w_val;
                end
                @(posedge clk);
            end
            @(negedge clk);
            act_we = 1'b0; wgt_we = 1'b0;
            run_tile(2'd0, 9'd256, 8'd32, (t != 0), 16'sd1, 5'd12);
            total_cyc = total_cyc + tile_cyc;
        end
        for (i = 0; i < NUM_PE; i = i + 1) begin
            if (golden_acc[i] > max_abs_acc)  max_abs_acc = golden_acc[i];
            if (-golden_acc[i] > max_abs_acc) max_abs_acc = -golden_acc[i];
        end
        check_outputs(8'd32, 5'd12, "Test3");
        $display("TEST3 FFN_GEMV(K=3584): tiles=14, cycles=%0d, max_abs_acc=%0d, errors=%0d",
                 total_cyc, max_abs_acc, case_err);

        // 测试 4：自注意力打分 Q*K^T/sqrt(256)（模式 1 自动叠加右移 4 位）
        case_err = 0;
        for (i = 0; i < NUM_PE; i = i + 1) golden_acc[i] = 0;
        for (k = 0; k < DEPTH; k = k + 1) begin
            a_val = ((k % 15) - 7) * 2;
            @(negedge clk);
            act_we    = 1'b1;
            act_q_en  = 1'b0;
            act_waddr = k[ADDR_W-1:0];
            act_wdata = a_val[15:0];
            wgt_we    = 1'b1;
            wgt_waddr = k[ADDR_W-1:0];
            for (i = 0; i < NUM_PE; i = i + 1) begin
                w_val = (i - 8) * 3;
                wgt_wdata[i*8 +: 8] = w_val[7:0];
                golden_acc[i] = golden_acc[i] + a_val * w_val;
            end
            @(posedge clk);
        end
        @(negedge clk);
        act_we = 1'b0; wgt_we = 1'b0;
        run_tile(2'd1, 9'd256, 8'd48, 1'b0, 16'sd1, 5'd0);
        check_outputs(8'd48, 5'd4, "Test4");
        $display("TEST4 Attention_QKT(dk=256): tiles=1, cycles=%0d, errors=%0d", tile_cyc, case_err);

        // 测试 5：自注意力加权求和 P*V（上下文长度 512，2 分块累加）
        case_err = 0;
        total_cyc = 0;
        for (i = 0; i < NUM_PE; i = i + 1) golden_acc[i] = 0;
        for (t = 0; t < 2; t = t + 1) begin
            for (k = 0; k < DEPTH; k = k + 1) begin
                kg = t * DEPTH + k;
                a_val = (kg % 31) - 15;
                @(negedge clk);
                act_we    = 1'b1;
                act_q_en  = 1'b0;
                act_waddr = k[ADDR_W-1:0];
                act_wdata = a_val[15:0];
                wgt_we    = 1'b1;
                wgt_waddr = k[ADDR_W-1:0];
                for (i = 0; i < NUM_PE; i = i + 1) begin
                    w_val = ((i * 5 + kg) % 19) - 9;
                    wgt_wdata[i*8 +: 8] = w_val[7:0];
                    golden_acc[i] = golden_acc[i] + a_val * w_val;
                end
                @(posedge clk);
            end
            @(negedge clk);
            act_we = 1'b0; wgt_we = 1'b0;
            run_tile(2'd2, 9'd256, 8'd64, (t != 0), 16'sd1, 5'd6);
            total_cyc = total_cyc + tile_cyc;
        end
        check_outputs(8'd64, 5'd6, "Test5");
        $display("TEST5 Attention_PV(L=512): tiles=2, cycles=%0d, errors=%0d", total_cyc, case_err);


        // 测试 6：真实 Qwen3.5-0.8B 量化层 (model.layers.0.linear_attn.in_proj_qkv 切片)
        //        使用 16 个非单位逐通道 15-bit 定点乘数 (M_i, S_i) 逐拍馈送验证
        begin : test6_real_layer
            reg signed [15:0] t6_m  [0:NUM_PE-1];
            reg [4:0]         t6_sh [0:NUM_PE-1];
            reg signed [7:0]  t6_x  [0:DEPTH-1];
            reg signed [47:0] t6_prod, t6_shifted;
            reg signed [15:0] t6_exp_deq;
            reg signed [7:0]  t6_exp_q;
            t6_m[ 0]  = 16'sd20931; t6_sh[ 0] = 5'd23;
            t6_m[ 1]  = 16'sd29580; t6_sh[ 1] = 5'd24;
            t6_m[ 2]  = 16'sd25945; t6_sh[ 2] = 5'd23;
            t6_m[ 3]  = 16'sd25945; t6_sh[ 3] = 5'd22;
            t6_m[ 4]  = 16'sd19678; t6_sh[ 4] = 5'd23;
            t6_m[ 5]  = 16'sd18174; t6_sh[ 5] = 5'd23;
            t6_m[ 6]  = 16'sd22060; t6_sh[ 6] = 5'd23;
            t6_m[ 7]  = 16'sd30332; t6_sh[ 7] = 5'd24;
            t6_m[ 8]  = 16'sd24190; t6_sh[ 8] = 5'd23;
            t6_m[ 9]  = 16'sd26446; t6_sh[ 9] = 5'd23;
            t6_m[10]  = 16'sd23313; t6_sh[10] = 5'd23;
            t6_m[11]  = 16'sd26822; t6_sh[11] = 5'd24;
            t6_m[12]  = 16'sd18550; t6_sh[12] = 5'd23;
            t6_m[13]  = 16'sd21558; t6_sh[13] = 5'd23;
            t6_m[14]  = 16'sd32337; t6_sh[14] = 5'd24;
            t6_m[15]  = 16'sd24566; t6_sh[15] = 5'd23;
            t6_x[  0]=-8'sd6; t6_x[  1]=8'sd25; t6_x[  2]=8'sd21; t6_x[  3]=8'sd4; t6_x[  4]=-8'sd1; t6_x[  5]=-8'sd25; t6_x[  6]=-8'sd46; t6_x[  7]=-8'sd1;
            t6_x[  8]=-8'sd18; t6_x[  9]=8'sd7; t6_x[ 10]=-8'sd50; t6_x[ 11]=8'sd12; t6_x[ 12]=-8'sd6; t6_x[ 13]=-8'sd30; t6_x[ 14]=8'sd34; t6_x[ 15]=8'sd1;
            t6_x[ 16]=8'sd8; t6_x[ 17]=8'sd127; t6_x[ 18]=8'sd30; t6_x[ 19]=-8'sd27; t6_x[ 20]=-8'sd18; t6_x[ 21]=8'sd53; t6_x[ 22]=8'sd49; t6_x[ 23]=-8'sd36;
            t6_x[ 24]=-8'sd74; t6_x[ 25]=8'sd52; t6_x[ 26]=-8'sd26; t6_x[ 27]=8'sd74; t6_x[ 28]=8'sd31; t6_x[ 29]=8'sd23; t6_x[ 30]=-8'sd20; t6_x[ 31]=8'sd20;
            t6_x[ 32]=8'sd32; t6_x[ 33]=-8'sd31; t6_x[ 34]=8'sd14; t6_x[ 35]=-8'sd35; t6_x[ 36]=-8'sd40; t6_x[ 37]=8'sd21; t6_x[ 38]=-8'sd29; t6_x[ 39]=8'sd21;
            t6_x[ 40]=-8'sd57; t6_x[ 41]=-8'sd31; t6_x[ 42]=8'sd8; t6_x[ 43]=8'sd24; t6_x[ 44]=8'sd44; t6_x[ 45]=8'sd30; t6_x[ 46]=-8'sd16; t6_x[ 47]=-8'sd25;
            t6_x[ 48]=-8'sd31; t6_x[ 49]=-8'sd56; t6_x[ 50]=-8'sd3; t6_x[ 51]=-8'sd14; t6_x[ 52]=8'sd16; t6_x[ 53]=8'sd38; t6_x[ 54]=8'sd2; t6_x[ 55]=-8'sd30;
            t6_x[ 56]=8'sd13; t6_x[ 57]=-8'sd16; t6_x[ 58]=-8'sd41; t6_x[ 59]=-8'sd53; t6_x[ 60]=8'sd15; t6_x[ 61]=-8'sd12; t6_x[ 62]=-8'sd3; t6_x[ 63]=8'sd28;
            t6_x[ 64]=8'sd20; t6_x[ 65]=-8'sd41; t6_x[ 66]=-8'sd42; t6_x[ 67]=8'sd3; t6_x[ 68]=8'sd70; t6_x[ 69]=-8'sd40; t6_x[ 70]=-8'sd10; t6_x[ 71]=-8'sd15;
            t6_x[ 72]=8'sd9; t6_x[ 73]=-8'sd10; t6_x[ 74]=8'sd6; t6_x[ 75]=8'sd11; t6_x[ 76]=8'sd17; t6_x[ 77]=8'sd10; t6_x[ 78]=8'sd5; t6_x[ 79]=8'sd30;
            t6_x[ 80]=8'sd47; t6_x[ 81]=-8'sd17; t6_x[ 82]=8'sd43; t6_x[ 83]=8'sd10; t6_x[ 84]=8'sd11; t6_x[ 85]=-8'sd16; t6_x[ 86]=8'sd57; t6_x[ 87]=8'sd16;
            t6_x[ 88]=8'sd3; t6_x[ 89]=8'sd35; t6_x[ 90]=-8'sd44; t6_x[ 91]=8'sd11; t6_x[ 92]=-8'sd70; t6_x[ 93]=8'sd68; t6_x[ 94]=8'sd5; t6_x[ 95]=-8'sd38;
            t6_x[ 96]=-8'sd43; t6_x[ 97]=-8'sd46; t6_x[ 98]=8'sd23; t6_x[ 99]=-8'sd2; t6_x[100]=8'sd34; t6_x[101]=8'sd28; t6_x[102]=8'sd43; t6_x[103]=8'sd2;
            t6_x[104]=-8'sd38; t6_x[105]=-8'sd3; t6_x[106]=8'sd39; t6_x[107]=8'sd13; t6_x[108]=-8'sd22; t6_x[109]=-8'sd2; t6_x[110]=-8'sd48; t6_x[111]=-8'sd50;
            t6_x[112]=-8'sd11; t6_x[113]=-8'sd3; t6_x[114]=8'sd44; t6_x[115]=-8'sd1; t6_x[116]=-8'sd22; t6_x[117]=8'sd1; t6_x[118]=8'sd8; t6_x[119]=-8'sd30;
            t6_x[120]=8'sd4; t6_x[121]=-8'sd28; t6_x[122]=-8'sd6; t6_x[123]=-8'sd3; t6_x[124]=8'sd15; t6_x[125]=-8'sd84; t6_x[126]=-8'sd35; t6_x[127]=8'sd12;
            t6_x[128]=8'sd28; t6_x[129]=8'sd33; t6_x[130]=-8'sd12; t6_x[131]=-8'sd7; t6_x[132]=-8'sd5; t6_x[133]=8'sd27; t6_x[134]=-8'sd21; t6_x[135]=-8'sd55;
            t6_x[136]=8'sd11; t6_x[137]=-8'sd36; t6_x[138]=8'sd13; t6_x[139]=-8'sd13; t6_x[140]=-8'sd23; t6_x[141]=8'sd28; t6_x[142]=-8'sd115; t6_x[143]=8'sd16;
            t6_x[144]=-8'sd23; t6_x[145]=-8'sd32; t6_x[146]=-8'sd62; t6_x[147]=-8'sd27; t6_x[148]=8'sd5; t6_x[149]=8'sd42; t6_x[150]=-8'sd35; t6_x[151]=-8'sd19;
            t6_x[152]=8'sd13; t6_x[153]=8'sd17; t6_x[154]=-8'sd23; t6_x[155]=8'sd7; t6_x[156]=-8'sd38; t6_x[157]=8'sd55; t6_x[158]=8'sd41; t6_x[159]=8'sd19;
            t6_x[160]=-8'sd33; t6_x[161]=8'sd17; t6_x[162]=8'sd11; t6_x[163]=8'sd44; t6_x[164]=-8'sd39; t6_x[165]=-8'sd53; t6_x[166]=-8'sd15; t6_x[167]=8'sd86;
            t6_x[168]=-8'sd20; t6_x[169]=-8'sd36; t6_x[170]=8'sd1; t6_x[171]=8'sd3; t6_x[172]=-8'sd2; t6_x[173]=-8'sd32; t6_x[174]=8'sd29; t6_x[175]=-8'sd10;
            t6_x[176]=-8'sd8; t6_x[177]=-8'sd43; t6_x[178]=8'sd76; t6_x[179]=-8'sd1; t6_x[180]=8'sd6; t6_x[181]=-8'sd22; t6_x[182]=-8'sd59; t6_x[183]=-8'sd16;
            t6_x[184]=8'sd26; t6_x[185]=8'sd0; t6_x[186]=-8'sd20; t6_x[187]=8'sd31; t6_x[188]=-8'sd88; t6_x[189]=8'sd20; t6_x[190]=8'sd13; t6_x[191]=8'sd10;
            t6_x[192]=-8'sd47; t6_x[193]=8'sd41; t6_x[194]=8'sd1; t6_x[195]=-8'sd7; t6_x[196]=-8'sd56; t6_x[197]=-8'sd17; t6_x[198]=8'sd50; t6_x[199]=8'sd17;
            t6_x[200]=-8'sd47; t6_x[201]=-8'sd42; t6_x[202]=-8'sd62; t6_x[203]=-8'sd12; t6_x[204]=-8'sd91; t6_x[205]=8'sd82; t6_x[206]=-8'sd45; t6_x[207]=8'sd17;
            t6_x[208]=8'sd16; t6_x[209]=-8'sd9; t6_x[210]=8'sd31; t6_x[211]=8'sd11; t6_x[212]=8'sd30; t6_x[213]=-8'sd27; t6_x[214]=-8'sd51; t6_x[215]=8'sd24;
            t6_x[216]=-8'sd70; t6_x[217]=8'sd53; t6_x[218]=8'sd9; t6_x[219]=8'sd19; t6_x[220]=8'sd13; t6_x[221]=-8'sd11; t6_x[222]=-8'sd15; t6_x[223]=8'sd34;
            t6_x[224]=8'sd30; t6_x[225]=8'sd29; t6_x[226]=-8'sd25; t6_x[227]=-8'sd34; t6_x[228]=8'sd2; t6_x[229]=-8'sd30; t6_x[230]=8'sd17; t6_x[231]=8'sd45;
            t6_x[232]=8'sd62; t6_x[233]=8'sd0; t6_x[234]=-8'sd35; t6_x[235]=8'sd30; t6_x[236]=8'sd33; t6_x[237]=8'sd63; t6_x[238]=8'sd27; t6_x[239]=8'sd28;
            t6_x[240]=8'sd31; t6_x[241]=-8'sd28; t6_x[242]=8'sd17; t6_x[243]=8'sd1; t6_x[244]=-8'sd48; t6_x[245]=8'sd44; t6_x[246]=8'sd14; t6_x[247]=-8'sd17;
            t6_x[248]=8'sd16; t6_x[249]=8'sd46; t6_x[250]=-8'sd98; t6_x[251]=-8'sd8; t6_x[252]=8'sd3; t6_x[253]=-8'sd22; t6_x[254]=-8'sd30; t6_x[255]=-8'sd4;
            case_err = 0;
            for (i = 0; i < NUM_PE; i = i + 1) golden_acc[i] = 0;
            for (k = 0; k < DEPTH; k = k + 1) begin
                @(negedge clk);
                act_we    = 1'b1;
                act_q_en  = 1'b0;
                act_waddr = k[ADDR_W-1:0];
                act_wdata = {{8{t6_x[k][7]}}, t6_x[k]};
                wgt_we    = 1'b1;
                wgt_waddr = k[ADDR_W-1:0];
                case (k)
                    8'd  0: wgt_wdata = 128'h26f9fce14ef702f90aebad0e05d9e0ed;
                    8'd  1: wgt_wdata = 128'hfcede6faef01fbf7defff3f1000dee0a;
                    8'd  2: wgt_wdata = 128'hfeef07fcffe7fc140404ef1cf80a000e;
                    8'd  3: wgt_wdata = 128'h080d170121f80cfcdf02fe0719080403;
                    8'd  4: wgt_wdata = 128'h020819d9d1fc1ef9090005110f181b20;
                    8'd  5: wgt_wdata = 128'h17fcdedd130efbf6f31505e50df7f902;
                    8'd  6: wgt_wdata = 128'h1a0eeb37b2faee1300d118051b03ea16;
                    8'd  7: wgt_wdata = 128'hf00e31f2e60517da23ebeb202c0303d3;
                    8'd  8: wgt_wdata = 128'hf9f40df2e8e809edf8e706f301e4e2f4;
                    8'd  9: wgt_wdata = 128'h10102124db26f1f3f0eff8eb0efce8e8;
                    8'd 10: wgt_wdata = 128'hf70601e6d60af10d0af401fde6f4ea03;
                    8'd 11: wgt_wdata = 128'hf0e2f309fce7dff92df11a020afafc04;
                    8'd 12: wgt_wdata = 128'h020008f30e02f6f606160e28e20df7e8;
                    8'd 13: wgt_wdata = 128'h02f604eff0edfbfb201802f9e2feede4;
                    8'd 14: wgt_wdata = 128'h09cd06f8271f2719241c0e03d91416f9;
                    8'd 15: wgt_wdata = 128'h0e19d1eb021df30af50dd21cb908dc18;
                    8'd 16: wgt_wdata = 128'h090ce7fc0de3faf42cfcefec19f0e117;
                    8'd 17: wgt_wdata = 128'h0133071de0fae9d90703181457220dfc;
                    8'd 18: wgt_wdata = 128'hf90c182d33f8fefafef20de2cafff3eb;
                    8'd 19: wgt_wdata = 128'hf5f1e8e9dcddfffa2e0e1101fc032d15;
                    8'd 20: wgt_wdata = 128'h1015cbe9f43316ea02fbf8230c07fefa;
                    8'd 21: wgt_wdata = 128'hf5fb0d021607ee02f907ebfbe20ae9f8;
                    8'd 22: wgt_wdata = 128'hfa04f1f6f7efe8f210f7f8ebeb0d19e3;
                    8'd 23: wgt_wdata = 128'h1edafdfa15faf81338c0f0eb1b1df5f9;
                    8'd 24: wgt_wdata = 128'h090d011f00faff09e4ef020f27fa00f5;
                    8'd 25: wgt_wdata = 128'hf71ded071902f21aecee08d80f0518fa;
                    8'd 26: wgt_wdata = 128'h0ddb0d321fe90712131b1a0902f41d30;
                    8'd 27: wgt_wdata = 128'h1e2cfdf9b0de1d12fce900ff24062427;
                    8'd 28: wgt_wdata = 128'headf2eebe908f5e9f500f6ffff083e0f;
                    8'd 29: wgt_wdata = 128'hedeaf0f8b30707ffc01cec0903f90017;
                    8'd 30: wgt_wdata = 128'hf80a18f7df0201e906ffca04eb1c21e8;
                    8'd 31: wgt_wdata = 128'h09e102f8ce0e1ae806ea120623f90bf8;
                    8'd 32: wgt_wdata = 128'h2cfe0c132703f20c1eeafeebffe912f0;
                    8'd 33: wgt_wdata = 128'hf4f4ffdd17090bf91217f81612ee210e;
                    8'd 34: wgt_wdata = 128'hf7cc02ee21fa0b0f3ed8161e1403f4f1;
                    8'd 35: wgt_wdata = 128'he514e50f07e400f00f15dcee10f9f7e9;
                    8'd 36: wgt_wdata = 128'h0d45e02ff0fd0806f8040bf11ef7e4f4;
                    8'd 37: wgt_wdata = 128'h18ea01f82c00f4e9d8d8e91cf61d0419;
                    8'd 38: wgt_wdata = 128'h05060500e6fcf6fae60f09faccfefbe7;
                    8'd 39: wgt_wdata = 128'h07cdf3f1e4feedf906021715ea1724eb;
                    8'd 40: wgt_wdata = 128'hf2f206df24f6100e04100db8ee071d13;
                    8'd 41: wgt_wdata = 128'h0d05f0fa09080b28f8e0f1d3e90afae1;
                    8'd 42: wgt_wdata = 128'h8118fe30f20afee7170534062113beec;
                    8'd 43: wgt_wdata = 128'h09f61cf7f617ff0d01fddf0b121504f8;
                    8'd 44: wgt_wdata = 128'hfde4ddf3270100feea2b13e4c1fe1c00;
                    8'd 45: wgt_wdata = 128'hfbff1d0feffdf0f7fb02f2f20209060d;
                    8'd 46: wgt_wdata = 128'h140b0028b00206faf9eee4ed2609e911;
                    8'd 47: wgt_wdata = 128'hfa1a05f1090a0807f2e7cadcea07dff7;
                    8'd 48: wgt_wdata = 128'hec01ea001a0000eee02713ff05040c0d;
                    8'd 49: wgt_wdata = 128'hcb06f5951106f507f81307ff0b2b37ef;
                    8'd 50: wgt_wdata = 128'h0e0bf6101d00f5051229ff04fbf42611;
                    8'd 51: wgt_wdata = 128'h0011fb0d1ff50d200804f511f3021f0b;
                    8'd 52: wgt_wdata = 128'he3fff8fe15080402fe0cee15f6050301;
                    8'd 53: wgt_wdata = 128'h10e70bfa0bdd05e40913122515f505f6;
                    8'd 54: wgt_wdata = 128'h0ceb0bf7f71c0826f2fbe1072e170cf5;
                    8'd 55: wgt_wdata = 128'hd713fdf021f9f7db1a041a0b0e14e526;
                    8'd 56: wgt_wdata = 128'hf4f8cdfcf60c13f8b5110253eafa0cf4;
                    8'd 57: wgt_wdata = 128'hec1efe1d2f05f30d0f1321f70b0c0415;
                    8'd 58: wgt_wdata = 128'h1ffe20204bf6f8edf2ecfff812fafa01;
                    8'd 59: wgt_wdata = 128'h1c0306ff0a091200df05e309cef70a0a;
                    8'd 60: wgt_wdata = 128'hfd1ef70ce203f91c13fc0606f8000bf0;
                    8'd 61: wgt_wdata = 128'h032415332801e20f06f5e0f51113db21;
                    8'd 62: wgt_wdata = 128'h01f01bcc1415fc03170403f7f315dffe;
                    8'd 63: wgt_wdata = 128'h07f4edfdf7fb06ea130cd80c000604fc;
                    8'd 64: wgt_wdata = 128'hfb1cfb252efde8fa2afc0efcf50c1805;
                    8'd 65: wgt_wdata = 128'h0a1f02e34a080cdbf4d6ebee02060aea;
                    8'd 66: wgt_wdata = 128'h012001e9db14150d27f7280137edabf3;
                    8'd 67: wgt_wdata = 128'h2e0809f5dbddebfc1af722f702e2fbf2;
                    8'd 68: wgt_wdata = 128'h0ef01bdfdcfee90801f5ececeff8faf5;
                    8'd 69: wgt_wdata = 128'hf2f0df1235030df01dfdf4f907041dd8;
                    8'd 70: wgt_wdata = 128'hfe0700f5fb01fef9200918eff215040a;
                    8'd 71: wgt_wdata = 128'hf704e413ee0311ee1c02f20117edd7f9;
                    8'd 72: wgt_wdata = 128'hf60c041ae61cff190cf9f6210bfe0ded;
                    8'd 73: wgt_wdata = 128'h03f31917e9fe0b122b06e7f605f5f6f1;
                    8'd 74: wgt_wdata = 128'h42f909f39cfdf1ed00f9a8ec08f4faf3;
                    8'd 75: wgt_wdata = 128'h02fce9f3ee05fc0c12f9e81ceef6f902;
                    8'd 76: wgt_wdata = 128'h0cb6f0050fe20ce807e8f70bf7e5d8fe;
                    8'd 77: wgt_wdata = 128'h03d2d006d926f6ea0c11eaff2ae2e1f4;
                    8'd 78: wgt_wdata = 128'hb911f335c6d7f810210504dfd1502405;
                    8'd 79: wgt_wdata = 128'hfdfc0cdc391b07ee0208f016f50a02ed;
                    8'd 80: wgt_wdata = 128'he704fcfae413090ae1031df610121c18;
                    8'd 81: wgt_wdata = 128'h00f61515fcfcfdfef9ec29050b021a02;
                    8'd 82: wgt_wdata = 128'hfb251604ff0110ddc0130639f8fdd825;
                    8'd 83: wgt_wdata = 128'h0802f103fcf7fcdd05fc05f8fe0c2002;
                    8'd 84: wgt_wdata = 128'hecdd11110f10060a06023afa19fe1621;
                    8'd 85: wgt_wdata = 128'h15efdfd123f91afa261e0227d4f6adf7;
                    8'd 86: wgt_wdata = 128'h0008e00a52f706f5f2ef08d0d219ee12;
                    8'd 87: wgt_wdata = 128'h1cc5efc6050df5f80f07f4d9df09dde6;
                    8'd 88: wgt_wdata = 128'h3cff01c3d800fe1422fd340ac336f40c;
                    8'd 89: wgt_wdata = 128'h17df10f53516fe16e8c7d8b20cdf1ed6;
                    8'd 90: wgt_wdata = 128'hf6faea1327091fedee140f05f7fe1dfb;
                    8'd 91: wgt_wdata = 128'hfffb1afde9f901f20d07cc15ed0518f3;
                    8'd 92: wgt_wdata = 128'hfaeafd07e70f11f72c2813ee0af821fc;
                    8'd 93: wgt_wdata = 128'h101b2722da0110ef452aeee6f6122e14;
                    8'd 94: wgt_wdata = 128'hf90300f135f4090fe306e90b060a0b2a;
                    8'd 95: wgt_wdata = 128'h0f1912adf7e5fb00f8febc12e1f02d08;
                    8'd 96: wgt_wdata = 128'h02f206fee803f60b1605fff4e6fcfcff;
                    8'd 97: wgt_wdata = 128'hf5e5f90116f70dfff407f5f62f0af00d;
                    8'd 98: wgt_wdata = 128'h1107012011e40c17290bf0c5f403f80d;
                    8'd 99: wgt_wdata = 128'h160010f43006240af20ee5e8f40a0e05;
                    8'd100: wgt_wdata = 128'hdc19ec003ae800f2f8222ef2f9f72102;
                    8'd101: wgt_wdata = 128'h02efe9e63cff2b00d604e40c220efa16;
                    8'd102: wgt_wdata = 128'he41013db3eda11f4f8f40ade00f01412;
                    8'd103: wgt_wdata = 128'hf4efe609ff07d10aeb00b2f8ede5f905;
                    8'd104: wgt_wdata = 128'hee04f4de00e8fdf414f920e0e318f6e4;
                    8'd105: wgt_wdata = 128'he30ef701fe220eef1210331cf81206e9;
                    8'd106: wgt_wdata = 128'heb1fe7ee05fa09e6f6f1e603040a0e05;
                    8'd107: wgt_wdata = 128'h14df17e416ef0b01f80918f2f6f2f4ff;
                    8'd108: wgt_wdata = 128'h01cc04d6bff90ffd031c01120908bee2;
                    8'd109: wgt_wdata = 128'hf849ed05e3e8ecefdae216d50ceefcbe;
                    8'd110: wgt_wdata = 128'h04f2fcf9f21cf8e302ea0dfd02f318fb;
                    8'd111: wgt_wdata = 128'h07f3e419dc02fcff0ff1d003b700e207;
                    8'd112: wgt_wdata = 128'h11070bfde8f6f5eae8fcff0f111410f3;
                    8'd113: wgt_wdata = 128'hffe704ff1afcf9ebea0108f5eefaeefa;
                    8'd114: wgt_wdata = 128'h221207fdee09f5f9fcdeffe6dd0633d9;
                    8'd115: wgt_wdata = 128'hf2f9eef25bf7e706ef1615f9000f140c;
                    8'd116: wgt_wdata = 128'h10c3f02f03f500e7f50400f506001502;
                    8'd117: wgt_wdata = 128'hed080df92704ea1609111a07f3fdfbf5;
                    8'd118: wgt_wdata = 128'hf0eefeff0afcf80618e70d040de6fb00;
                    8'd119: wgt_wdata = 128'hf50bf45867fe0d09ddfd4010000ff1f8;
                    8'd120: wgt_wdata = 128'h0008f401efff0511f4170b141604cbd0;
                    8'd121: wgt_wdata = 128'h0d2bf32204f50bfb1e1315f814190709;
                    8'd122: wgt_wdata = 128'hfdf50e0612000009010f23fc05fb1325;
                    8'd123: wgt_wdata = 128'hfe2912220e0417e1ffe61106f9e7d214;
                    8'd124: wgt_wdata = 128'hf011f7d70de904f8f6050bfef11e0013;
                    8'd125: wgt_wdata = 128'hf50eeaf910010d0a092a34e009ed1500;
                    8'd126: wgt_wdata = 128'hdaf7f4051d01f824e50fe7f30504f2f8;
                    8'd127: wgt_wdata = 128'heef11819de05dc21e917e3041a06d80f;
                    8'd128: wgt_wdata = 128'hf4f9c103fd10022427ef011605fa10ed;
                    8'd129: wgt_wdata = 128'h2e06048bf2fd0a02360d28f226efc402;
                    8'd130: wgt_wdata = 128'heaf22efbf50817e701f1e8dcee18c9ff;
                    8'd131: wgt_wdata = 128'h220303e2de090405f91a96ec1ebd0500;
                    8'd132: wgt_wdata = 128'h030224fefd0610f1f1fcf92b0806f3f0;
                    8'd133: wgt_wdata = 128'hfc23efe020d3ede71215dffa10fbce17;
                    8'd134: wgt_wdata = 128'hefd6f30af321010befddfdf724111b0c;
                    8'd135: wgt_wdata = 128'he51eeef543fceef029fae71000140cf6;
                    8'd136: wgt_wdata = 128'hfe0cf609ccf901ff03f3ca0e0b0716e4;
                    8'd137: wgt_wdata = 128'hf6ff110ee2190bde250411ef2b06ef08;
                    8'd138: wgt_wdata = 128'h20030710f2fefa03f9136d14ee340412;
                    8'd139: wgt_wdata = 128'hfff727130500f8fe1a140e17ed1d1511;
                    8'd140: wgt_wdata = 128'hf30609bccaf706efef03eb0b0eece1e3;
                    8'd141: wgt_wdata = 128'he30e3f14230fe7221ffd080af0070f06;
                    8'd142: wgt_wdata = 128'h0d0c05155b0611ff12022cebfebf3e10;
                    8'd143: wgt_wdata = 128'h16f009e5d00303f9fa05cff449137b06;
                    8'd144: wgt_wdata = 128'hfbf70a1d3a040ceaee0bcf0ee5fa0504;
                    8'd145: wgt_wdata = 128'he8f603fe03fde9fb13f510de04101216;
                    8'd146: wgt_wdata = 128'hf5fcf8091606f9f5e4e4f0f82cfa27f1;
                    8'd147: wgt_wdata = 128'h10ceefdc0dd5ee210b7ff7d41709fc7f;
                    8'd148: wgt_wdata = 128'he008f11dfe16160c30f400111718c818;
                    8'd149: wgt_wdata = 128'hf722fdf8fdf7f409d4f9e30ef514cffe;
                    8'd150: wgt_wdata = 128'hf5f70d090e080802dfe81417fbfe30fd;
                    8'd151: wgt_wdata = 128'h02fc01f5e21b18f7090c05f6dffd1704;
                    8'd152: wgt_wdata = 128'hf7f904edfe02fa111608d500dd0511ff;
                    8'd153: wgt_wdata = 128'hf806d320b11704f01924242bfafe0ef8;
                    8'd154: wgt_wdata = 128'h1fe6f017f9fb09edfd05fdfe10fd01fe;
                    8'd155: wgt_wdata = 128'h03e4ffefe513010fe70100010217d70a;
                    8'd156: wgt_wdata = 128'hfde914e60a07fff108000df4e609010e;
                    8'd157: wgt_wdata = 128'hefb8ed11eaeafb00e5e2eedbe602e12f;
                    8'd158: wgt_wdata = 128'hf3edfc2ad3f90de22817f10ae7f1ddfa;
                    8'd159: wgt_wdata = 128'h021a08fc070c12f1f116f5f8f418f5fa;
                    8'd160: wgt_wdata = 128'hfc1102ef19e510fd11fadef2d801fde6;
                    8'd161: wgt_wdata = 128'hf3f6ec21eb0317f1c60dedfe03fbf8f3;
                    8'd162: wgt_wdata = 128'h04cf1be71ee2030d03d612fbecfdf6d3;
                    8'd163: wgt_wdata = 128'hf8f1f6f50f0f0310110d0b04f91a190b;
                    8'd164: wgt_wdata = 128'h1401073199fe03fefc0bf41623f80ffa;
                    8'd165: wgt_wdata = 128'h12aaffe80e3e1b027302e4ecfa07ece3;
                    8'd166: wgt_wdata = 128'h0232f10c04000105100627f206160cf2;
                    8'd167: wgt_wdata = 128'h141d09d8f7fb18243dfe3af3f31dd11d;
                    8'd168: wgt_wdata = 128'h03d202fd0d00001df2e32106f7f1f4d4;
                    8'd169: wgt_wdata = 128'h0ed5fbf20e0d1431ea26f7c2f7f4031b;
                    8'd170: wgt_wdata = 128'hf6fa080224dffa03fcf2defdf5fbf6ec;
                    8'd171: wgt_wdata = 128'h12eafef5db090702fdeb023c1aef20ce;
                    8'd172: wgt_wdata = 128'h1f0aefe839fcef1714ea0fe91210090e;
                    8'd173: wgt_wdata = 128'hf4d7ea09f50c050bfa0df7ebeefb0803;
                    8'd174: wgt_wdata = 128'hf3f7f10d0206ec0b01e9100af4fecc08;
                    8'd175: wgt_wdata = 128'h0cfa1214c50b0afce1021c1dec03df10;
                    8'd176: wgt_wdata = 128'h1406f5be0e10f8f3f3f6e0ed383db102;
                    8'd177: wgt_wdata = 128'h1609dfd3e9ed1f22f0ed000113ffe1f8;
                    8'd178: wgt_wdata = 128'he92a1bfde20ae7063626fee81009e11f;
                    8'd179: wgt_wdata = 128'he92df7d60504fbffd105f816f7faf901;
                    8'd180: wgt_wdata = 128'h240c0f03f6f90f06f603000cfc042401;
                    8'd181: wgt_wdata = 128'hfad8e226212af90aecfedff00e1026dc;
                    8'd182: wgt_wdata = 128'h0cbb07d8c6d329ccc0d0f1df1bf1d218;
                    8'd183: wgt_wdata = 128'hf8170805280814f900fb0ef308162ae7;
                    8'd184: wgt_wdata = 128'h120a18e508210e0bd303e2f00ded24ff;
                    8'd185: wgt_wdata = 128'hef0510f301e623e4100cfd18ede7bfc5;
                    8'd186: wgt_wdata = 128'h000df410d0f702ede4f8071000f8fd23;
                    8'd187: wgt_wdata = 128'h01f0fdfec6f812131c1616f9f70eeff6;
                    8'd188: wgt_wdata = 128'h04150bfbd316f51a2d05e4fff308060c;
                    8'd189: wgt_wdata = 128'hfcf90729f3fd0606070d1b1c07f2e501;
                    8'd190: wgt_wdata = 128'h4adb0ae01de8fc1708f95b0ce681f30b;
                    8'd191: wgt_wdata = 128'hfbef13e81f2cfb0026000402120925ed;
                    8'd192: wgt_wdata = 128'h9f03fbd3d1f7fcedcbf29efe2f05abf8;
                    8'd193: wgt_wdata = 128'h00c9edfecce4e7e268bdfe4c06fa123c;
                    8'd194: wgt_wdata = 128'hfe0f071bf4f5f806111124f1f40ae7f8;
                    8'd195: wgt_wdata = 128'hfdefe0d914231cfdd5220103fcf82a12;
                    8'd196: wgt_wdata = 128'hf2eb1802f00f0fed02f404fcd40dfe00;
                    8'd197: wgt_wdata = 128'h074a0f02fbebef13ed32071710220119;
                    8'd198: wgt_wdata = 128'he0fef40a1c0302fc02ec270b02d9ea00;
                    8'd199: wgt_wdata = 128'h062af5f622f62121eff009e2f8fccd06;
                    8'd200: wgt_wdata = 128'h0f0a1df2ee000cf6010c0cfdefef210a;
                    8'd201: wgt_wdata = 128'hfc090c021f08fef1def0fdfbe20fdaeb;
                    8'd202: wgt_wdata = 128'h1604fc04e5e5f4030121143d1afdf6e9;
                    8'd203: wgt_wdata = 128'hd3e0d316c6100dd0ca1b0717f9f1e5ee;
                    8'd204: wgt_wdata = 128'he91ad9f52ae0fef4120016e620f10a1c;
                    8'd205: wgt_wdata = 128'hf7b1f5271bfd0ffd120de7f90313010e;
                    8'd206: wgt_wdata = 128'hf70706fd2b17e9ed142f0d070e0021e4;
                    8'd207: wgt_wdata = 128'hf9d9df11f0c9fff439e602b9eff6ed03;
                    8'd208: wgt_wdata = 128'hf0000a1adcfde9040ef507f8eef827f4;
                    8'd209: wgt_wdata = 128'hedf8e910e2db06f80a09f70801041012;
                    8'd210: wgt_wdata = 128'he3ac0309d4f23800d2dcd7f4eafdea01;
                    8'd211: wgt_wdata = 128'h1e44ecf11b000000f4fe1adfeffaba08;
                    8'd212: wgt_wdata = 128'h0ff619ef09120ce9040cf6d9fb10df09;
                    8'd213: wgt_wdata = 128'h14f4fd00ee0f080641eb11e9020ee5fa;
                    8'd214: wgt_wdata = 128'h058cc5f80417f813da39160bf40703f5;
                    8'd215: wgt_wdata = 128'h02dff7f1152320e625befedbf902021f;
                    8'd216: wgt_wdata = 128'h02cde529e5f7edf7eac60be3e8fcfe14;
                    8'd217: wgt_wdata = 128'hbf09f7fffaebf60b0519f8140c334b14;
                    8'd218: wgt_wdata = 128'h02293005af142d091c28f9ee0f00f51f;
                    8'd219: wgt_wdata = 128'hd9eb0519f3f90000dafb2213d12607f4;
                    8'd220: wgt_wdata = 128'he7180606ed18faf7f80ef6020112170a;
                    8'd221: wgt_wdata = 128'hfe1311eff0fafde0cf14f4ebfc0510f7;
                    8'd222: wgt_wdata = 128'h02021000e60afa03f50105f3f505eb1b;
                    8'd223: wgt_wdata = 128'h1615fc26e9fcece9ce03f5c11bee18e6;
                    8'd224: wgt_wdata = 128'h0816f2e5f1fd03dd05d6fef202320a14;
                    8'd225: wgt_wdata = 128'h18f8ffffe9f9eaf80ff236ec1c2ee001;
                    8'd226: wgt_wdata = 128'h0d12f1f49f06061e0316eaf907fbf7eb;
                    8'd227: wgt_wdata = 128'h1bdedffafd230e04211c06ff1e0e16e9;
                    8'd228: wgt_wdata = 128'hf6a10debe51510ff39de290103e2dcde;
                    8'd229: wgt_wdata = 128'h1cf2090f2a121402d701ffda20e118ea;
                    8'd230: wgt_wdata = 128'h04e8f20ecbf2e4f4ee0719fe0c160ffa;
                    8'd231: wgt_wdata = 128'h0cf7fef00307efff17eafcf220ec180a;
                    8'd232: wgt_wdata = 128'hf2f407eb0e16fa0e0e112be429eeeffb;
                    8'd233: wgt_wdata = 128'hf5eacf04053ce6f4ab06f35e1df521c1;
                    8'd234: wgt_wdata = 128'hf211180f39ede716f91edc0fe4ede2f4;
                    8'd235: wgt_wdata = 128'h07f3010de9ffd7a9c30100000e040013;
                    8'd236: wgt_wdata = 128'hdc49b7f509043203401ce3cafff80e21;
                    8'd237: wgt_wdata = 128'h090bf81606e1ffffe515fa250d0f19f6;
                    8'd238: wgt_wdata = 128'h1dd4f32601dee8171018fef412fdf6f4;
                    8'd239: wgt_wdata = 128'h0a13181219050b1ce912e2e5012a42d7;
                    8'd240: wgt_wdata = 128'h0f1210cec42bfafd4407e1d40c0f22f8;
                    8'd241: wgt_wdata = 128'h0713f600c50816fe1b0cfc090b0702e6;
                    8'd242: wgt_wdata = 128'h03021e03f63de6fe232420131f100adf;
                    8'd243: wgt_wdata = 128'h01f8f7042fd2fb14a31d01d3ebfa1e2b;
                    8'd244: wgt_wdata = 128'he20803cef42a07faedfd19eb05e11deb;
                    8'd245: wgt_wdata = 128'hef00e2f45af8f21eed0c04fedb1be7df;
                    8'd246: wgt_wdata = 128'he6ecfa0aeae603fecc08ebe31905dcef;
                    8'd247: wgt_wdata = 128'h1d110bfffd0203f8edf4ff01eaf024f4;
                    8'd248: wgt_wdata = 128'h05e40a0b14e708051304eb000603d0f5;
                    8'd249: wgt_wdata = 128'h04fee3fee7fe0e0919e80cfe0e15f200;
                    8'd250: wgt_wdata = 128'he9f517f7ef0dff12200515220bfdf8fc;
                    8'd251: wgt_wdata = 128'h0325f60c31f5010de5fe1219f80022f4;
                    8'd252: wgt_wdata = 128'hef2ef2fd0f070bfab64f00e0fff1e41d;
                    8'd253: wgt_wdata = 128'h0228331ecee3141fbbd41df116f6df18;
                    8'd254: wgt_wdata = 128'hf309effcf4f4ed0101effc10d7dc13f9;
                    8'd255: wgt_wdata = 128'hc32411e381f313eff71895fb1ff3121f;
                    default: wgt_wdata = 128'd0;
                endcase
                for (i = 0; i < NUM_PE; i = i + 1) begin
                    golden_acc[i] = golden_acc[i] + $signed(t6_x[k]) * $signed(wgt_wdata[i*8 +: 8]);
                end
                @(posedge clk);
            end
            @(negedge clk);
            act_we = 1'b0; wgt_we = 1'b0;
            // 启动单分块计算并在 S_QUANT 阶段随 u_dut.q_lane 实时切换逐通道 (scale_m, shift)
            deq_idx  = 0;
            op_mode  = 2'd0;
            k_len    = 9'd256;
            out_base = 8'd80;
            acc_keep = 1'b0;
            scale_m  = t6_m[0];
            shift    = t6_sh[0];
            start    = 1'b1;
            tile_cyc = 0;
            @(posedge clk);
            while (!done) begin
                @(negedge clk);
                start = 1'b0;
                if (u_dut.q_en) begin
                    scale_m = t6_m[u_dut.q_lane];
                    shift   = t6_sh[u_dut.q_lane];
                end
                @(posedge clk);
                tile_cyc = tile_cyc + 1;
            end
            @(negedge clk);
            start = 1'b0;
            // 逐通道按真实 (M_i, S_i) 黄金公式校验 16b 反量化输出与 8b 缓存回读
            if (deq_idx !== NUM_PE) begin
                $display("FAIL Test6: deq_idx=%0d", deq_idx);
                case_err = case_err + 1;
            end
            for (i = 0; i < NUM_PE; i = i + 1) begin
                @(negedge clk);
                out_re    = 1'b1;
                out_raddr = 8'd80 + i[ADDR_W-1:0];
                @(posedge clk);
                #1;
                t6_prod    = $signed(golden_acc[i]) * $signed(t6_m[i]);
                t6_shifted = t6_prod >>> t6_sh[i];
                if (t6_shifted > 48'sd32767)       t6_exp_deq = 16'sd32767;
                else if (t6_shifted < -48'sd32768) t6_exp_deq = -16'sd32768;
                else                               t6_exp_deq = t6_shifted[15:0];
                if (t6_shifted > 48'sd127)         t6_exp_q = 8'sd127;
                else if (t6_shifted < -48'sd127)   t6_exp_q = -8'sd127;
                else                               t6_exp_q = t6_shifted[7:0];
                if (out_rdata !== t6_exp_q || deq_cap[i] !== t6_exp_deq) begin
                    $display("FAIL Test6 lane %0d: q=%0d(exp %0d) deq=%0d(exp %0d)", i, out_rdata, t6_exp_q, deq_cap[i], t6_exp_deq);
                    case_err = case_err + 1;
                end
            end
            @(negedge clk);
            out_re = 1'b0;
            err_cnt = err_cnt + case_err;
            $display("TEST6 RealLayer_PerChanMS(L0_qkv,K=256): tiles=1, cycles=%0d, errors=%0d", tile_cyc, case_err);
        end

        if (err_cnt == 0)
            $display("ALL 6 BEHAVIORAL TESTS PASSED!");
        else
            $display("TOTAL ERRORS = %0d", err_cnt);
        $finish;
    end
endmodule
