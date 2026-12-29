// Task 2C: INT8 x INT8 32-bit tiled self-attention matrix-multiply unit.
// Supports score GEMM Q*K^T and weighted-value GEMM P*V.
// This does NOT implement softmax, score scaling, DeltaNet, or whole Qwen inference.
module qwen35_attention_pe (
    input wire clk, input wire rst_n, input wire clear, input wire enable,
    input wire signed [7:0] lhs, input wire signed [7:0] rhs,
    output reg signed [31:0] sum
);
    wire signed [15:0] product = $signed(lhs) * $signed(rhs);
    wire signed [31:0] product_ext = {{16{product[15]}},product};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) sum <= 32'sd0;
        else if (clear) sum <= 32'sd0;
        else if (enable) sum <= sum + product_ext;
    end
endmodule

module qwen35_attention_matmul #(
    parameter integer MAX_SEQ=8,
    parameter integer MAX_DIM=16,
    parameter integer LANES=4
)(
    input wire clk, input wire rst_n,
    input wire start,
    input wire mode_pv,                // 0: Q*K^T, 1: P*V
    input wire [7:0] seq_len,          // number of query/key/value tokens
    input wire [7:0] head_dim,
    input wire q_we,input wire [15:0] q_addr,input wire [7:0] q_data,
    input wire k_we,input wire [15:0] k_addr,input wire [7:0] k_data,
    input wire p_we,input wire [15:0] p_addr,input wire [7:0] p_data,
    input wire v_we,input wire [15:0] v_addr,input wire [7:0] v_data,
    input wire [15:0] result_addr,
    output wire signed [31:0] result_data,
    output reg busy,output reg done,
    output reg [31:0] active_cycles,output reg [31:0] mac_count
);
    // Reg-file style on-chip buffers for functional verification;
    // physical SRAM mapping and bandwidth constraints are future work.
    reg [7:0] q_buffer [0:MAX_SEQ*MAX_DIM-1];
    reg [7:0] k_buffer [0:MAX_SEQ*MAX_DIM-1];
    reg [7:0] p_buffer [0:MAX_SEQ*MAX_SEQ-1];
    reg [7:0] v_buffer [0:MAX_SEQ*MAX_DIM-1];
    reg signed [31:0] result_buffer [0:MAX_SEQ*MAX_DIM-1];
    assign result_data = result_buffer[result_addr];

    always @(posedge clk) begin
        if (!busy) begin
            if (q_we) q_buffer[q_addr] <= q_data;
            if (k_we) k_buffer[k_addr] <= k_data;
            if (p_we) p_buffer[p_addr] <= p_data;
            if (v_we) v_buffer[v_addr] <= v_data;
        end
    end

    localparam [1:0] IDLE=2'd0, RUN=2'd1, STORE=2'd2;
    reg [1:0] state;
    reg mode_latched;
    reg [7:0] n_latched,d_latched;
    reg [7:0] row_idx,col_base,inner_idx;
    wire [7:0] out_cols = mode_latched ? d_latched : n_latched;
    wire [7:0] inner_len = mode_latched ? n_latched : d_latched;
    wire do_mac = (state==RUN);
    wire clear_pe = (state==STORE) || (state==IDLE && start && !busy);
    wire [LANES*32-1:0] packed_sums;

    genvar lane;
    generate for(lane=0;lane<LANES;lane=lane+1) begin: LANE
        wire [15:0] col = col_base + lane;
        wire [15:0] q_index = row_idx * d_latched + inner_idx;
        wire [15:0] k_index = col * d_latched + inner_idx;
        wire [15:0] p_index = row_idx * n_latched + inner_idx;
        wire [15:0] v_index = inner_idx * d_latched + col;
        wire signed [7:0] lhs = mode_latched ? $signed(p_buffer[p_index]) : $signed(q_buffer[q_index]);
        wire signed [7:0] rhs = mode_latched ? $signed(v_buffer[v_index]) : $signed(k_buffer[k_index]);
        wire signed [31:0] lane_sum;
        qwen35_attention_pe pe(
            .clk(clk),.rst_n(rst_n),.clear(clear_pe),.enable(do_mac),
            .lhs(lhs),.rhs(rhs),.sum(lane_sum)
        );
        assign packed_sums[lane*32 +: 32] = lane_sum;
    end endgenerate

    integer j;
    always @(posedge clk) begin
        if(state==STORE) begin
            for(j=0;j<LANES;j=j+1) begin
                if(col_base+j < out_cols)
                    result_buffer[row_idx*out_cols + col_base+j] <= packed_sums[j*32 +: 32];
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE; busy<=0; done<=0; mode_latched<=0;
            n_latched<=0; d_latched<=0;
            row_idx<=0;col_base<=0;inner_idx<=0;
            active_cycles<=0;mac_count<=0;
        end else begin
            case(state)
              IDLE: if(start && !busy && seq_len>0 && head_dim>0 &&
                  seq_len<=MAX_SEQ && head_dim<=MAX_DIM &&
                  ((mode_pv ? head_dim : seq_len) % LANES == 0)) begin
                  mode_latched<=mode_pv; n_latched<=seq_len;d_latched<=head_dim;
                  row_idx<=0;col_base<=0;inner_idx<=0;
                  active_cycles<=0;mac_count<=0;
                  busy<=1;done<=0;state<=RUN;
              end
              RUN: begin
                  active_cycles<=active_cycles+1;
                  mac_count<=mac_count+LANES;
                  if(inner_idx==inner_len-1) state<=STORE;
                  else inner_idx<=inner_idx+1;
              end
              STORE: begin
                  active_cycles<=active_cycles+1;
                  inner_idx<=0;
                  if(col_base+LANES>=out_cols) begin
                      col_base<=0;
                      if(row_idx==n_latched-1) begin
                          state<=IDLE;busy<=0;done<=1;
                      end else begin
                          row_idx<=row_idx+1;state<=RUN;
                      end
                  end else begin
                      col_base<=col_base+LANES;state<=RUN;
                  end
              end
              default: state<=IDLE;
            endcase
        end
    end
endmodule
