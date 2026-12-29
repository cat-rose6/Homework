// Task 2I: synthesizable, single-request, ready/valid memory-mapped host port.
// This wrapper is for the Task 2F GEMV/QKT/PV demonstration cores.
// A single 8-bit input write or one 32-bit output read is accepted per clock.
// Read data are registered and valid on the cycle following request acceptance.
// No AXI/DRAM model, no burst protocol, no softmax or DeltaNet computations.
module qwen35_shared_io_top #(
    parameter integer K_MAX=16, N_OUT=8, N_INPUTS=2,
    MAX_SEQ=8, MAX_DIM=16, LANES=4
)(
    input  wire clk, rst_n,
    input  wire cmd_valid,
    input  wire [1:0] cmd_op,
    input  wire [11:0] k_length,
    input  wire weight_is_int4,
    input  wire [7:0] seq_len, head_dim,
    input  wire [15:0] requant_multiplier_q16, dequant_scale_q8,
    // Shared host port: destination 0=A, 1=W, 2=Q, 3=K, 4=P, 5=V.
    // Read destinations 6=raw, 7=requant, 8=dequant, 9=clip.
    input  wire bus_valid, bus_write,
    input  wire [3:0] bus_target,
    input  wire [15:0] bus_addr,
    input  wire [7:0] bus_wdata,
    output wire bus_ready,
    output reg bus_error,
    output reg bus_rvalid,
    output reg [31:0] bus_rdata,
    output wire busy, done, cmd_error,
    output wire [1:0] last_op,
    output wire [31:0] active_cycles, mac_count,
    output reg [31:0] accepted_writes, accepted_reads
);
    // Only the selected payload memory receives a write pulse.
    // The memories and datapath are the verified Task 2F RTL modules.
    wire valid_write_target =
        ((bus_target == 4'd0) && (bus_addr < N_INPUTS*K_MAX)) ||
        ((bus_target == 4'd1) && (bus_addr < N_OUT*K_MAX)) ||
        ((bus_target == 4'd2) && (bus_addr < MAX_SEQ*MAX_DIM)) ||
        ((bus_target == 4'd3) && (bus_addr < MAX_SEQ*MAX_DIM)) ||
        ((bus_target == 4'd4) && (bus_addr < MAX_SEQ*MAX_SEQ)) ||
        ((bus_target == 4'd5) && (bus_addr < MAX_SEQ*MAX_DIM));
    wire output_addr_ok = (last_op == 2'd0) ? (bus_addr < N_INPUTS*N_OUT) :
                          (last_op == 2'd1) ? (bus_addr < MAX_SEQ*MAX_SEQ) :
                                              (bus_addr < MAX_SEQ*MAX_DIM);
    wire valid_read_target = (bus_target >= 4'd6 && bus_target <= 4'd9) && output_addr_ok;
    assign bus_ready = !busy;
    wire accepted_write = bus_valid && bus_ready && bus_write && valid_write_target && !cmd_valid;
    wire accepted_read  = bus_valid && bus_ready && !bus_write && valid_read_target && !cmd_valid;

    wire signed [31:0] result_data, result_dequantized_q8;
    wire signed [7:0] result_quantized;
    wire result_clipped;
    qwen35_unified_top_quant #(.K_MAX(K_MAX),.N_OUT(N_OUT),.N_INPUTS(N_INPUTS),
        .MAX_SEQ(MAX_SEQ),.MAX_DIM(MAX_DIM),.LANES(LANES)) core (
        .clk(clk),.rst_n(rst_n),.cmd_valid(cmd_valid),.cmd_op(cmd_op),
        .k_length(k_length),.weight_is_int4(weight_is_int4),
        .seq_len(seq_len),.head_dim(head_dim),
        .act_we(accepted_write && bus_target==4'd0),
        .act_addr(bus_addr),.act_data(bus_wdata),
        .weight_we(accepted_write && bus_target==4'd1),
        .weight_addr(bus_addr),.weight_data(bus_wdata),
        .q_we(accepted_write && bus_target==4'd2),
        .q_addr(bus_addr),.q_data(bus_wdata),
        .k_we(accepted_write && bus_target==4'd3),
        .k_addr(bus_addr),.k_data(bus_wdata),
        .p_we(accepted_write && bus_target==4'd4),
        .p_addr(bus_addr),.p_data(bus_wdata),
        .v_we(accepted_write && bus_target==4'd5),
        .v_addr(bus_addr),.v_data(bus_wdata),
        .result_addr(bus_addr),
        .requant_multiplier_q16(requant_multiplier_q16),
        .dequant_scale_q8(dequant_scale_q8),
        .result_data(result_data),.result_quantized(result_quantized),
        .result_dequantized_q8(result_dequantized_q8),
        .result_clipped(result_clipped),
        .busy(busy),.done(done),.cmd_error(cmd_error),
        .last_op(last_op),.active_cycles(active_cycles),.mac_count(mac_count)
    );
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bus_error<=1'b0;bus_rvalid<=1'b0;bus_rdata<=32'd0;
            accepted_writes<=0;accepted_reads<=0;
        end else begin
            bus_error<=1'b0;
            bus_rvalid<=1'b0;
            if (bus_valid && bus_ready) begin
                if (cmd_valid || (bus_write && !valid_write_target) ||
                    (!bus_write && !valid_read_target)) begin
                    bus_error<=1'b1;
                end else if (accepted_write) begin
                    accepted_writes<=accepted_writes+32'd1;
                end else if (accepted_read) begin
                    accepted_reads<=accepted_reads+32'd1;
                    bus_rvalid<=1'b1;
                    case (bus_target)
                        4'd6: bus_rdata<=result_data;
                        4'd7: bus_rdata<={{24{result_quantized[7]}},result_quantized};
                        4'd8: bus_rdata<=result_dequantized_q8;
                        4'd9: bus_rdata<={31'd0,result_clipped};
                        default: bus_rdata<=32'd0;
                    endcase
                end
            end
        end
    end
endmodule
