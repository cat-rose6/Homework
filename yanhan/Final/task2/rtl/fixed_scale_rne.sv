// Multiply by an unsigned scale numerator, divide by 2^shift, round to
// nearest (ties to even), then saturate. The caller defines the binary point
// of the output, e.g. Q16.16 when dequantizing an integer dot product.
module fixed_scale_rne #(
    parameter integer OUT_WIDTH = 32,
    parameter bit SYMMETRIC = 1'b0
) (
    input  logic signed [31:0] value,
    input  logic        [23:0] multiplier,
    input  logic         [5:0] shift,
    output logic signed [OUT_WIDTH-1:0] scaled
);
    localparam logic [63:0] POS_LIMIT = (64'd1 << (OUT_WIDTH-1)) - 1'b1;
    localparam logic [63:0] NEG_LIMIT = SYMMETRIC ? POS_LIMIT : POS_LIMIT + 1'b1;

    logic signed [56:0] product;
    logic [56:0] magnitude;
    logic [63:0] unit, remainder, quotient, rounded;
    logic increment;

    always_comb begin
        product = value * $signed({1'b0, multiplier});
        magnitude = product[56] ? $unsigned(-product) : $unsigned(product);
        // shift is 0..63. A 64-bit unit handles even shifts wider than the
        // product, without an out-of-range variable bit select.
        unit = 64'd1 << shift;
        quotient = {7'b0, magnitude} >> shift;
        remainder = {7'b0, magnitude} & (unit - 1'b1);
        increment = (shift != 0) && ((remainder > (unit >> 1)) ||
                    ((remainder == (unit >> 1)) && quotient[0]));
        rounded = quotient + increment;
        if (product[56]) begin
            if (rounded >= NEG_LIMIT)
                scaled = -$signed(NEG_LIMIT[OUT_WIDTH-1:0]);
            else
                scaled = -$signed(rounded[OUT_WIDTH-1:0]);
        end else if (rounded >= POS_LIMIT) begin
            scaled = $signed(POS_LIMIT[OUT_WIDTH-1:0]);
        end else begin
            scaled = $signed(rounded[OUT_WIDTH-1:0]);
        end
    end
endmodule
