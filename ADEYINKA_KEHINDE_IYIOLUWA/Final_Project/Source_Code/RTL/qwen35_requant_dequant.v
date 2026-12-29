// Task 2E: signed fixed-point output requantizer and dequantizer.
// This is an independently tested arithmetic component, not yet integrated
// into full-model Qwen inference.
// accumulator: signed integer MAC result.
// multiplier_q16: unsigned Q0.16 gain (0 .. 65535 / 65536).
// Quantize by half-away-from-zero rounding of accumulator * gain.
// Symmetric range: W4 [-7,7], W8 [-127,127] (no -8/-128 codes).
// dequant_scale_q8: unsigned fixed-point step with 8 fractional bits.
// dequantized_q8: signed Q*.8 reconstructed value, 32-bit wide.
module qwen35_requant_dequant (
  input wire signed [31:0] accumulator,
  input wire [15:0] multiplier_q16,
  input wire mode_int4,
  input wire [15:0] dequant_scale_q8,
  output reg signed [7:0] quantized,
  output wire signed [31:0] dequantized_q8,
  output reg clipped
);
  wire signed [48:0] product = $signed(accumulator) *
                                $signed({1'b0, multiplier_q16});
  wire signed [48:0] abs_product = (product < 0) ? -product : product;
  wire signed [48:0] rounded_mag = (abs_product + 49'sd32768) >>> 16;
  wire signed [48:0] scaled = (product < 0) ? -rounded_mag : rounded_mag;
  always @* begin
    clipped = 1'b0;
    if (mode_int4) begin
      if (scaled > 49'sd7) begin
        quantized = 8'sd7; clipped = 1'b1;
      end else if (scaled < -49'sd7) begin
        quantized = -8'sd7; clipped = 1'b1;
      end else begin
        quantized = scaled[7:0];
      end
    end else begin
      if (scaled > 49'sd127) begin
        quantized = 8'sd127; clipped = 1'b1;
      end else if (scaled < -49'sd127) begin
        quantized = -8'sd127; clipped = 1'b1;
      end else begin
        quantized = scaled[7:0];
      end
    end
  end
  assign dequantized_q8 = $signed(quantized) *
                          $signed({1'b0, dequant_scale_q8});
endmodule
