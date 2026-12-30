// One output-stationary processing element. The accumulator persists across
// reduction tiles; software must bound total |dot| to fit signed INT32.
module dot_pe (
    input  logic clk,
    input  logic rst_n,
    input  logic clear,
    input  logic enable,
    input  logic signed [7:0] vec,
    input  logic signed [7:0] mat,
    output logic signed [31:0] accumulator
);
    logic signed [15:0] product;
    assign product = vec * mat;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            accumulator <= '0;
        else if (clear)
            accumulator <= '0;
        else if (enable)
            accumulator <= accumulator + {{16{product[15]}}, product};
    end
endmodule
