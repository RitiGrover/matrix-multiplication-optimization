// 4x4 matrix multiplier for unsigned 8-bit inputs.
// Four multiply-accumulate units work side by side, one per column of the
// result, so one row of c is produced every 4 clock cycles (16 in total).
//
// Matrices are passed as flat vectors, element (i, j) at position i*4 + j.
module matmul4x4 (
    input  wire         clk,
    input  wire         reset,      // synchronous, active high
    input  wire         start,      // pulse for one cycle; keep a and b stable until done
    input  wire [127:0] a,          // 16 elements x 8 bits
    input  wire [127:0] b,
    output reg  [287:0] c,          // 16 elements x 18 bits (4 * 255 * 255 fits)
    output reg          done
);
    reg       busy;
    reg [1:0] row, k;
    reg [17:0] acc [0:3];

    wire [7:0] a_now = a[(row * 4 + k) * 8 +: 8];

    integer col;
    always @(posedge clk) begin
        if (reset) begin
            busy <= 1'b0;
            done <= 1'b0;
        end else if (start && !busy) begin
            busy <= 1'b1;
            done <= 1'b0;
            row  <= 2'd0;
            k    <= 2'd0;
            for (col = 0; col < 4; col = col + 1)
                acc[col] <= 18'd0;
        end else if (busy) begin
            for (col = 0; col < 4; col = col + 1) begin
                if (k == 2'd3) begin
                    c[(row * 4 + col) * 18 +: 18] <= acc[col] + a_now * b[(k * 4 + col) * 8 +: 8];
                    acc[col] <= 18'd0;
                end else begin
                    acc[col] <= acc[col] + a_now * b[(k * 4 + col) * 8 +: 8];
                end
            end
            k <= k + 2'd1;
            if (k == 2'd3) begin
                row <= row + 2'd1;
                if (row == 2'd3) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule
