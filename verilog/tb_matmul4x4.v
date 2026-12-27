`timescale 1ns/1ps
// Testbench: 100 random matrix pairs plus the all-255 worst case.
module tb_matmul4x4;
    reg          clk = 0, reset = 1, start = 0;
    reg  [127:0] a, b;
    wire [287:0] c;
    wire         done;

    integer test, i, j, k, expected, cycles, errors = 0;

    matmul4x4 dut (.clk(clk), .reset(reset), .start(start), .a(a), .b(b), .c(c), .done(done));

    always #5 clk = ~clk;

    initial begin
        repeat (2) @(negedge clk);
        reset = 0;

        for (test = 0; test < 101; test = test + 1) begin
            for (i = 0; i < 16; i = i + 1) begin
                a[i * 8 +: 8] = (test == 100) ? 8'd255 : $random;
                b[i * 8 +: 8] = (test == 100) ? 8'd255 : $random;
            end

            @(negedge clk) start = 1;
            @(negedge clk) start = 0;
            cycles = 0;
            while (!done && cycles < 100) begin
                @(negedge clk);
                cycles = cycles + 1;
            end
            if (cycles != 16) begin
                $display("test %0d: finished in %0d cycles, expected 16", test, cycles);
                errors = errors + 1;
            end

            for (i = 0; i < 4; i = i + 1)
                for (j = 0; j < 4; j = j + 1) begin
                    expected = 0;
                    for (k = 0; k < 4; k = k + 1)
                        expected = expected + a[(i * 4 + k) * 8 +: 8] * b[(k * 4 + j) * 8 +: 8];
                    if (c[(i * 4 + j) * 18 +: 18] !== expected[17:0]) begin
                        $display("test %0d: c[%0d][%0d] = %0d, expected %0d",
                                 test, i, j, c[(i * 4 + j) * 18 +: 18], expected);
                        errors = errors + 1;
                    end
                end
        end

        if (errors == 0) $display("PASS: 101 tests, 16 cycles each");
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
