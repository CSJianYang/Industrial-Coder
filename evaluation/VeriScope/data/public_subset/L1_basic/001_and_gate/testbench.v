`timescale 1ns/1ps

module tb_and_gate;
    reg a, b;
    wire y;

    // Instantiate the module under test
    and_gate uut (
        .a(a),
        .b(b),
        .y(y)
    );

    integer pass_count = 0;
    integer fail_count = 0;

    initial begin
        $display("Testing AND gate...");

        // Test case 1: 0 & 0 = 0
        a = 0; b = 0; #10;
        if (y === 1'b0) begin
            pass_count = pass_count + 1;
            $display("[PASS] Test 1: %b & %b = %b", a, b, y);
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 1: %b & %b = %b (expected 0)", a, b, y);
        end

        // Test case 2: 0 & 1 = 0
        a = 0; b = 1; #10;
        if (y === 1'b0) begin
            pass_count = pass_count + 1;
            $display("[PASS] Test 2: %b & %b = %b", a, b, y);
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 2: %b & %b = %b (expected 0)", a, b, y);
        end

        // Test case 3: 1 & 0 = 0
        a = 1; b = 0; #10;
        if (y === 1'b0) begin
            pass_count = pass_count + 1;
            $display("[PASS] Test 3: %b & %b = %b", a, b, y);
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 3: %b & %b = %b (expected 0)", a, b, y);
        end

        // Test case 4: 1 & 1 = 1
        a = 1; b = 1; #10;
        if (y === 1'b1) begin
            pass_count = pass_count + 1;
            $display("[PASS] Test 4: %b & %b = %b", a, b, y);
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 4: %b & %b = %b (expected 1)", a, b, y);
        end

        // Summary
        $display("");
        $display("=================================");
        $display("PASS: %0d", pass_count);
        $display("FAIL: %0d", fail_count);

        if (fail_count == 0) begin
            $display("TEST PASSED");
        end else begin
            $display("TEST FAILED");
        end
        $display("=================================");

        $finish;
    end
endmodule
