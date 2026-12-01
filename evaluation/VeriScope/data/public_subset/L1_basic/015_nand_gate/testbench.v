`timescale 1ns/1ps

module tb_nand_gate;
    reg a;
    reg b;
    wire y;

    // Instantiate the module under test
    nand_gate uut (

        .a(a),
        .b(b),
        .y(y)
    );

    integer pass_count = 0;
    integer fail_count = 0;

    initial begin
        $display("Testing nand_gate...");

        // Test 1
        a = 1'b0; b = 1'b0; #10;
        if ((y === 1'b1)) begin
            pass_count = pass_count + 1;
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 1");
        end
        // Test 2
        a = 1'b1; b = 1'b0; #10;
        if ((y === 1'b1)) begin
            pass_count = pass_count + 1;
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 2");
        end
        // Test 3
        a = 1'b0; b = 1'b1; #10;
        if ((y === 1'b1)) begin
            pass_count = pass_count + 1;
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 3");
        end
        // Test 4
        a = 1'b1; b = 1'b1; #10;
        if ((y === 1'b0)) begin
            pass_count = pass_count + 1;
        end else begin
            fail_count = fail_count + 1;
            $display("[FAIL] Test 4");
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
