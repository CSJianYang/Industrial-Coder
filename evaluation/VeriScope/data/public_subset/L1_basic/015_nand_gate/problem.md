# NAND Gate

**Level**: 1 (Basic Combinational Logic)
**Category**: basic_gates

## Problem Description

Implement a 2-input NAND gate

## Module Interface

```verilog
module nand_gate(
    input a, input b,
    output y
);
```

## Specifications

**Inputs:**
- `a` (1-bit): Input signal
- `b` (1-bit): Input signal

**Outputs:**
- `y` (1-bit): Output signal

## Examples

See testbench for comprehensive test cases.

## Notes

- This is a purely combinational circuit
- No clock or reset signals needed
- Output should be valid after propagation delay
