# Problem 001: AND Gate

## Description

Implement a 2-input AND gate.

## Module Interface

```verilog
module and_gate(
    input a,
    input b,
    output y
);
    // Your code here
endmodule
```

## Specification

- Inputs: `a`, `b` (1-bit each)
- Output: `y` (1-bit)
- Function: `y = a & b`

## Truth Table

| a | b | y |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 0 |
| 1 | 0 | 0 |
| 1 | 1 | 1 |

## Example

```verilog
module and_gate(
    input a,
    input b,
    output y
);
    assign y = a & b;
endmodule
```

## Scoring

- Functional correctness: 100%
