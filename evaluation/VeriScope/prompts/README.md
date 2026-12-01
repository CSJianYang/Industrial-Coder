# Prompt Templates

This directory documents the prompt families used in the paper. Exact provider
request wrappers differ by API, but the task payload and scoring rubrics follow
the templates below.

## Generation Prompt

```text
You are a hardware design assistant. Implement the requested Verilog module.

Requirements:
- Return synthesizable Verilog only.
- Use the module name and port interface exactly as specified.
- Do not include explanations, Markdown fences, or testbench code.
- Produce a single first-pass RTL draft; no tool calls or repair loop are used.

Task:
{problem_md}
```

## RTL-Level Judge Rubric

The RTL judge receives the task brief and a submitted RTL draft. It scores six
dimensions on a 1--10 ordinal scale:

| Dimension | Weight | Evidence |
|---|---:|---|
| Correctness | 35% | logic implements the specification |
| Synthesizability | 20% | no unsupported constructs or obvious synthesis failures |
| Best practices | 20% | idiomatic HDL style and clock/reset hygiene |
| Efficiency | 5% | simple resource-conscious implementation |
| Readability | 5% | naming, formatting, and structural clarity |
| Architecture | 15% | appropriate decomposition for the task scale |

## Artifact-Level Judge Rubric

The artifact judge receives the task brief, RTL draft, simulation waveform
summary, and Yosys schematic evidence. It scores four dimensions on a 1--10
ordinal scale:

| Dimension | Weight | Evidence |
|---|---:|---|
| Functionality | 40% | observed behavior satisfies the task |
| Architecture | 30% | circuit structure matches intended design |
| Waveform analysis | 20% | timing and stimulus coverage look coherent |
| Circuit structure | 10% | schematic has no obvious missing or spurious logic |

The paper reports deterministic temperature-0 judging. Closed provider-specific
system messages and authentication settings are not part of the public
release.
