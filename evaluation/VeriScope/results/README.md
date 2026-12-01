# Released Result Tables

This directory contains aggregate tables used for paper-level reproducibility.

- `main_results.csv`: full-benchmark aggregate scores for the 26 public models
  plus the two calibration baselines.
- `per_level_results.csv`: per-tier aggregate compilation, simulation,
  functional, judge, quality, and combined scores.
- `smoke_test.json`: output from the repository smoke test over
  `data/public_subset`.

Closed-model raw generations and provider logs are not redistributed in this
public repository. The CSV files are sufficient to verify the paper tables
and figures against the reported aggregate values.
