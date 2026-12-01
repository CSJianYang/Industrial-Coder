# Dataset Layout Notes

This file should explain how the public dataset release is organized and how the code repository expects to read it.

## Expected task bundle

Each problem bundle should contain:

- `problem.md`
- `config.yaml`
- `testbench.v`

The default public release excludes `reference.v`.

## Expected directory structure

```text
data/
├── L1_basic/
├── L2_sequential/
├── L3_module/
├── L4_system/
└── L5_ultimate/
```

The directory split is the source organization. The paper uses a separate
evaluated-tier assignment after final grading: `L1=233`, `L2=134`, `L3=106`,
`L4=92`, and `L5=3`. The companion dataset includes `evaluated_tiers.csv` with
one row per bundle, mapping `bundle_relpath` to the paper tier.

## Public-release default

Public evaluation only needs the task brief, interface metadata, and testbench. Reference RTL remains a benchmark-side validation anchor and is excluded from the default public dataset release.

## Metadata contract

The dataset root should include `dataset_manifest.csv`, `evaluated_tiers.csv`,
and `croissant.json`.
The manifest has one row per bundle. The Croissant file should declare the
manifest as the `problem_bundles` `RecordSet`, declare `evaluated_tiers.csv` as
the paper-tier mapping `RecordSet`, list the bundle files as `FileSet`
resources, and include the minimal NeurIPS E&D RAI/provenance fields.
