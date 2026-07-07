---
name: generate-synthetic-data
description: Generate privacy-safe synthetic data from a source dataset using a SynthKit template, then verify quality. Use when the user asks to synthesize a dataset, create fake/test data resembling real data, or run the end-to-end SynthKit pipeline.
---

# Generate Synthetic Data

Run the SynthKit pipeline: template → generation → quality check.

## Prerequisites

- A template. If none exists, first run the `suggest-synthesis-columns`
  skill (NPI-aware, recommended) or scaffold one with
  `synthkit create-template data.csv -o template.yaml`.
- Dependencies installed: `pip install -e .` from the repo root
  (synthesis needs the `sdv` package).

## Steps

1. Inspect the input so you can sanity-check the output later:

   ```bash
   synthkit info data.csv
   ```

2. Generate:

   ```bash
   synthkit generate data.csv template.yaml -o synthetic.csv --seed 42
   ```

   Or from Python (gives structured results):

   ```python
   from synthkit import SynthKit

   sk = SynthKit(seed=42)
   result = sk.generate("data.csv", "template.yaml", "synthetic.csv")
   print(result.columns_dropped, result.columns_anonymized,
         result.columns_synthesized, result.synthesis_method,
         result.fallback_used)
   ```

3. Check quality against the original:

   ```python
   import pandas as pd
   original = pd.read_csv("data.csv")
   report = result.quality_report(original)
   print(report["per_column"])                     # mean/std/mean_diff_pct
   print(report["overall"]["correlation_mae"])     # lower is better
   ```

4. Report to the user: row count, which columns were dropped, anonymized,
   and synthesized, whether a fallback was used, and the correlation MAE.

## Notes

- `--seed` makes runs reproducible — always set it for tests and demos.
- Synthesis methods: `gaussian` (fast default), `ctgan`, `tvae`,
  `copulagan`. Set once at template level via `synthesis_method`.
- If `result.fallback_used` is true, SDV failed and a simpler statistical
  fallback ran — tell the user, since quality may be lower.
- Never write synthetic output over the original data file.
