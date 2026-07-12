---
name: suggest-synthesis-columns
description: Automatically suggest which columns of a dataset should be synthesized, anonymized, kept, or dropped — and which synthesis method to use — based on NPI metadata from the internal catalog API plus name/dtype heuristics, producing a ready-to-use SynthKit template. Use when the user asks which columns to synthesize, wants a template recommended, or wants to prepare data for safe sharing. For the full suggest-confirm-generate flow, use the auto-synthesize skill instead.
---

# Suggest Columns for Synthesis

Recommend a per-column action (`synthesize`, `anonymize:<type>`, `keep`,
`drop`) plus a synthesis method for a dataset, and emit a validated
SynthKit template.

## How suggestions are made (priority order)

1. **Catalog NPI metadata** (high confidence) — when a `--dataset-id` is
   given, each column's classification from the internal API decides:
   direct identifiers → anonymize (or drop), quasi-identifiers →
   anonymize/synthesize, sensitive → synthesize, non-NPI → keep.
2. **Column-name patterns** (medium confidence) — `ssn`, `email`, `phone`,
   `*name*`, `salary`, `balance`, `credit_score`, `dob`, etc.
3. **Dtype/cardinality heuristics** (low confidence) — numeric/datetime →
   synthesize; ~unique string columns → treat as identifiers; low-cardinality
   categoricals → keep.

The synthesis **method** is also recommended from the data shape: `gaussian`
for mostly-numeric or small data, `ctgan` for categorical-heavy data with
5000+ rows, `tvae` for 50+ synthesized columns with 5000+ rows. Override
with `--synthesis-method` / `synthesis_method=`.

## Steps

1. If the dataset exists in the catalog, note its `dataset_id`
   (`synthkit list-datasets`); metadata-driven suggestions are more reliable
   than heuristics.

2. Run the suggester and write the template:

   ```bash
   synthkit suggest data.csv --dataset-id customers -o template.yaml
   # heuristics only (no catalog entry):
   synthkit suggest data.csv -o template.yaml
   # machine-readable:
   synthkit suggest data.csv --dataset-id customers --json
   ```

3. Or from Python:

   ```python
   from synthkit import SynthKit

   sk = SynthKit()
   result = sk.suggest_template(
       "data.csv",
       dataset_id="customers",       # optional
       target_rows=1000,
       output_path="template.yaml",
   )
   print(result.summary_frame().to_string(index=False))
   print("Synthesize:", result.columns_to_synthesize)
   print("Anonymize:", result.columns_to_anonymize)
   print("Method:", result.synthesis_method, "—", result.method_reason)
   ```

4. **Show the user the suggestion table with reasons and confidence before
   generating data.** Low-confidence (dtype-based) suggestions deserve a
   human check; ask the user to confirm or adjust them in the template.

5. Then generate with the `generate-synthetic-data` skill.

## Safety rules

- Never suggest `keep` or `synthesize` for a column classified as a direct
  identifier — synthesizers can leak rare identifier values.
- When unsure between `keep` and `synthesize` for a sensitive-looking
  column, prefer `synthesize`.
