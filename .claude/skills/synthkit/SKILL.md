---
name: synthkit
description: NPI-aware synthetic data workflow. Use when the user asks to synthesize a dataset or create safe/fake test data, asks which columns are sensitive/NPI or should be synthesized, wants a SynthKit template recommended, or wants dataset metadata from the internal catalog. Suggests per-column actions AND a synthesis method (from catalog NPI metadata or best-guess heuristics), confirms the plan with the user, then generates the data and verifies quality.
---

# SynthKit — NPI-Aware Synthetic Data

The full workflow is: **metadata → suggest → confirm → generate → report**.
The user may want only part of it — stop at the step that answers their ask:

- "What's in dataset X / which columns are NPI?" → stop after step 1
- "Which columns should I synthesize?" / "recommend a template" → stop after step 3
- "Synthesize this data" / "make a safe copy" → run all steps
- User already has a template → skip to step 4

## Configuration

The internal metadata API is resolved in this order:

1. `--api-url` CLI flag / `api_url=` Python argument
2. `SYNTHKIT_API_URL` environment variable (token via `SYNTHKIT_API_TOKEN`)
3. **Offline placeholder catalog** — used automatically when neither is set,
   with sample datasets `customers` and `transactions`

Never hardcode tokens; pass them via `SYNTHKIT_API_TOKEN`.

Dependencies: `pip install -e .` from the repo root (generation needs `sdv`).

## Step 1 — Extract NPI metadata

```bash
synthkit list-datasets              # what's in the catalog
synthkit metadata <dataset_id>      # per-column NPI classification
synthkit metadata <dataset_id> --json
```

| Classification | Meaning | Typical action |
|---|---|---|
| `direct_identifier` | Uniquely identifies a person (SSN, email, name) | anonymize, or drop if no fake type |
| `quasi_identifier` | Identifying in combination (zip, birth date) | anonymize or synthesize |
| `sensitive` | Confidential values (balance, income, score) | synthesize |
| `non_npi` | Safe to expose | keep |
| `unknown` | No classification | heuristics decide |

## Step 2 — Suggest fields + method

If the dataset has a catalog entry, pass its id — metadata-driven
suggestions beat best-guess heuristics:

```bash
synthkit suggest data.csv --dataset-id <id> --json   # metadata-driven
synthkit suggest data.csv --json                     # heuristics only
```

Suggestion priority: catalog NPI metadata (high confidence) → column-name
patterns like `ssn`/`email`/`*name*`/`salary`/`dob` (medium) →
dtype/cardinality heuristics (low): numeric/datetime → synthesize,
~unique strings → identifier, low-cardinality categoricals → keep.

The synthesis **method** is also recommended from the data shape:
`gaussian` for mostly-numeric or small data, `ctgan` for categorical-heavy
data with 5000+ rows, `tvae` for 50+ synthesized columns with 5000+ rows.
Override with `--synthesis-method`.

## Step 3 — Present the plan and confirm (REQUIRED before generating)

Show the user a readable summary:

- Table of columns: suggested action, reason, confidence
- Recommended synthesis method and why
- Call out **low-confidence** (dtype-heuristic) rows explicitly — these are
  best guesses that deserve a human eye

Ask the user to confirm or adjust (use AskUserQuestion when available:
"Proceed as suggested" / "Adjust some columns"). Apply changes by
re-running `synthkit suggest` with overrides or editing the saved
`template.yaml` (actions: `drop`, `keep`, `synthesize`, `anonymize:<type>`).
Do NOT generate until the user has confirmed.

```bash
synthkit suggest data.csv --dataset-id <id> -o template.yaml
```

## Step 4 — Generate

```bash
synthkit generate data.csv template.yaml -o synthetic.csv --seed 42
```

Or in one Python session (no intermediate file):

```python
from synthkit import SynthKit

sk = SynthKit(seed=42)
plan = sk.suggest_template("data.csv", dataset_id="<id>")     # steps 1-2
print(plan.summary_frame().to_string(index=False))            # step 3
print("Method:", plan.synthesis_method, "—", plan.method_reason)
# ... after the user confirms the plan ...
result = sk.generate("data.csv", plan.template, "synthetic.csv")  # step 4
```

## Step 5 — Report

Tell the user: rows generated, columns dropped/anonymized/synthesized,
method used, and whether a fallback kicked in (`result.fallback_used` —
if true, SDV failed and a simpler statistical fallback ran; say so, since
quality may be lower). For quality:

```python
report = result.quality_report(original_df)
print(report["per_column"])                  # mean/std/mean_diff_pct
print(report["overall"]["correlation_mae"])  # lower is better
```

## Safety rules

- Direct identifiers are never synthesized or kept — only anonymized or
  dropped. Don't override this even if asked casually; confirm explicitly.
- When unsure between `keep` and `synthesize` for a sensitive-looking
  column, prefer `synthesize`.
- Never write synthetic output over the original data file.
- Always set `--seed` for reproducibility in tests and demos.
