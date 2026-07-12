---
name: auto-synthesize
description: End-to-end guided synthetic data generation. Use when the user asks to "synthesize this dataset", "make a safe copy of this data", or "create synthetic data" without providing a template. Suggests which columns to synthesize/anonymize AND which synthesis method to use (from NPI metadata or best-guess heuristics), asks the user to confirm, then generates the synthetic data directly.
---

# Auto-Synthesize (suggest → confirm → generate)

The primary conversational workflow. The user points at a dataset; you
recommend everything (fields + method), get their confirmation, and produce
the synthetic data.

## Step 1 — Suggest (fields + method)

Check the catalog first (`synthkit list-datasets`); if the dataset has an
entry, pass its id so suggestions come from real NPI metadata instead of
best-guess heuristics:

```bash
synthkit suggest data.csv --dataset-id <id> --json   # metadata-driven
synthkit suggest data.csv --json                     # best guess (no catalog entry)
```

The JSON contains the recommended `synthesis_method` with `method_reason`,
plus per-column `action`, `npi_classification`, `reason`, and `confidence`.

## Step 2 — Present and confirm (REQUIRED — never skip)

Show the user a readable summary before generating anything:

- A table of columns: suggested action, why, and confidence
- The recommended synthesis method and why
- Call out any **low-confidence** (dtype-heuristic) rows explicitly —
  these are best guesses that deserve a human eye

Then ask the user to confirm or adjust (use AskUserQuestion when available:
options like "Proceed as suggested" / "Adjust some columns"). Apply any
changes they request:

```bash
# Regenerate the template with overrides, e.g. a different method
synthkit suggest data.csv --dataset-id <id> --synthesis-method ctgan -o template.yaml
```

or edit the saved `template.yaml` directly (actions: `drop`, `keep`,
`synthesize`, `anonymize:<type>`).

Do NOT generate until the user has confirmed the plan.

## Step 3 — Generate directly

```bash
synthkit suggest data.csv --dataset-id <id> -o template.yaml   # if not saved yet
synthkit generate data.csv template.yaml -o synthetic.csv --seed 42
```

Or in one Python session (no intermediate file):

```python
from synthkit import SynthKit

sk = SynthKit(seed=42)
plan = sk.suggest_template("data.csv", dataset_id="<id>")   # step 1
# ... user confirmed plan.summary_frame() and plan.synthesis_method ...
result = sk.generate("data.csv", plan.template, "synthetic.csv")  # step 3
```

## Step 4 — Report

Tell the user: rows generated, columns dropped/anonymized/synthesized,
method used, whether a fallback kicked in, and (if asked) the quality
report (`result.quality_report(original)` — correlation MAE, per-column
stats).

## Safety rules

- Direct identifiers are never synthesized or kept — only anonymized or
  dropped. Don't override this even if asked casually; confirm explicitly.
- Never overwrite the original data file.
- Always set `--seed` for reproducibility.
