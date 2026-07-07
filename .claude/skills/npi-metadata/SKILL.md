---
name: npi-metadata
description: Fetch dataset and column-level NPI (Nonpublic Personal Information) metadata from the internal catalog API. Use when the user asks what data a dataset contains, which columns are sensitive/NPI, or before suggesting a synthesis template. Works offline via a placeholder catalog when no API is configured.
---

# NPI Metadata Lookup

Fetch column-level NPI classification for a dataset from the internal
metadata catalog API.

## Configuration

The API endpoint is resolved in this order:

1. `--api-url` CLI flag / `api_url=` Python argument
2. `SYNTHKIT_API_URL` environment variable (token via `SYNTHKIT_API_TOKEN`)
3. **Offline placeholder catalog** — used automatically when neither is set,
   with sample datasets `customers` and `transactions`

Never hardcode tokens; pass them via `SYNTHKIT_API_TOKEN`.

## Steps

1. Discover available datasets:

   ```bash
   synthkit list-datasets
   ```

2. Fetch metadata for a dataset (human-readable or JSON):

   ```bash
   synthkit metadata <dataset_id>
   synthkit metadata <dataset_id> --json
   ```

3. Or from Python:

   ```python
   from synthkit import SynthKit

   sk = SynthKit()
   meta = sk.fetch_metadata("customers")  # api_url="https://..." to override
   for col in meta.columns:
       print(col.name, col.npi_classification.value, col.npi_type)
   ```

## Interpreting NPI classifications

| Classification | Meaning | Typical action |
|---|---|---|
| `direct_identifier` | Uniquely identifies a person (SSN, email, name) | anonymize, or drop if no fake type |
| `quasi_identifier` | Identifying in combination (zip, birth date) | anonymize or synthesize |
| `sensitive` | Confidential values (balance, income, score) | synthesize |
| `non_npi` | Safe to expose | keep |
| `unknown` | No classification | fall back to heuristics |

## Next step

To turn this metadata into concrete per-column recommendations and a
template, use the `suggest-synthesis-columns` skill.
