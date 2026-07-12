"""
Example: NPI-aware automatic template suggestion

Demonstrates the agentic workflow:
1. Connect to the internal metadata catalog API (placeholder here)
2. Extract column-level NPI metadata for a dataset
3. Automatically suggest which columns to synthesize/anonymize/keep/drop
4. Build a ready-to-use template

Point at a real internal API by setting:
    export SYNTHKIT_API_URL=https://metadata.internal.example/v1
    export SYNTHKIT_API_TOKEN=<token>
Without those, the offline placeholder catalog is used.
"""

import pandas as pd

from synthkit import SynthKit, get_metadata_client


def main():
    sk = SynthKit(seed=42)

    # --- 1. Discover datasets in the catalog -----------------------------
    client = get_metadata_client()  # placeholder unless SYNTHKIT_API_URL set
    print("Datasets in catalog:")
    for entry in client.list_datasets():
        print(f"  - {entry['dataset_id']}: {entry.get('name', '')}")

    # --- 2. Extract NPI metadata ------------------------------------------
    meta = sk.fetch_metadata("customers", client=client)
    print(f"\nNPI metadata for '{meta.dataset_id}':")
    for col in meta.columns:
        print(f"  - {col.name}: {col.npi_classification.value}"
              + (f" ({col.npi_type})" if col.npi_type else ""))

    # --- 3. Suggest per-column actions for a local extract ----------------
    df = pd.DataFrame({
        "customer_id": ["C001", "C002", "C003"],
        "full_name": ["John Doe", "Jane Smith", "Bob Lee"],
        "ssn": ["111-22-3333", "444-55-6666", "777-88-9999"],
        "email": ["john@x.com", "jane@x.com", "bob@x.com"],
        "account_balance": [1000.50, 2500.00, 300.25],
        "annual_income": [50000, 60000, 55000],
        "account_type": ["checking", "savings", "checking"],
        "loyalty_tier": ["gold", "silver", "gold"],  # not in catalog
    })

    result = sk.suggest_template(
        df,
        dataset_id="customers",
        client=client,
        target_rows=1000,
        output_path="suggested_template.yaml",
    )

    print("\nSuggested column actions:")
    print(result.summary_frame().to_string(index=False))

    print(f"\nColumns to synthesize: {result.columns_to_synthesize}")
    print(f"Columns to anonymize:  {result.columns_to_anonymize}")
    print(f"Recommended method:    {result.synthesis_method} "
          f"({result.method_reason})")
    print("Template written to suggested_template.yaml")

    # --- 4. Generate synthetic data with the suggested template -----------
    # (requires the sdv package)
    # generated = sk.generate(df, result.template)
    # print(generated.data.head())


if __name__ == "__main__":
    main()
