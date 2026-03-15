"""
Data I/O functionality for SynthKit
"""

import pandas as pd


class DataIO:
    """Handles loading and saving data in various formats"""

    @staticmethod
    def load_data(source: str) -> pd.DataFrame:
        """Load data from various sources"""
        if source.endswith('.csv'):
            return pd.read_csv(source)
        elif source.endswith('.json'):
            return pd.read_json(source)
        elif source.endswith(('.xlsx', '.xls')):
            return pd.read_excel(source)
        elif source.endswith('.parquet'):
            return pd.read_parquet(source)
        else:
            raise ValueError(f"Unsupported file format: {source}")

    @staticmethod
    def save_data(df: pd.DataFrame, output_path: str) -> None:
        """Save data to various formats"""
        if output_path.endswith('.csv'):
            df.to_csv(output_path, index=False)
        elif output_path.endswith('.json'):
            df.to_json(output_path, orient='records', indent=2)
        elif output_path.endswith(('.xlsx', '.xls')):
            df.to_excel(output_path, index=False)
        elif output_path.endswith('.parquet'):
            df.to_parquet(output_path, index=False)
        else:
            raise ValueError(f"Unsupported output format: {output_path}")
