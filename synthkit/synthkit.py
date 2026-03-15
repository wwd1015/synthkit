"""
Main SynthKit class for orchestrating synthetic data generation
"""

import logging
from pathlib import Path
from typing import Union, Optional, List, Dict

import pandas as pd

from .template import Template, TemplateParser
from .processors import DataProcessor
from .io import DataIO
from .result import GenerationResult

logger = logging.getLogger(__name__)


class SynthKit:
    """Main class for SynthKit synthetic data generation"""

    def __init__(self, seed: Optional[int] = None):
        """Initialize SynthKit with optional random seed"""
        self.seed = seed
        self.processor = DataProcessor(seed=seed)

    @staticmethod
    def _resolve_data(data_source: Union[str, pd.DataFrame]) -> pd.DataFrame:
        """Load data from file path or return DataFrame directly."""
        if isinstance(data_source, str):
            return DataIO.load_data(data_source)
        return data_source

    def generate(
        self,
        data_source: Union[str, pd.DataFrame],
        template: Union[str, dict, Template],
        output_path: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate synthetic data based on template

        Args:
            data_source: Path to data file or pandas DataFrame
            template: Path to template file, template dict, or Template object
            output_path: Optional path to save output

        Returns:
            GenerationResult with synthetic data and metadata
        """
        df = self._resolve_data(data_source)

        # Parse template
        if isinstance(template, str):
            template_obj = TemplateParser.from_file(template)
        elif isinstance(template, dict):
            template_obj = TemplateParser.from_dict(template)
        else:
            template_obj = template

        # Process data
        result = self.processor.process_data(df, template_obj)

        # Save if output path provided
        if output_path:
            DataIO.save_data(result.data, output_path)
            logger.info("Synthetic data saved to: %s", output_path)

        return result

    def create_template(
        self,
        data_source: Union[str, pd.DataFrame],
        target_rows: int = 1000,
        default_action: str = "keep",
        output_path: Optional[str] = None,
    ) -> Template:
        """
        Create a basic template from data source

        Args:
            data_source: Path to data file or pandas DataFrame
            target_rows: Number of synthetic rows to generate
            default_action: Default action for columns ('keep', 'drop', etc.)
            output_path: Optional path to save template

        Returns:
            Generated template
        """
        df = self._resolve_data(data_source)

        # Create template with explicit actions for all columns
        template = Template(
            target_rows=target_rows,
            actions={col: default_action for col in df.columns},
            default_action=default_action,
        )

        # Save if output path provided
        if output_path:
            TemplateParser.to_file(template, output_path)
            logger.info("Template saved to: %s", output_path)

        return template

    def get_column_info(self, data_source: Union[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Get information about columns in the data source

        Returns:
            DataFrame with column information
        """
        df = self._resolve_data(data_source)

        info_data = []
        for col in df.columns:
            info_data.append({
                'column': col,
                'dtype': str(df[col].dtype),
                'non_null_count': df[col].count(),
                'null_count': df[col].isnull().sum(),
                'unique_values': df[col].nunique(),
                'sample_values': ', '.join(str(v) for v in df[col].dropna().head(3).tolist())
            })

        return pd.DataFrame(info_data)
