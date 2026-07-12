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
from .advisor import SynthesisAdvisor, SuggestionResult
from .metadata import DatasetMetadata
from .metadata_client import MetadataClient, get_metadata_client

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

    def fetch_metadata(
        self,
        dataset_id: str,
        client: Optional[MetadataClient] = None,
        api_url: Optional[str] = None,
        api_token: Optional[str] = None,
    ) -> DatasetMetadata:
        """
        Fetch dataset metadata (including NPI classification) from the
        internal catalog API

        Args:
            dataset_id: Catalog identifier of the dataset
            client: Pre-configured MetadataClient (overrides api_url/api_token)
            api_url: Base URL of the internal metadata API; falls back to the
                SYNTHKIT_API_URL environment variable, then to the offline
                placeholder catalog
            api_token: Bearer token for the API; falls back to SYNTHKIT_API_TOKEN

        Returns:
            DatasetMetadata with per-column NPI classification
        """
        client = client or get_metadata_client(api_url=api_url, api_token=api_token)
        return client.get_dataset_metadata(dataset_id)

    def suggest_template(
        self,
        data_source: Union[str, pd.DataFrame],
        dataset_id: Optional[str] = None,
        metadata: Optional[DatasetMetadata] = None,
        client: Optional[MetadataClient] = None,
        api_url: Optional[str] = None,
        api_token: Optional[str] = None,
        target_rows: int = 1000,
        synthesis_method: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> SuggestionResult:
        """
        Suggest per-column actions (which columns to synthesize, anonymize,
        keep, or drop), recommend a synthesis method, and build a
        ready-to-use template

        NPI classification from the internal catalog API takes priority;
        columns without catalog metadata fall back to column-name patterns
        and dtype/cardinality heuristics. When synthesis_method is None the
        method is recommended automatically from the data shape (row count,
        column count, categorical share).

        Args:
            data_source: Path to data file or pandas DataFrame
            dataset_id: Optional catalog dataset id to fetch NPI metadata for
            metadata: Pre-fetched DatasetMetadata (overrides dataset_id)
            client: Pre-configured MetadataClient
            api_url: Base URL of the internal metadata API (or SYNTHKIT_API_URL)
            api_token: Bearer token for the API (or SYNTHKIT_API_TOKEN)
            target_rows: Number of synthetic rows the template should target
            synthesis_method: Synthesis method for the template; None (the
                default) auto-recommends one based on the data shape
            output_path: Optional path to save the suggested template YAML

        Returns:
            SuggestionResult with the template, per-column suggestions,
            the recommended method (with reason), and the metadata used
        """
        df = self._resolve_data(data_source)

        if metadata is None and dataset_id is not None:
            metadata = self.fetch_metadata(
                dataset_id, client=client, api_url=api_url, api_token=api_token
            )

        advisor = SynthesisAdvisor()
        suggestions = advisor.suggest(df, metadata=metadata)

        if synthesis_method is None:
            synthesis_method, method_reason = advisor.recommend_method(
                df, suggestions
            )
        else:
            method_reason = "Explicitly requested"

        template = advisor.build_template(
            suggestions,
            target_rows=target_rows,
            synthesis_method=synthesis_method,
        )

        if output_path:
            TemplateParser.to_file(template, output_path)
            logger.info("Suggested template saved to: %s", output_path)

        return SuggestionResult(
            template=template,
            suggestions=suggestions,
            metadata=metadata,
            method_reason=method_reason,
        )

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
