"""
Data processing functionality for SynthKit
"""

import logging
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

from .template import Template
from .anonymizers import Anonymizer
from .pattern_matcher import PatternMatcher
from .result import GenerationResult

logger = logging.getLogger(__name__)

# Canonical list of supported synthesis methods — shared by template validation
SYNTHESIS_METHODS = {
    'gaussian': 'Gaussian Copula - Fast, works well for continuous data with correlations',
    'copula': 'Alias for Gaussian Copula',
    'ctgan': 'Conditional Tabular GAN - Deep learning model, good for mixed data types',
    'gan': 'Alias for CTGAN',
    'copulagan': 'Copula GAN - Hybrid of copula and GAN approaches',
    'tvae': 'Tabular Variational AutoEncoder - Good for high-dimensional data',
    'vae': 'Alias for TVAE',
}


class DataProcessor:
    """Main data processing class for SynthKit"""

    def __init__(self, seed: Optional[int] = None):
        """Initialize data processor"""
        self.seed = seed
        self.anonymizer = Anonymizer(seed=seed)
        self.rng = np.random.default_rng(seed)

    def process_data(self, df: pd.DataFrame, template: Template) -> GenerationResult:
        """Process data according to template specifications.

        New pipeline preserves inter-column correlations by feeding ALL
        remaining columns to the synthesizer together, then post-processing
        anonymized columns with Faker output.
        """
        # Expand template with default actions for undefined columns
        full_actions = self._get_full_actions(df, template)

        # Categorize columns
        drop_cols: List[str] = []
        anonymize_cols: Dict[str, str] = {}  # col -> anonymize type
        synthesize_cols: List[str] = []
        keep_cols: List[str] = []

        for col, action in full_actions.items():
            if col not in df.columns:
                continue
            if action == "drop":
                drop_cols.append(col)
            elif action.startswith("anonymize:"):
                anonymize_cols[col] = action.split(":", 1)[1]
            elif action == "synthesize" or action.startswith("synthesize:"):
                synthesize_cols.append(col)
            else:
                keep_cols.append(col)

        # Step 1: Drop columns
        remaining_cols = [c for c in df.columns if c not in drop_cols]
        working_df = df[remaining_cols].copy() if remaining_cols else pd.DataFrame()

        if working_df.empty:
            return GenerationResult(
                data=working_df,
                actions_applied=full_actions,
                rows_generated=0,
                synthesis_method=template.synthesis_method,
                columns_dropped=drop_cols,
                columns_anonymized=list(anonymize_cols.keys()),
                columns_synthesized=synthesize_cols,
                fallback_used=False,
            )

        fallback_used = False

        # Step 2: Synthesis path vs. sampling path
        if synthesize_cols:
            # Feed ALL remaining columns to SDV together → preserves correlations
            result_df, fallback_used = self._synthesize_full(
                working_df, template.synthesis_method, template.target_rows
            )
        else:
            # No synthesis needed — sample rows
            result_df = self._sample_df(working_df, template.target_rows)

        # Step 3: Post-process anonymized columns with Faker output
        self._anonymize_in_place(result_df, anonymize_cols)

        return GenerationResult(
            data=result_df,
            actions_applied=full_actions,
            rows_generated=len(result_df),
            synthesis_method=template.synthesis_method,
            columns_dropped=drop_cols,
            columns_anonymized=list(anonymize_cols.keys()),
            columns_synthesized=synthesize_cols,
            fallback_used=fallback_used,
        )

    def _get_full_actions(self, df: pd.DataFrame, template: Template) -> Dict[str, str]:
        """Get complete actions dict including default actions for undefined columns"""
        # First, expand any wildcard patterns
        expanded_actions = PatternMatcher.expand_patterns(df.columns.tolist(), template.actions)

        # Warn on unmatched non-pattern template keys
        for key in template.actions:
            if not PatternMatcher._is_pattern(key) and key not in df.columns:
                logger.warning(
                    "Template column '%s' not found in DataFrame columns", key
                )

        # Add default action for columns not explicitly defined
        for col in df.columns:
            if col not in expanded_actions:
                expanded_actions[col] = template.default_action

        return expanded_actions

    def _sample_df(self, df: pd.DataFrame, target_rows: int) -> pd.DataFrame:
        """Sample rows from DataFrame, with or without replacement as needed."""
        random_state = int(self.rng.integers(0, 2**31))
        replace = len(df) < target_rows
        return df.sample(
            n=target_rows, replace=replace, random_state=random_state
        ).reset_index(drop=True)

    def _anonymize_in_place(self, df: pd.DataFrame, anonymize_cols: Dict[str, str]) -> None:
        """Apply anonymization to specified columns in-place."""
        for col, anon_type in anonymize_cols.items():
            if col in df.columns:
                try:
                    df[col] = self.anonymizer.anonymize_column(df[col], anon_type)
                except ValueError as e:
                    logger.warning("Could not anonymize column '%s': %s", col, e)

    def _synthesize_full(
        self, df: pd.DataFrame, method: str, target_rows: int
    ) -> Tuple[pd.DataFrame, bool]:
        """Synthesize entire DataFrame preserving inter-column correlations.

        Returns:
            Tuple of (synthetic DataFrame, whether fallback was used)
        """
        try:
            from sdv.metadata import SingleTableMetadata

            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(df)

            synthesizer = self._get_synthesizer(method.lower(), metadata)
            synthesizer.fit(df)
            synthetic_data = synthesizer.sample(num_rows=target_rows)
            return synthetic_data, False

        except (RuntimeError, ValueError, TypeError) as e:
            logger.warning("Synthesis failed, falling back to sampling: %s", e)
            return self._sample_df(df, target_rows), True

    def _get_synthesizer(self, method: str, metadata: Any):
        """Get appropriate synthesizer based on method"""
        from sdv.single_table import (
            GaussianCopulaSynthesizer,
            CTGANSynthesizer,
            CopulaGANSynthesizer,
            TVAESynthesizer,
        )

        synthesizers = {
            'gaussian': GaussianCopulaSynthesizer,
            'copula': GaussianCopulaSynthesizer,
            'ctgan': CTGANSynthesizer,
            'gan': CTGANSynthesizer,
            'copulagan': CopulaGANSynthesizer,
            'tvae': TVAESynthesizer,
            'vae': TVAESynthesizer,
        }

        synthesizer_class = synthesizers.get(method, GaussianCopulaSynthesizer)
        return synthesizer_class(metadata)

    @staticmethod
    def get_supported_synthesis_methods() -> Dict[str, str]:
        """Return dictionary of supported synthesis methods and their descriptions"""
        return dict(SYNTHESIS_METHODS)
