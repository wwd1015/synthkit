"""
GenerationResult - structured output from synthetic data generation
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class GenerationResult:
    """Structured result from synthetic data generation"""
    data: pd.DataFrame
    actions_applied: Dict[str, str]
    rows_generated: int
    synthesis_method: str
    columns_dropped: List[str] = field(default_factory=list)
    columns_anonymized: List[str] = field(default_factory=list)
    columns_synthesized: List[str] = field(default_factory=list)
    fallback_used: bool = False

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key: Any) -> Any:
        return self.data[key]

    def __iter__(self) -> Iterator:
        return iter(self.data)

    @property
    def columns(self) -> pd.Index:
        return self.data.columns

    @property
    def shape(self) -> Tuple[int, int]:
        return self.data.shape

    def quality_report(self, original: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate a statistical quality report comparing synthetic data to original.

        Args:
            original: The original DataFrame to compare against

        Returns:
            Dictionary with per-column and overall quality metrics
        """
        report: Dict[str, Any] = {
            'per_column': {},
            'overall': {}
        }

        numeric_cols = [
            col for col in self.data.columns
            if col in original.columns
            and pd.api.types.is_numeric_dtype(self.data[col])
            and pd.api.types.is_numeric_dtype(original[col])
        ]

        for col in numeric_cols:
            orig_mean = original[col].mean()
            synth_mean = self.data[col].mean()
            orig_std = original[col].std()
            synth_std = self.data[col].std()

            mean_diff_pct = (
                abs(synth_mean - orig_mean) / abs(orig_mean) * 100
                if orig_mean != 0 else 0.0
            )

            report['per_column'][col] = {
                'original_mean': orig_mean,
                'synthetic_mean': synth_mean,
                'original_std': orig_std,
                'synthetic_std': synth_std,
                'mean_diff_pct': mean_diff_pct,
            }

        # Overall: correlation matrix difference
        if len(numeric_cols) >= 2:
            orig_corr = original[numeric_cols].corr()
            synth_corr = self.data[numeric_cols].corr()
            corr_diff = (orig_corr - synth_corr).abs()
            report['overall']['correlation_mae'] = float(
                corr_diff.values[np.triu_indices_from(corr_diff.values, k=1)].mean()
            )
        else:
            report['overall']['correlation_mae'] = None

        report['overall']['num_numeric_columns'] = len(numeric_cols)
        report['overall']['rows_original'] = len(original)
        report['overall']['rows_synthetic'] = len(self.data)

        return report
