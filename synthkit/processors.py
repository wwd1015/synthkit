"""
Data processing functionality for SynthKit
"""

import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from .template import Template
from .anonymizers import Anonymizer
from .pattern_matcher import PatternMatcher
from sdv.single_table import (
    GaussianCopulaSynthesizer, 
    CTGANSynthesizer,
    CopulaGANSynthesizer,
    TVAESynthesizer
)
from sdv.metadata import SingleTableMetadata
import numpy as np


class DataProcessor:
    """Main data processing class for SynthKit"""
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize data processor"""
        self.seed = seed
        self.anonymizer = Anonymizer(seed=seed)
        if seed is not None:
            np.random.seed(seed)
    
    def process_data(self, df: pd.DataFrame, template: Template) -> pd.DataFrame:
        """Process data according to template specifications"""
        result_df = df.copy()
        
        # Expand template with default actions for undefined columns
        full_actions = self._get_full_actions(df, template)
        
        # Step 1: Drop columns
        result_df = self._drop_columns(result_df, full_actions)
        
        # Step 2: Anonymize columns
        result_df = self._anonymize_columns(result_df, full_actions)
        
        # Step 3: Synthesize data
        result_df = self._synthesize_data(result_df, template, full_actions)
        
        return result_df
    
    def _get_full_actions(self, df: pd.DataFrame, template: Template) -> Dict[str, str]:
        """Get complete actions dict including default actions for undefined columns"""
        # First, expand any wildcard patterns
        expanded_actions = PatternMatcher.expand_patterns(df.columns.tolist(), template.actions)
        
        # Add default action for columns not explicitly defined
        for col in df.columns:
            if col not in expanded_actions:
                expanded_actions[col] = template.default_action
        
        return expanded_actions
    
    def _drop_columns(self, df: pd.DataFrame, actions: Dict[str, str]) -> pd.DataFrame:
        """Drop columns marked for dropping"""
        columns_to_drop = [col for col, action in actions.items() 
                          if action == "drop" and col in df.columns]
        return df.drop(columns=columns_to_drop)
    
    def _anonymize_columns(self, df: pd.DataFrame, actions: Dict[str, str]) -> pd.DataFrame:
        """Anonymize columns marked for anonymization"""
        result_df = df.copy()
        
        for col, action in actions.items():
            if action.startswith("anonymize:") and col in result_df.columns:
                anonymization_type = action.split(":", 1)[1]
                try:
                    result_df[col] = self.anonymizer.anonymize_column(
                        result_df[col], anonymization_type
                    )
                except ValueError as e:
                    print(f"Warning: Could not anonymize column '{col}': {e}")
        
        return result_df
    
    def _synthesize_data(self, df: pd.DataFrame, template: Template, actions: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """Generate synthetic data using SDV"""
        target_rows = template.target_rows
        
        # Use provided actions or fall back to template actions
        if actions is None:
            actions = template.actions
        
        # Identify columns for synthesis
        synth_cols = []
        synth_methods = {}
        
        for col, action in actions.items():
            if action.startswith("synthesize:") and col in df.columns:
                method = action.split(":", 1)[1]
                synth_cols.append(col)
                synth_methods[col] = method
        
        if not synth_cols:
            # No synthesis needed, just sample existing data
            if len(df) >= target_rows:
                return df.sample(n=target_rows, replace=False, random_state=self.seed).reset_index(drop=True)
            else:
                return df.sample(n=target_rows, replace=True, random_state=self.seed).reset_index(drop=True)
        
        # Prepare data for synthesis
        non_synth_cols = [col for col in df.columns if col not in synth_cols]
        
        # Generate synthetic data for synthesis columns
        synth_data = self._generate_synthetic_columns(df[synth_cols], synth_methods, target_rows)
        
        # Handle non-synthesis columns
        if non_synth_cols:
            if len(df) >= target_rows:
                base_data = df[non_synth_cols].sample(n=target_rows, replace=False, random_state=self.seed)
            else:
                base_data = df[non_synth_cols].sample(n=target_rows, replace=True, random_state=self.seed)
            base_data = base_data.reset_index(drop=True)
            
            # Combine synthetic and base data
            result = pd.concat([base_data, synth_data.reset_index(drop=True)], axis=1)
        else:
            result = synth_data
        
        return result
    
    def _generate_synthetic_columns(self, df: pd.DataFrame, methods: Dict[str, str], target_rows: int) -> pd.DataFrame:
        """Generate synthetic data for specified columns"""
        if df.empty:
            return pd.DataFrame()
        
        # Determine the synthesis method to use
        # For simplicity, use the first method found, but could be enhanced to handle mixed methods
        primary_method = list(methods.values())[0] if methods else "gaussian"
        
        try:
            # Create metadata
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(df)
            
            # Choose synthesizer based on method
            synthesizer = self._get_synthesizer(primary_method.lower(), metadata)
            
            # Fit and sample
            synthesizer.fit(df)
            synthetic_data = synthesizer.sample(num_rows=target_rows)
            
            return synthetic_data
            
        except Exception as e:
            print(f"Warning: Synthesis failed, falling back to sampling: {e}")
            # Fallback to simple sampling
            if len(df) >= target_rows:
                return df.sample(n=target_rows, replace=False, random_state=self.seed).reset_index(drop=True)
            else:
                return df.sample(n=target_rows, replace=True, random_state=self.seed).reset_index(drop=True)
    
    def _get_synthesizer(self, method: str, metadata: SingleTableMetadata):
        """Get appropriate synthesizer based on method"""
        synthesizers = {
            'gaussian': GaussianCopulaSynthesizer,
            'copula': GaussianCopulaSynthesizer,
            'ctgan': CTGANSynthesizer,
            'gan': CTGANSynthesizer,
            'copulagan': CopulaGANSynthesizer,
            'tvae': TVAESynthesizer,
            'vae': TVAESynthesizer
        }
        
        synthesizer_class = synthesizers.get(method, GaussianCopulaSynthesizer)
        return synthesizer_class(metadata)
    
    def get_supported_synthesis_methods(self) -> Dict[str, str]:
        """Return dictionary of supported synthesis methods and their descriptions"""
        return {
            'gaussian': 'Gaussian Copula - Fast, works well for continuous data with correlations',
            'copula': 'Alias for Gaussian Copula',
            'ctgan': 'Conditional Tabular GAN - Deep learning model, good for mixed data types',
            'gan': 'Alias for CTGAN',
            'copulagan': 'Copula GAN - Hybrid of copula and GAN approaches',
            'tvae': 'Tabular Variational AutoEncoder - Good for high-dimensional data',
            'vae': 'Alias for TVAE'
        }
    
    def load_data(self, source: str) -> pd.DataFrame:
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
    
    def save_data(self, df: pd.DataFrame, output_path: str) -> None:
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