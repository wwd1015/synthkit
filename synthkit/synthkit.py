"""
Main SynthKit class for orchestrating synthetic data generation
"""

import pandas as pd
from pathlib import Path
from typing import Union, Optional, List, Dict
from .template import Template, TemplateParser
from .processors import DataProcessor


class SynthKit:
    """Main class for SynthKit synthetic data generation"""
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize SynthKit with optional random seed"""
        self.seed = seed
        self.processor = DataProcessor(seed=seed)
    
    def generate(self, 
                 data_source: Union[str, pd.DataFrame],
                 template: Union[str, dict, Template],
                 output_path: Optional[str] = None) -> pd.DataFrame:
        """
        Generate synthetic data based on template
        
        Args:
            data_source: Path to data file or pandas DataFrame
            template: Path to template file, template dict, or Template object
            output_path: Optional path to save output
            
        Returns:
            Generated synthetic data as DataFrame
        """
        # Load data
        if isinstance(data_source, str):
            df = self.processor.load_data(data_source)
        else:
            df = data_source.copy()
        
        # Parse template
        if isinstance(template, str):
            template_obj = TemplateParser.from_file(template)
        elif isinstance(template, dict):
            template_obj = TemplateParser.from_dict(template)
        else:
            template_obj = template
        
        # Process data
        synthetic_data = self.processor.process_data(df, template_obj)
        
        # Save if output path provided
        if output_path:
            self.processor.save_data(synthetic_data, output_path)
            print(f"Synthetic data saved to: {output_path}")
        
        return synthetic_data
    
    def create_template(self, 
                       data_source: Union[str, pd.DataFrame],
                       target_rows: int = 1000,
                       default_action: str = "keep",
                       output_path: Optional[str] = None) -> Template:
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
        # Load data to inspect columns
        if isinstance(data_source, str):
            df = self.processor.load_data(data_source)
        else:
            df = data_source.copy()
        
        # Create minimal template - let user define specific actions
        template = Template(
            target_rows=target_rows, 
            actions={},  # Empty - let patterns and default_action handle columns
            default_action=default_action
        )
        
        # Save if output path provided
        if output_path:
            TemplateParser.to_file(template, output_path)
            print(f"Template saved to: {output_path}")
        
        return template
    
    def get_column_info(self, data_source: Union[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Get information about columns in the data source
        
        Returns:
            DataFrame with column information
        """
        # Load data
        if isinstance(data_source, str):
            df = self.processor.load_data(data_source)
        else:
            df = data_source.copy()
        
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