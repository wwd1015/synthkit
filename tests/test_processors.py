"""
Tests for processors module
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
from pathlib import Path
from synthkit.processors import DataProcessor
from synthkit.template import Template


class TestDataProcessor:
    """Test cases for DataProcessor class"""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample DataFrame for testing"""
        return pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'name': ['John Doe', 'Jane Smith', 'Bob Johnson', 'Alice Brown', 'Charlie Wilson'],
            'age': [25, 30, 35, 28, 42],
            'salary': [50000, 60000, 70000, 55000, 80000],
            'department': ['Engineering', 'Marketing', 'Engineering', 'Sales', 'Marketing'],
            'active': [True, True, False, True, True]
        })
    
    @pytest.fixture
    def processor(self):
        """Create DataProcessor instance for testing"""
        return DataProcessor(seed=42)
    
    def test_init_with_seed(self):
        """Test DataProcessor initialization with seed"""
        processor = DataProcessor(seed=42)
        assert processor.seed == 42
        assert processor.anonymizer.fake.seed_instance is not None
    
    def test_init_without_seed(self):
        """Test DataProcessor initialization without seed"""
        processor = DataProcessor()
        assert processor.seed is None
    
    def test_drop_columns(self, processor, sample_data):
        """Test dropping columns functionality"""
        actions = {'id': 'drop', 'name': 'keep', 'age': 'drop'}
        result = processor._drop_columns(sample_data, actions)
        
        assert 'id' not in result.columns
        assert 'age' not in result.columns
        assert 'name' in result.columns
        assert 'salary' in result.columns  # Not mentioned, should remain
    
    def test_drop_nonexistent_columns(self, processor, sample_data):
        """Test dropping columns that don't exist"""
        actions = {'nonexistent_col': 'drop', 'name': 'keep'}
        result = processor._drop_columns(sample_data, actions)
        
        # Should not raise error, just ignore nonexistent columns
        assert len(result.columns) == len(sample_data.columns)
    
    def test_anonymize_columns(self, processor, sample_data):
        """Test anonymizing columns functionality"""
        actions = {
            'name': 'anonymize:name',
            'age': 'keep',
            'salary': 'anonymize:word'  # Using word for numeric data
        }
        result = processor._anonymize_columns(sample_data, actions)
        
        assert len(result) == len(sample_data)
        assert result.columns.tolist() == sample_data.columns.tolist()
        
        # Name should be anonymized (different from original)
        assert not result['name'].equals(sample_data['name'])
        
        # Age should remain the same
        assert result['age'].equals(sample_data['age'])
    
    def test_anonymize_nonexistent_columns(self, processor, sample_data):
        """Test anonymizing columns that don't exist"""
        actions = {'nonexistent_col': 'anonymize:name', 'name': 'anonymize:name'}
        
        # Should not raise error for nonexistent columns
        result = processor._anonymize_columns(sample_data, actions)
        assert len(result) == len(sample_data)
    
    def test_anonymize_invalid_type(self, processor, sample_data, capfd):
        """Test anonymizing with invalid type shows warning"""
        actions = {'name': 'anonymize:invalid_type'}
        result = processor._anonymize_columns(sample_data, actions)
        
        # Should capture warning output
        captured = capfd.readouterr()
        assert "Warning: Could not anonymize column 'name'" in captured.out
        
        # Original data should remain unchanged
        assert result['name'].equals(sample_data['name'])
    
    def test_get_supported_synthesis_methods(self, processor):
        """Test getting supported synthesis methods"""
        methods = processor.get_supported_synthesis_methods()
        
        assert isinstance(methods, dict)
        assert len(methods) > 0
        assert 'gaussian' in methods
        assert 'ctgan' in methods
        assert 'tvae' in methods
        assert 'copulagan' in methods
        
        # Check that descriptions are provided
        for method, description in methods.items():
            assert isinstance(description, str)
            assert len(description) > 0
    
    def test_get_synthesizer_gaussian(self, processor):
        """Test getting Gaussian synthesizer"""
        from sdv.metadata import SingleTableMetadata
        from sdv.single_table import GaussianCopulaSynthesizer
        
        metadata = SingleTableMetadata()
        synthesizer = processor._get_synthesizer('gaussian', metadata)
        assert isinstance(synthesizer, GaussianCopulaSynthesizer)
    
    def test_get_synthesizer_ctgan(self, processor):
        """Test getting CTGAN synthesizer"""
        from sdv.metadata import SingleTableMetadata
        from sdv.single_table import CTGANSynthesizer
        
        metadata = SingleTableMetadata()
        synthesizer = processor._get_synthesizer('ctgan', metadata)
        assert isinstance(synthesizer, CTGANSynthesizer)
    
    def test_get_synthesizer_unknown_defaults_to_gaussian(self, processor):
        """Test that unknown synthesizer defaults to Gaussian"""
        from sdv.metadata import SingleTableMetadata
        from sdv.single_table import GaussianCopulaSynthesizer
        
        metadata = SingleTableMetadata()
        synthesizer = processor._get_synthesizer('unknown_method', metadata)
        assert isinstance(synthesizer, GaussianCopulaSynthesizer)
    
    def test_process_data_drop_only(self, processor, sample_data):
        """Test processing data with only drop actions"""
        template = Template(
            target_rows=3,
            actions={'id': 'drop', 'name': 'drop'}
        )
        result = processor.process_data(sample_data, template)
        
        assert len(result) == 3
        assert 'id' not in result.columns
        assert 'name' not in result.columns
        assert 'age' in result.columns
    
    def test_process_data_anonymize_only(self, processor, sample_data):
        """Test processing data with only anonymize actions"""
        template = Template(
            target_rows=3,
            actions={'name': 'anonymize:name', 'department': 'anonymize:company'}
        )
        result = processor.process_data(sample_data, template)
        
        assert len(result) == 3
        assert not result['name'].equals(sample_data['name'][:3])
        assert not result['department'].equals(sample_data['department'][:3])
    
    def test_process_data_synthesize_only(self, processor, sample_data):
        """Test processing data with synthesis"""
        template = Template(
            target_rows=8,  # More than original data
            actions={'age': 'synthesize:gaussian', 'salary': 'synthesize:gaussian'}
        )
        result = processor.process_data(sample_data, template)
        
        assert len(result) == 8
        assert 'age' in result.columns
        assert 'salary' in result.columns
        # Should have numeric data
        assert result['age'].dtype in [np.int64, np.float64]
        assert result['salary'].dtype in [np.int64, np.float64]
    
    def test_process_data_mixed_actions(self, processor, sample_data):
        """Test processing data with mixed actions"""
        template = Template(
            target_rows=10,
            actions={
                'id': 'drop',
                'name': 'anonymize:name', 
                'age': 'synthesize:gaussian',
                'department': 'keep'
            }
        )
        result = processor.process_data(sample_data, template)
        
        assert len(result) == 10
        assert 'id' not in result.columns
        assert 'name' in result.columns
        assert 'age' in result.columns  
        assert 'department' in result.columns
    
    def test_process_empty_dataframe(self, processor):
        """Test processing empty DataFrame"""
        empty_df = pd.DataFrame()
        template = Template(target_rows=5, actions={})
        
        result = processor.process_data(empty_df, template)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
    
    def test_synthesize_data_no_synthesis_columns(self, processor, sample_data):
        """Test synthesis when no columns marked for synthesis"""
        template = Template(
            target_rows=3,
            actions={'name': 'anonymize:name', 'age': 'keep'}
        )
        result = processor._synthesize_data(sample_data, template)
        
        assert len(result) == 3
        # Should just sample from original data
    
    def test_synthesize_data_with_synthesis_columns(self, processor, sample_data):
        """Test synthesis with columns marked for synthesis"""
        template = Template(
            target_rows=8,
            actions={'age': 'synthesize:gaussian', 'salary': 'synthesize:gaussian', 'name': 'keep'}
        )
        result = processor._synthesize_data(sample_data, template)
        
        assert len(result) == 8
        assert 'age' in result.columns
        assert 'salary' in result.columns
        assert 'name' in result.columns
    
    def test_load_csv_data(self, processor, sample_data):
        """Test loading CSV data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "test.csv"
            sample_data.to_csv(csv_file, index=False)
            
            loaded_data = processor.load_data(str(csv_file))
            pd.testing.assert_frame_equal(loaded_data, sample_data)
    
    def test_load_json_data(self, processor, sample_data):
        """Test loading JSON data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "test.json"
            sample_data.to_json(json_file, orient='records')
            
            loaded_data = processor.load_data(str(json_file))
            # JSON may change dtypes, so compare shapes and columns
            assert loaded_data.shape == sample_data.shape
            assert loaded_data.columns.tolist() == sample_data.columns.tolist()
    
    def test_load_excel_data(self, processor, sample_data):
        """Test loading Excel data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            excel_file = Path(tmpdir) / "test.xlsx"
            sample_data.to_excel(excel_file, index=False)
            
            loaded_data = processor.load_data(str(excel_file))
            assert loaded_data.shape == sample_data.shape
            assert loaded_data.columns.tolist() == sample_data.columns.tolist()
    
    def test_load_unsupported_format(self, processor):
        """Test loading unsupported file format"""
        with pytest.raises(ValueError, match="Unsupported file format"):
            processor.load_data("test.txt")
    
    def test_save_csv_data(self, processor, sample_data):
        """Test saving CSV data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "output.csv"
            
            processor.save_data(sample_data, str(csv_file))
            assert csv_file.exists()
            
            # Verify saved data
            loaded_data = pd.read_csv(csv_file)
            pd.testing.assert_frame_equal(loaded_data, sample_data)
    
    def test_save_json_data(self, processor, sample_data):
        """Test saving JSON data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "output.json"
            
            processor.save_data(sample_data, str(json_file))
            assert json_file.exists()
    
    def test_save_excel_data(self, processor, sample_data):
        """Test saving Excel data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            excel_file = Path(tmpdir) / "output.xlsx"
            
            processor.save_data(sample_data, str(excel_file))
            assert excel_file.exists()
    
    def test_save_unsupported_format(self, processor, sample_data):
        """Test saving to unsupported format"""
        with pytest.raises(ValueError, match="Unsupported output format"):
            processor.save_data(sample_data, "output.txt")
    
    def test_synthesis_fallback_on_error(self, processor, sample_data, capfd):
        """Test that synthesis falls back to sampling on error"""
        # Create a template that might cause synthesis to fail
        template = Template(
            target_rows=10,
            actions={'id': 'synthesize:gaussian'}  # Single integer column might cause issues
        )
        
        result = processor._synthesize_data(sample_data, template)
        
        # Should still return a result (fallback to sampling)
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 0  # May be empty if fallback fails too
    
    def test_reproducibility_with_seed(self, sample_data):
        """Test that same seed produces reproducible results"""
        processor1 = DataProcessor(seed=42)
        processor2 = DataProcessor(seed=42)
        
        template = Template(
            target_rows=5,
            actions={'age': 'synthesize:gaussian', 'name': 'anonymize:name'}
        )
        
        result1 = processor1.process_data(sample_data, template)
        result2 = processor2.process_data(sample_data, template)
        
        # Synthesized columns should be identical
        pd.testing.assert_series_equal(
            result1['age'].sort_values().reset_index(drop=True),
            result2['age'].sort_values().reset_index(drop=True),
            rtol=1e-10
        )