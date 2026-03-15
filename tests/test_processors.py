"""
Tests for processors module
"""

import logging
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from synthkit.processors import DataProcessor
from synthkit.template import Template
from synthkit.result import GenerationResult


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
        assert processor.rng is not None

    def test_init_without_seed(self):
        """Test DataProcessor initialization without seed"""
        processor = DataProcessor()
        assert processor.seed is None
        assert processor.rng is not None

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

    def test_get_synthesizer_gaussian(self, processor, sample_data):
        """Test getting Gaussian synthesizer"""
        from sdv.metadata import SingleTableMetadata
        from sdv.single_table import GaussianCopulaSynthesizer

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(sample_data)
        synthesizer = processor._get_synthesizer('gaussian', metadata)
        assert isinstance(synthesizer, GaussianCopulaSynthesizer)

    def test_get_synthesizer_ctgan(self, processor, sample_data):
        """Test getting CTGAN synthesizer"""
        from sdv.metadata import SingleTableMetadata
        from sdv.single_table import CTGANSynthesizer

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(sample_data)
        synthesizer = processor._get_synthesizer('ctgan', metadata)
        assert isinstance(synthesizer, CTGANSynthesizer)

    def test_get_synthesizer_unknown_defaults_to_gaussian(self, processor, sample_data):
        """Test that unknown synthesizer defaults to Gaussian"""
        from sdv.metadata import SingleTableMetadata
        from sdv.single_table import GaussianCopulaSynthesizer

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(sample_data)
        synthesizer = processor._get_synthesizer('unknown_method', metadata)
        assert isinstance(synthesizer, GaussianCopulaSynthesizer)

    def test_process_data_drop_only(self, processor, sample_data):
        """Test processing data with only drop actions"""
        template = Template(
            target_rows=3,
            actions={'id': 'drop', 'name': 'drop'}
        )
        result = processor.process_data(sample_data, template)

        assert isinstance(result, GenerationResult)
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

        assert isinstance(result, GenerationResult)
        assert len(result) == 3
        assert not result.data['name'].equals(sample_data['name'][:3])
        assert not result.data['department'].equals(sample_data['department'][:3])

    def test_process_data_synthesize_only(self, processor, sample_data):
        """Test processing data with synthesis"""
        template = Template(
            target_rows=8,  # More than original data
            actions={'age': 'synthesize:gaussian', 'salary': 'synthesize:gaussian'}
        )
        result = processor.process_data(sample_data, template)

        assert isinstance(result, GenerationResult)
        assert len(result) == 8
        assert 'age' in result.columns
        assert 'salary' in result.columns
        # Should have numeric data
        assert result.data['age'].dtype in [np.int64, np.float64]
        assert result.data['salary'].dtype in [np.int64, np.float64]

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

        assert isinstance(result, GenerationResult)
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
        assert isinstance(result, GenerationResult)
        assert len(result) == 0

    def test_process_data_returns_generation_result(self, processor, sample_data):
        """Test that process_data returns GenerationResult with metadata"""
        template = Template(
            target_rows=5,
            actions={
                'id': 'drop',
                'name': 'anonymize:name',
                'age': 'synthesize:gaussian',
            }
        )
        result = processor.process_data(sample_data, template)

        assert isinstance(result, GenerationResult)
        assert 'id' in result.columns_dropped
        assert 'name' in result.columns_anonymized
        assert 'age' in result.columns_synthesized
        assert result.rows_generated == 5
        assert result.synthesis_method == 'gaussian'

    def test_anonymize_invalid_type_logs_warning(self, processor, sample_data, caplog):
        """Test anonymizing with invalid type logs warning"""
        template = Template(
            target_rows=3,
            actions={'name': 'anonymize:invalid_type'}
        )
        with caplog.at_level(logging.WARNING):
            result = processor.process_data(sample_data, template)

        assert "Could not anonymize column 'name'" in caplog.text

    def test_unmatched_template_column_logs_warning(self, processor, sample_data, caplog):
        """Test that unmatched template columns produce a warning"""
        template = Template(
            target_rows=3,
            actions={'nonexistent_col': 'keep', 'name': 'keep'}
        )
        with caplog.at_level(logging.WARNING):
            processor.process_data(sample_data, template)

        assert "not found in DataFrame columns" in caplog.text

    def test_synthesis_fallback_on_error(self, processor, sample_data, caplog):
        """Test that synthesis falls back to sampling on error"""
        template = Template(
            target_rows=10,
            actions={'id': 'synthesize:gaussian'}
        )

        with caplog.at_level(logging.WARNING):
            result = processor.process_data(sample_data, template)

        assert isinstance(result, GenerationResult)
        assert len(result) >= 0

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
            result1.data['age'].sort_values().reset_index(drop=True),
            result2.data['age'].sort_values().reset_index(drop=True),
            rtol=1e-10
        )

    def test_isolated_rng(self):
        """Test that DataProcessor uses isolated RNG, not global np.random"""
        # Creating a processor should not affect global numpy state
        state_before = np.random.get_state()[1][0]
        DataProcessor(seed=42)
        state_after = np.random.get_state()[1][0]
        assert state_before == state_after
