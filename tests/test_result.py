"""
Tests for GenerationResult
"""

import pytest
import numpy as np
import pandas as pd
from synthkit.result import GenerationResult


class TestGenerationResult:
    """Test cases for GenerationResult class"""

    @pytest.fixture
    def sample_result(self):
        """Create a sample GenerationResult"""
        data = pd.DataFrame({
            'age': [25, 30, 35, 28, 42],
            'salary': [50000, 60000, 70000, 55000, 80000],
            'department': ['Eng', 'Mkt', 'Eng', 'Sales', 'Mkt'],
        })
        return GenerationResult(
            data=data,
            actions_applied={'age': 'synthesize', 'salary': 'synthesize', 'department': 'keep'},
            rows_generated=5,
            synthesis_method='gaussian',
            columns_dropped=['id'],
            columns_anonymized=['name'],
            columns_synthesized=['age', 'salary'],
            fallback_used=False,
        )

    def test_len(self, sample_result):
        assert len(sample_result) == 5

    def test_getitem(self, sample_result):
        series = sample_result['age']
        assert isinstance(series, pd.Series)
        assert len(series) == 5

    def test_iter(self, sample_result):
        cols = list(sample_result)
        assert cols == ['age', 'salary', 'department']

    def test_columns(self, sample_result):
        assert list(sample_result.columns) == ['age', 'salary', 'department']

    def test_shape(self, sample_result):
        assert sample_result.shape == (5, 3)

    def test_metadata_fields(self, sample_result):
        assert sample_result.synthesis_method == 'gaussian'
        assert sample_result.columns_dropped == ['id']
        assert sample_result.columns_anonymized == ['name']
        assert sample_result.columns_synthesized == ['age', 'salary']
        assert sample_result.fallback_used is False
        assert sample_result.rows_generated == 5


class TestQualityReport:
    """Test cases for quality_report method"""

    def test_quality_report_basic(self):
        """Test basic quality report generation"""
        original = pd.DataFrame({
            'age': [25, 30, 35, 28, 42],
            'salary': [50000, 60000, 70000, 55000, 80000],
        })
        synthetic = pd.DataFrame({
            'age': [26, 31, 34, 29, 41],
            'salary': [51000, 59000, 71000, 54000, 79000],
        })
        result = GenerationResult(
            data=synthetic,
            actions_applied={'age': 'synthesize', 'salary': 'synthesize'},
            rows_generated=5,
            synthesis_method='gaussian',
            columns_synthesized=['age', 'salary'],
        )

        report = result.quality_report(original)

        assert 'per_column' in report
        assert 'overall' in report
        assert 'age' in report['per_column']
        assert 'salary' in report['per_column']

        age_stats = report['per_column']['age']
        assert 'original_mean' in age_stats
        assert 'synthetic_mean' in age_stats
        assert 'mean_diff_pct' in age_stats
        assert age_stats['mean_diff_pct'] < 10  # Should be close

    def test_quality_report_correlation_mae(self):
        """Test that correlation MAE is computed for 2+ numeric cols"""
        np.random.seed(42)
        original = pd.DataFrame({
            'a': np.random.randn(100),
            'b': np.random.randn(100),
        })
        result = GenerationResult(
            data=original.copy(),  # identical data → MAE should be ~0
            actions_applied={'a': 'synthesize', 'b': 'synthesize'},
            rows_generated=100,
            synthesis_method='gaussian',
        )
        report = result.quality_report(original)
        assert report['overall']['correlation_mae'] is not None
        assert report['overall']['correlation_mae'] < 0.01

    def test_quality_report_single_numeric_col(self):
        """Test that correlation MAE is None for single numeric col"""
        original = pd.DataFrame({'a': [1, 2, 3]})
        result = GenerationResult(
            data=original.copy(),
            actions_applied={'a': 'synthesize'},
            rows_generated=3,
            synthesis_method='gaussian',
        )
        report = result.quality_report(original)
        assert report['overall']['correlation_mae'] is None

    def test_quality_report_no_numeric_cols(self):
        """Test quality report with no numeric columns"""
        original = pd.DataFrame({'name': ['a', 'b', 'c']})
        result = GenerationResult(
            data=pd.DataFrame({'name': ['x', 'y', 'z']}),
            actions_applied={'name': 'anonymize:name'},
            rows_generated=3,
            synthesis_method='gaussian',
        )
        report = result.quality_report(original)
        assert len(report['per_column']) == 0
        assert report['overall']['correlation_mae'] is None
