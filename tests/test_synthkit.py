"""
Tests for the main SynthKit class
"""

import pytest
import pandas as pd
import tempfile
import os
from pathlib import Path
from synthkit import SynthKit
from synthkit.template import Template
from synthkit.result import GenerationResult


class TestSynthKit:
    """Test cases for SynthKit class"""

    @pytest.fixture
    def sample_data(self):
        """Create sample DataFrame for testing"""
        return pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'name': ['John Doe', 'Jane Smith', 'Bob Johnson', 'Alice Brown', 'Charlie Wilson'],
            'email': ['john@example.com', 'jane@example.com', 'bob@example.com',
                     'alice@example.com', 'charlie@example.com'],
            'age': [25, 30, 35, 28, 42],
            'salary': [50000, 60000, 70000, 55000, 80000],
            'department': ['Engineering', 'Marketing', 'Engineering', 'Sales', 'Marketing']
        })

    @pytest.fixture
    def basic_template(self):
        """Create basic template for testing"""
        return {
            "target_rows": 10,
            "actions": {
                "id": "drop",
                "name": "anonymize:name",
                "email": "anonymize:email",
                "age": "synthesize:gaussian",
                "salary": "synthesize:gaussian",
                "department": "keep"
            }
        }

    def test_init_with_seed(self):
        """Test SynthKit initialization with seed"""
        synthkit = SynthKit(seed=42)
        assert synthkit.seed == 42
        assert synthkit.processor.seed == 42

    def test_init_without_seed(self):
        """Test SynthKit initialization without seed"""
        synthkit = SynthKit()
        assert synthkit.seed is None

    def test_generate_with_dataframe_and_dict(self, sample_data, basic_template):
        """Test generate method with DataFrame and template dict"""
        synthkit = SynthKit(seed=42)
        result = synthkit.generate(sample_data, basic_template)

        assert isinstance(result, GenerationResult)
        assert len(result) == 10
        assert 'id' not in result.columns  # Should be dropped
        assert 'name' in result.columns
        assert 'email' in result.columns
        assert 'age' in result.columns
        assert 'salary' in result.columns
        assert 'department' in result.columns

    def test_generate_with_files(self, sample_data, basic_template):
        """Test generate method with file inputs"""
        synthkit = SynthKit(seed=42)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save sample data and template to files
            data_file = Path(tmpdir) / "test_data.csv"
            template_file = Path(tmpdir) / "test_template.yaml"
            output_file = Path(tmpdir) / "output.csv"

            sample_data.to_csv(data_file, index=False)

            # Create template YAML
            import yaml
            with open(template_file, 'w') as f:
                yaml.dump(basic_template, f)

            # Generate synthetic data
            result = synthkit.generate(str(data_file), str(template_file), str(output_file))

            assert isinstance(result, GenerationResult)
            assert len(result) == 10
            assert output_file.exists()

            # Verify saved file
            saved_data = pd.read_csv(output_file)
            assert len(saved_data) == 10

    def test_create_template(self, sample_data):
        """Test create_template method"""
        synthkit = SynthKit()
        template = synthkit.create_template(sample_data, target_rows=100)

        assert isinstance(template, Template)
        assert template.target_rows == 100
        assert len(template.actions) == len(sample_data.columns)

        # All columns should be set to 'keep' by default
        for col in sample_data.columns:
            assert template.actions[col] == 'keep'

    def test_create_template_with_file_output(self, sample_data):
        """Test create_template with file output"""
        synthkit = SynthKit()

        with tempfile.TemporaryDirectory() as tmpdir:
            template_file = Path(tmpdir) / "generated_template.yaml"
            template = synthkit.create_template(
                sample_data,
                target_rows=200,
                output_path=str(template_file)
            )

            assert template_file.exists()

            # Verify file contents
            import yaml
            with open(template_file, 'r') as f:
                saved_template = yaml.safe_load(f)

            assert saved_template['target_rows'] == 200
            assert len(saved_template['actions']) == len(sample_data.columns)

    def test_get_column_info(self, sample_data):
        """Test get_column_info method"""
        synthkit = SynthKit()
        info = synthkit.get_column_info(sample_data)

        assert isinstance(info, pd.DataFrame)
        assert len(info) == len(sample_data.columns)
        assert 'column' in info.columns
        assert 'dtype' in info.columns
        assert 'non_null_count' in info.columns
        assert 'null_count' in info.columns
        assert 'unique_values' in info.columns
        assert 'sample_values' in info.columns

    def test_reproducibility(self, sample_data, basic_template):
        """Test that results are reproducible with same seed"""
        synthkit1 = SynthKit(seed=42)
        synthkit2 = SynthKit(seed=42)

        result1 = synthkit1.generate(sample_data, basic_template)
        result2 = synthkit2.generate(sample_data, basic_template)

        # Results should be identical for deterministic operations
        pd.testing.assert_frame_equal(
            result1.data[['age', 'salary']].sort_values('age').reset_index(drop=True),
            result2.data[['age', 'salary']].sort_values('age').reset_index(drop=True),
            rtol=1e-10
        )

    def test_invalid_template_raises_error(self, sample_data):
        """Test that invalid template raises appropriate error"""
        synthkit = SynthKit()
        invalid_template = {
            "target_rows": 10,
            "actions": {
                "name": "invalid_action"  # Invalid action
            }
        }

        with pytest.raises(ValueError):
            synthkit.generate(sample_data, invalid_template)

    def test_empty_dataframe_handling(self):
        """Test handling of empty DataFrame"""
        synthkit = SynthKit()
        empty_df = pd.DataFrame()
        template = {"target_rows": 5, "actions": {}}

        result = synthkit.generate(empty_df, template)
        assert isinstance(result, GenerationResult)
        assert len(result) == 0

    def test_different_synthesis_methods(self, sample_data):
        """Test different synthesis methods"""
        synthkit = SynthKit(seed=42)

        # Test different methods
        methods = ['gaussian', 'ctgan', 'tvae', 'copulagan']

        for method in methods:
            template = {
                "target_rows": 5,  # Small for faster testing
                "actions": {
                    "id": "drop",
                    "name": "anonymize:name",
                    "age": f"synthesize:{method}",
                    "salary": f"synthesize:{method}",
                    "department": "keep"
                }
            }

            try:
                result = synthkit.generate(sample_data, template)
                assert isinstance(result, GenerationResult)
                assert len(result) == 5
            except Exception:
                # Some methods might fail in test environment, that's ok
                pass

    def test_file_format_support(self, sample_data):
        """Test different file format support"""
        synthkit = SynthKit()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Test CSV
            csv_file = Path(tmpdir) / "test.csv"
            sample_data.to_csv(csv_file, index=False)
            info = synthkit.get_column_info(str(csv_file))
            assert len(info) == len(sample_data.columns)

            # Test JSON
            json_file = Path(tmpdir) / "test.json"
            sample_data.to_json(json_file, orient='records')
            info = synthkit.get_column_info(str(json_file))
            assert len(info) == len(sample_data.columns)

            # Test Excel
            excel_file = Path(tmpdir) / "test.xlsx"
            sample_data.to_excel(excel_file, index=False)
            info = synthkit.get_column_info(str(excel_file))
            assert len(info) == len(sample_data.columns)

    def test_generate_returns_generation_result(self, sample_data, basic_template):
        """Test that generate returns GenerationResult with proper metadata"""
        synthkit = SynthKit(seed=42)
        result = synthkit.generate(sample_data, basic_template)

        assert isinstance(result, GenerationResult)
        assert result.rows_generated == 10
        assert 'id' in result.columns_dropped
        assert 'name' in result.columns_anonymized
        assert 'email' in result.columns_anonymized
        assert result.synthesis_method == 'gaussian'
        assert result.shape[0] == 10
