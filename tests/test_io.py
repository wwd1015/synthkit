"""
Tests for I/O module
"""

import pytest
import pandas as pd
import tempfile
from pathlib import Path
from synthkit.io import DataIO


class TestDataIO:
    """Test cases for DataIO class"""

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

    def test_load_csv_data(self, sample_data):
        """Test loading CSV data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "test.csv"
            sample_data.to_csv(csv_file, index=False)

            loaded_data = DataIO.load_data(str(csv_file))
            pd.testing.assert_frame_equal(loaded_data, sample_data)

    def test_load_json_data(self, sample_data):
        """Test loading JSON data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "test.json"
            sample_data.to_json(json_file, orient='records')

            loaded_data = DataIO.load_data(str(json_file))
            assert loaded_data.shape == sample_data.shape
            assert loaded_data.columns.tolist() == sample_data.columns.tolist()

    def test_load_excel_data(self, sample_data):
        """Test loading Excel data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            excel_file = Path(tmpdir) / "test.xlsx"
            sample_data.to_excel(excel_file, index=False)

            loaded_data = DataIO.load_data(str(excel_file))
            assert loaded_data.shape == sample_data.shape
            assert loaded_data.columns.tolist() == sample_data.columns.tolist()

    def test_load_unsupported_format(self):
        """Test loading unsupported file format"""
        with pytest.raises(ValueError, match="Unsupported file format"):
            DataIO.load_data("test.txt")

    def test_save_csv_data(self, sample_data):
        """Test saving CSV data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "output.csv"

            DataIO.save_data(sample_data, str(csv_file))
            assert csv_file.exists()

            loaded_data = pd.read_csv(csv_file)
            pd.testing.assert_frame_equal(loaded_data, sample_data)

    def test_save_json_data(self, sample_data):
        """Test saving JSON data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "output.json"

            DataIO.save_data(sample_data, str(json_file))
            assert json_file.exists()

    def test_save_excel_data(self, sample_data):
        """Test saving Excel data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            excel_file = Path(tmpdir) / "output.xlsx"

            DataIO.save_data(sample_data, str(excel_file))
            assert excel_file.exists()

    def test_save_unsupported_format(self, sample_data):
        """Test saving to unsupported format"""
        with pytest.raises(ValueError, match="Unsupported output format"):
            DataIO.save_data(sample_data, "output.txt")

    def test_load_parquet_data(self, sample_data):
        """Test loading Parquet data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_file = Path(tmpdir) / "test.parquet"
            sample_data.to_parquet(parquet_file, index=False)

            loaded_data = DataIO.load_data(str(parquet_file))
            assert loaded_data.shape == sample_data.shape
            assert loaded_data.columns.tolist() == sample_data.columns.tolist()

    def test_save_parquet_data(self, sample_data):
        """Test saving Parquet data"""
        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_file = Path(tmpdir) / "output.parquet"

            DataIO.save_data(sample_data, str(parquet_file))
            assert parquet_file.exists()

            loaded_data = pd.read_parquet(parquet_file)
            pd.testing.assert_frame_equal(loaded_data, sample_data)
