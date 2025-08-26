"""
Tests for CLI module
"""

import pytest
import tempfile
import pandas as pd
import yaml
from pathlib import Path
from click.testing import CliRunner
from synthkit.cli import main


class TestCLI:
    """Test cases for CLI functionality"""
    
    @pytest.fixture
    def runner(self):
        """Click test runner"""
        return CliRunner()
    
    @pytest.fixture
    def sample_data(self):
        """Create sample DataFrame for testing"""
        return pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'name': ['John Doe', 'Jane Smith', 'Bob Johnson', 'Alice Brown', 'Charlie Wilson'],
            'email': ['john@example.com', 'jane@example.com', 'bob@example.com', 
                     'alice@example.com', 'charlie@example.com'],
            'age': [25, 30, 35, 28, 42],
            'salary': [50000, 60000, 70000, 55000, 80000]
        })
    
    @pytest.fixture
    def basic_template(self):
        """Basic template for testing"""
        return {
            "target_rows": 10,
            "actions": {
                "id": "drop",
                "name": "anonymize:name",
                "email": "anonymize:email", 
                "age": "synthesize:gaussian",
                "salary": "keep"
            }
        }
    
    def test_cli_version(self, runner):
        """Test CLI version command"""
        result = runner.invoke(main, ['--version'])
        assert result.exit_code == 0
        # Should contain version info
    
    def test_cli_help(self, runner):
        """Test CLI help command"""
        result = runner.invoke(main, ['--help'])
        assert result.exit_code == 0
        assert 'SynthKit' in result.output
        assert 'generate' in result.output
        assert 'create-template' in result.output
    
    def test_generate_command_help(self, runner):
        """Test generate command help"""
        result = runner.invoke(main, ['generate', '--help'])
        assert result.exit_code == 0
        assert 'Generate synthetic data' in result.output
    
    def test_generate_command(self, runner, sample_data, basic_template):
        """Test generate command with files"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test files
            data_file = Path(tmpdir) / "test_data.csv"
            template_file = Path(tmpdir) / "test_template.yaml"
            output_file = Path(tmpdir) / "output.csv"
            
            sample_data.to_csv(data_file, index=False)
            
            with open(template_file, 'w') as f:
                yaml.dump(basic_template, f)
            
            # Run generate command
            result = runner.invoke(main, [
                'generate',
                str(data_file),
                str(template_file),
                '--output', str(output_file),
                '--seed', '42'
            ])
            
            assert result.exit_code == 0
            assert 'Generated' in result.output
            assert 'rows of synthetic data' in result.output
            assert output_file.exists()
            
            # Verify output file
            output_data = pd.read_csv(output_file)
            assert len(output_data) == 10
            assert 'id' not in output_data.columns  # Should be dropped
    
    def test_generate_command_default_output(self, runner, sample_data, basic_template):
        """Test generate command with default output file"""
        with tempfile.TemporaryDirectory() as tmpdir:
            with runner.isolated_filesystem(temp_dir=tmpdir):
                # Create test files
                data_file = "test_data.csv"
                template_file = "test_template.yaml"
                
                sample_data.to_csv(data_file, index=False)
                
                with open(template_file, 'w') as f:
                    yaml.dump(basic_template, f)
                
                # Run generate command without output specified
                result = runner.invoke(main, [
                    'generate',
                    data_file,
                    template_file,
                    '--seed', '42'
                ])
                
                assert result.exit_code == 0
                assert Path('synthetic_output.csv').exists()
    
    def test_generate_command_file_not_found(self, runner):
        """Test generate command with non-existent files"""
        result = runner.invoke(main, [
            'generate',
            'nonexistent_data.csv',
            'nonexistent_template.yaml'
        ])
        
        assert result.exit_code != 0
        assert 'Error:' in result.output
    
    def test_create_template_command(self, runner, sample_data):
        """Test create-template command"""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_file = Path(tmpdir) / "test_data.csv"
            template_file = Path(tmpdir) / "template.yaml"
            
            sample_data.to_csv(data_file, index=False)
            
            result = runner.invoke(main, [
                'create-template',
                str(data_file),
                '--rows', '500',
                '--output', str(template_file)
            ])
            
            assert result.exit_code == 0
            assert 'Template created' in result.output
            assert template_file.exists()
            
            # Verify template file
            with open(template_file, 'r') as f:
                template_data = yaml.safe_load(f)
            
            assert template_data['target_rows'] == 500
            assert len(template_data['actions']) == len(sample_data.columns)
    
    def test_create_template_command_default_output(self, runner, sample_data):
        """Test create-template command with default output"""
        with tempfile.TemporaryDirectory() as tmpdir:
            with runner.isolated_filesystem(temp_dir=tmpdir):
                data_file = "test_data.csv"
                sample_data.to_csv(data_file, index=False)
                
                result = runner.invoke(main, [
                    'create-template',
                    data_file,
                    '--rows', '200'
                ])
                
                assert result.exit_code == 0
                assert Path('template.yaml').exists()
    
    def test_create_template_command_default_rows(self, runner, sample_data):
        """Test create-template command with default row count"""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_file = Path(tmpdir) / "test_data.csv"
            template_file = Path(tmpdir) / "template.yaml"
            
            sample_data.to_csv(data_file, index=False)
            
            result = runner.invoke(main, [
                'create-template',
                str(data_file),
                '--output', str(template_file)
            ])
            
            assert result.exit_code == 0
            
            # Verify default row count is 1000
            with open(template_file, 'r') as f:
                template_data = yaml.safe_load(f)
            assert template_data['target_rows'] == 1000
    
    def test_info_command(self, runner, sample_data):
        """Test info command"""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_file = Path(tmpdir) / "test_data.csv"
            sample_data.to_csv(data_file, index=False)
            
            result = runner.invoke(main, ['info', str(data_file)])
            
            assert result.exit_code == 0
            assert 'Data file:' in result.output
            assert 'Columns:' in result.output
            assert 'Column Information:' in result.output
            
            # Should contain column names
            for col in sample_data.columns:
                assert col in result.output
    
    def test_info_command_file_not_found(self, runner):
        """Test info command with non-existent file"""
        result = runner.invoke(main, ['info', 'nonexistent.csv'])
        
        assert result.exit_code != 0
        assert 'Error:' in result.output
    
    def test_list_anonymizers_command(self, runner):
        """Test list-anonymizers command"""
        result = runner.invoke(main, ['list-anonymizers'])
        
        assert result.exit_code == 0
        assert 'Available anonymization types:' in result.output
        assert 'anonymize:name' in result.output
        assert 'anonymize:email' in result.output
        assert 'anonymize:phone' in result.output
    
    def test_list_synthesizers_command(self, runner):
        """Test list-synthesizers command"""
        result = runner.invoke(main, ['list-synthesizers'])
        
        assert result.exit_code == 0
        assert 'Available synthesis methods:' in result.output
        assert 'synthesize:gaussian' in result.output
        assert 'synthesize:ctgan' in result.output
        assert 'Gaussian Copula' in result.output  # Description
    
    def test_generate_with_invalid_template(self, runner, sample_data):
        """Test generate command with invalid template"""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_file = Path(tmpdir) / "test_data.csv"
            template_file = Path(tmpdir) / "invalid_template.yaml"
            
            sample_data.to_csv(data_file, index=False)
            
            # Create invalid template (missing target_rows)
            invalid_template = {"actions": {"name": "keep"}}
            with open(template_file, 'w') as f:
                yaml.dump(invalid_template, f)
            
            result = runner.invoke(main, [
                'generate',
                str(data_file),
                str(template_file)
            ])
            
            assert result.exit_code != 0
            assert 'Error:' in result.output
    
    def test_generate_with_seed_reproducibility(self, runner, sample_data, basic_template):
        """Test that same seed produces same results"""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_file = Path(tmpdir) / "test_data.csv"
            template_file = Path(tmpdir) / "test_template.yaml"
            output1 = Path(tmpdir) / "output1.csv"
            output2 = Path(tmpdir) / "output2.csv"
            
            sample_data.to_csv(data_file, index=False)
            
            with open(template_file, 'w') as f:
                yaml.dump(basic_template, f)
            
            # Generate with same seed twice
            for output in [output1, output2]:
                result = runner.invoke(main, [
                    'generate',
                    str(data_file),
                    str(template_file),
                    '--output', str(output),
                    '--seed', '42'
                ])
                assert result.exit_code == 0
            
            # Compare outputs - synthesized columns should be identical
            df1 = pd.read_csv(output1)
            df2 = pd.read_csv(output2)
            
            # Age column (synthesized) should be identical
            pd.testing.assert_series_equal(
                df1['age'].sort_values().reset_index(drop=True),
                df2['age'].sort_values().reset_index(drop=True),
                rtol=1e-10
            )
    
    def test_invalid_command(self, runner):
        """Test invalid command"""
        result = runner.invoke(main, ['invalid-command'])
        
        assert result.exit_code != 0
        # Should show help or error message