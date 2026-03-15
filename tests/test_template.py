"""
Tests for template module
"""

import pytest
import tempfile
import yaml
import json
from pathlib import Path
from synthkit.template import Template, TemplateParser


class TestTemplate:
    """Test cases for Template class"""

    def test_template_creation(self):
        """Test Template creation with valid data"""
        template = Template(
            target_rows=100,
            actions={'col1': 'keep', 'col2': 'drop'}
        )
        assert template.target_rows == 100
        assert template.actions['col1'] == 'keep'
        assert template.actions['col2'] == 'drop'
        assert template.synthesis_method == 'gaussian'

    def test_template_validation_positive_rows(self):
        """Test template validation passes with positive target_rows"""
        template = Template(
            target_rows=100,
            actions={'col1': 'keep'}
        )
        # Should not raise
        template.validate()

    def test_template_validation_negative_rows(self):
        """Test template validation fails with negative target_rows"""
        template = Template(
            target_rows=-10,
            actions={'col1': 'keep'}
        )
        with pytest.raises(ValueError, match="target_rows must be positive"):
            template.validate()

    def test_template_validation_zero_rows(self):
        """Test template validation fails with zero target_rows"""
        template = Template(
            target_rows=0,
            actions={'col1': 'keep'}
        )
        with pytest.raises(ValueError, match="target_rows must be positive"):
            template.validate()

    def test_template_validation_valid_actions(self):
        """Test template validation with valid actions"""
        valid_actions = {
            'col1': 'keep',
            'col2': 'drop',
            'col3': 'anonymize:name',
            'col4': 'synthesize:gaussian'
        }
        template = Template(target_rows=100, actions=valid_actions)
        # Should not raise
        template.validate()

    def test_template_validation_invalid_action(self):
        """Test template validation fails with invalid action"""
        template = Template(
            target_rows=100,
            actions={'col1': 'invalid_action'}
        )
        with pytest.raises(ValueError, match="Invalid action 'invalid_action'"):
            template.validate()

    def test_template_synthesis_method_default(self):
        """Test that synthesis_method defaults to gaussian"""
        template = Template(target_rows=100, actions={'col1': 'keep'})
        assert template.synthesis_method == 'gaussian'

    def test_template_synthesis_method_extraction(self):
        """Test that synthesize:<method> actions normalize to bare synthesize"""
        template = Template(
            target_rows=100,
            actions={'col1': 'synthesize:ctgan', 'col2': 'synthesize:ctgan'}
        )
        template.validate()
        assert template.synthesis_method == 'ctgan'
        assert template.actions['col1'] == 'synthesize'
        assert template.actions['col2'] == 'synthesize'

    def test_template_mixed_synthesis_methods_error(self):
        """Test that mixed synthesis methods in actions raise error"""
        template = Template(
            target_rows=100,
            actions={'col1': 'synthesize:ctgan', 'col2': 'synthesize:gaussian'}
        )
        with pytest.raises(ValueError, match="Mixed synthesis methods"):
            template.validate()

    def test_template_bare_synthesize_action(self):
        """Test that bare 'synthesize' action is valid"""
        template = Template(
            target_rows=100,
            actions={'col1': 'synthesize'},
            synthesis_method='ctgan'
        )
        template.validate()
        assert template.synthesis_method == 'ctgan'

    def test_template_invalid_synthesis_method(self):
        """Test that invalid synthesis_method raises error"""
        template = Template(
            target_rows=100,
            actions={'col1': 'keep'},
            synthesis_method='invalid_method'
        )
        with pytest.raises(ValueError, match="Invalid synthesis_method"):
            template.validate()

    def test_template_invalid_default_action(self):
        """Test that invalid default_action raises error"""
        template = Template(
            target_rows=100,
            actions={'col1': 'keep'},
            default_action='invalid_default'
        )
        with pytest.raises(ValueError, match="Invalid default_action"):
            template.validate()


class TestTemplateParser:
    """Test cases for TemplateParser class"""

    @pytest.fixture
    def valid_template_data(self):
        """Valid template data for testing"""
        return {
            'target_rows': 1000,
            'actions': {
                'id': 'drop',
                'name': 'anonymize:name',
                'email': 'anonymize:email',
                'age': 'synthesize:gaussian',
                'department': 'keep'
            }
        }

    def test_from_dict_valid(self, valid_template_data):
        """Test parsing from valid dictionary"""
        template = TemplateParser.from_dict(valid_template_data)

        assert isinstance(template, Template)
        assert template.target_rows == 1000
        assert len(template.actions) == 5
        assert template.actions['id'] == 'drop'
        assert template.actions['name'] == 'anonymize:name'

    def test_from_dict_with_synthesis_method(self):
        """Test parsing with explicit synthesis_method"""
        data = {
            'target_rows': 100,
            'synthesis_method': 'ctgan',
            'actions': {
                'col1': 'synthesize',
                'col2': 'keep'
            }
        }
        template = TemplateParser.from_dict(data)
        assert template.synthesis_method == 'ctgan'

    def test_from_dict_missing_target_rows(self, valid_template_data):
        """Test parsing fails when target_rows missing"""
        del valid_template_data['target_rows']

        with pytest.raises(ValueError, match="Template must include 'target_rows'"):
            TemplateParser.from_dict(valid_template_data)

    def test_from_dict_missing_actions(self, valid_template_data):
        """Test parsing fails when actions missing"""
        del valid_template_data['actions']

        with pytest.raises(ValueError, match="Template must include 'actions'"):
            TemplateParser.from_dict(valid_template_data)

    def test_from_yaml_file(self, valid_template_data):
        """Test parsing from YAML file"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_file = Path(tmpdir) / "template.yaml"

            with open(yaml_file, 'w') as f:
                yaml.dump(valid_template_data, f)

            template = TemplateParser.from_file(yaml_file)

            assert isinstance(template, Template)
            assert template.target_rows == 1000
            assert len(template.actions) == 5

    def test_from_yml_file(self, valid_template_data):
        """Test parsing from .yml file"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yml_file = Path(tmpdir) / "template.yml"

            with open(yml_file, 'w') as f:
                yaml.dump(valid_template_data, f)

            template = TemplateParser.from_file(yml_file)

            assert isinstance(template, Template)
            assert template.target_rows == 1000

    def test_from_json_file(self, valid_template_data):
        """Test parsing from JSON file"""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "template.json"

            with open(json_file, 'w') as f:
                json.dump(valid_template_data, f)

            template = TemplateParser.from_file(json_file)

            assert isinstance(template, Template)
            assert template.target_rows == 1000
            assert len(template.actions) == 5

    def test_from_file_not_found(self):
        """Test parsing fails when file not found"""
        with pytest.raises(FileNotFoundError):
            TemplateParser.from_file("nonexistent_file.yaml")

    def test_from_file_unsupported_format(self, valid_template_data):
        """Test parsing fails with unsupported file format"""
        with tempfile.TemporaryDirectory() as tmpdir:
            txt_file = Path(tmpdir) / "template.txt"

            with open(txt_file, 'w') as f:
                f.write("some text")

            with pytest.raises(ValueError, match="Unsupported file format"):
                TemplateParser.from_file(txt_file)

    def test_to_file(self, valid_template_data):
        """Test saving template to file"""
        template = TemplateParser.from_dict(valid_template_data)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "output_template.yaml"

            TemplateParser.to_file(template, output_file)

            assert output_file.exists()

            # Verify content
            with open(output_file, 'r') as f:
                saved_data = yaml.safe_load(f)

            assert saved_data['target_rows'] == template.target_rows
            assert saved_data['actions'] == template.actions

    def test_to_file_includes_synthesis_method(self):
        """Test that non-default synthesis_method is saved"""
        template = Template(
            target_rows=100,
            actions={'col1': 'synthesize'},
            synthesis_method='ctgan'
        )
        template.validate()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "output.yaml"
            TemplateParser.to_file(template, output_file)

            with open(output_file, 'r') as f:
                saved_data = yaml.safe_load(f)

            assert saved_data['synthesis_method'] == 'ctgan'

    def test_roundtrip_yaml(self, valid_template_data):
        """Test roundtrip: dict -> template -> file -> template"""
        original_template = TemplateParser.from_dict(valid_template_data)

        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_file = Path(tmpdir) / "roundtrip.yaml"

            # Save to file
            TemplateParser.to_file(original_template, yaml_file)

            # Load from file
            loaded_template = TemplateParser.from_file(yaml_file)

            # Compare
            assert loaded_template.target_rows == original_template.target_rows
            assert loaded_template.actions == original_template.actions
            assert loaded_template.synthesis_method == original_template.synthesis_method

    def test_template_with_invalid_action_in_dict(self):
        """Test that invalid actions in dict are caught during validation"""
        invalid_data = {
            'target_rows': 100,
            'actions': {
                'col1': 'invalid_action_type'
            }
        }

        with pytest.raises(ValueError, match="Invalid action"):
            TemplateParser.from_dict(invalid_data)

    def test_template_with_complex_actions(self):
        """Test template with various action types"""
        complex_data = {
            'target_rows': 500,
            'actions': {
                'id': 'drop',
                'name': 'anonymize:name',
                'first_name': 'anonymize:first_name',
                'email': 'anonymize:email',
                'phone': 'anonymize:phone',
                'address': 'anonymize:address',
                'age': 'synthesize:gaussian',
                'income': 'synthesize:gaussian',
                'score': 'synthesize:gaussian',
                'category': 'keep',
                'status': 'keep'
            }
        }

        template = TemplateParser.from_dict(complex_data)
        assert isinstance(template, Template)
        assert len(template.actions) == 11

        # Verify specific actions
        assert template.actions['id'] == 'drop'
        assert template.actions['name'] == 'anonymize:name'
        # synthesize:gaussian actions normalized to bare synthesize
        assert template.actions['age'] == 'synthesize'
        assert template.actions['category'] == 'keep'
        assert template.synthesis_method == 'gaussian'
