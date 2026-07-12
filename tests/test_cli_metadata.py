"""
Tests for the metadata / suggestion CLI commands
"""

import json

import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from synthkit.cli import main


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def sample_csv(tmp_path):
    df = pd.DataFrame({
        'ssn': ['111-11-1111', '222-22-2222', '333-33-3333'],
        'email': ['a@x.com', 'b@x.com', 'c@x.com'],
        'annual_income': [50000.0, 60000.0, 70000.0],
        'account_type': ['checking', 'savings', 'checking'],
    })
    path = tmp_path / 'data.csv'
    df.to_csv(path, index=False)
    return path


class TestListDatasetsCommand:
    def test_lists_placeholder_datasets(self, runner, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, ['list-datasets'])
        assert result.exit_code == 0
        assert 'customers' in result.output
        assert 'transactions' in result.output


class TestMetadataCommand:
    def test_human_readable(self, runner, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, ['metadata', 'customers'])
        assert result.exit_code == 0
        assert 'ssn' in result.output
        assert 'direct_identifier' in result.output

    def test_json_output(self, runner, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, ['metadata', 'customers', '--json'])
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload['dataset_id'] == 'customers'
        assert any(c['name'] == 'ssn' for c in payload['columns'])

    def test_unknown_dataset_errors(self, runner, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, ['metadata', 'does-not-exist'])
        assert result.exit_code != 0
        assert 'not found' in result.output


class TestSuggestCommand:
    def test_heuristics_only(self, runner, sample_csv, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, ['suggest', str(sample_csv)])
        assert result.exit_code == 0
        assert 'name/dtype heuristics' in result.output
        assert 'anonymize:ssn' in result.output
        assert 'annual_income' in result.output

    def test_with_dataset_id_writes_template(self, runner, sample_csv,
                                             tmp_path, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        out = tmp_path / 'template.yaml'
        result = runner.invoke(main, [
            'suggest', str(sample_csv),
            '--dataset-id', 'customers',
            '--rows', '50',
            '-o', str(out),
        ])
        assert result.exit_code == 0
        assert 'customers' in result.output
        assert out.exists()

        with open(out) as f:
            template = yaml.safe_load(f)
        assert template['target_rows'] == 50
        assert template['actions']['ssn'] == 'anonymize:ssn'
        assert template['actions']['annual_income'] == 'synthesize'

    def test_json_output(self, runner, sample_csv, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, ['suggest', str(sample_csv), '--json'])
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload['synthesis_method'] == 'gaussian'
        assert payload['method_reason']
        by_col = {s['column']: s for s in payload['suggestions']}
        assert by_col['ssn']['action'] == 'anonymize:ssn'
        assert by_col['annual_income']['action'] == 'synthesize'
        assert 'confidence' in by_col['ssn']

    def test_method_recommendation_shown(self, runner, sample_csv, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, ['suggest', str(sample_csv)])
        assert result.exit_code == 0
        assert 'Recommended synthesis method: gaussian' in result.output

    def test_unknown_dataset_errors(self, runner, sample_csv, monkeypatch):
        monkeypatch.delenv('SYNTHKIT_API_URL', raising=False)
        result = runner.invoke(main, [
            'suggest', str(sample_csv), '--dataset-id', 'nope'])
        assert result.exit_code != 0
