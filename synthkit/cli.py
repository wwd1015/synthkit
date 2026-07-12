"""
Command-line interface for SynthKit
"""

import logging

import click
import pandas as pd
from pathlib import Path
from .synthkit import SynthKit
from .template import TemplateParser

logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="synthkit", prog_name="synthkit")
def main():
    """SynthKit - Template-driven synthetic data generation"""
    pass


@main.command()
@click.argument('data_file', type=click.Path(exists=True))
@click.argument('template_file', type=click.Path(exists=True))
@click.option('-o', '--output', type=click.Path(),
              help='Output file path (default: synthetic_output.csv)')
@click.option('--seed', type=int, help='Random seed for reproducibility')
def generate(data_file, template_file, output, seed):
    """Generate synthetic data from input data and template"""
    synthkit = SynthKit(seed=seed)

    if not output:
        output = 'synthetic_output.csv'

    try:
        result = synthkit.generate(data_file, template_file, output)
        click.echo(f"Generated {len(result)} rows of synthetic data")
        click.echo(f"Output saved to: {output}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.argument('data_file', type=click.Path(exists=True))
@click.option('-r', '--rows', type=int, default=1000,
              help='Target number of rows (default: 1000)')
@click.option('-o', '--output', type=click.Path(),
              help='Output template file path (default: template.yaml)')
@click.option('--default-action', type=str, default='keep',
              help='Default action for columns not explicitly defined (default: keep)')
def create_template(data_file, rows, output, default_action):
    """Create a template from data file"""
    synthkit = SynthKit()

    if not output:
        output = 'template.yaml'

    try:
        template = synthkit.create_template(
            data_file,
            target_rows=rows,
            default_action=default_action,
            output_path=output
        )

        click.echo(f"Template created with {len(template.actions)} explicit column actions")
        click.echo(f"Default action for undefined columns: '{template.default_action}'")
        click.echo(f"Template saved to: {output}")

        click.echo("\nEdit the template to specify actions for each column:")
        click.echo("  - drop: Remove column from output")
        click.echo("  - keep: Keep column as-is")
        click.echo("  - anonymize:<type>: Replace with fake data (e.g., anonymize:name)")
        click.echo("  - synthesize:<method>: Generate synthetic data (e.g., synthesize:gaussian)")
        click.echo("  - default_action: Set default for columns not explicitly listed")

        click.echo("\nWildcard patterns supported:")
        click.echo("  - *name*: Matches any column containing 'name'")
        click.echo("  - user_*: Matches columns starting with 'user_'")
        click.echo("  - *_id: Matches columns ending with '_id'")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.argument('data_file', type=click.Path(exists=True))
def info(data_file):
    """Display information about data file columns"""
    synthkit = SynthKit()

    try:
        info_df = synthkit.get_column_info(data_file)
        click.echo(f"\nData file: {data_file}")
        click.echo(f"Columns: {len(info_df)}")
        click.echo("\nColumn Information:")
        click.echo(info_df.to_string(index=False))
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.argument('data_file', type=click.Path(exists=True))
@click.option('--dataset-id', type=str,
              help='Catalog dataset id to fetch NPI metadata for')
@click.option('--api-url', type=str,
              help='Internal metadata API base URL (default: SYNTHKIT_API_URL '
                   'env var, or offline placeholder catalog)')
@click.option('--api-token', type=str,
              help='Bearer token for the API (default: SYNTHKIT_API_TOKEN env var)')
@click.option('-r', '--rows', type=int, default=1000,
              help='Target number of rows for the template (default: 1000)')
@click.option('--synthesis-method', type=str, default=None,
              help='Synthesis method for the template '
                   '(default: auto-recommended from the data shape)')
@click.option('-o', '--output', type=click.Path(),
              help='Save the suggested template to this YAML file')
@click.option('--json', 'as_json', is_flag=True,
              help='Print suggestions as JSON instead of a table')
def suggest(data_file, dataset_id, api_url, api_token, rows,
            synthesis_method, output, as_json):
    """Suggest which columns to synthesize/anonymize based on NPI metadata

    Fetches column-level NPI classification from the internal metadata API
    when --dataset-id is given (falling back to an offline placeholder
    catalog if no API is configured), and uses column-name and dtype
    heuristics for anything the catalog doesn't cover.
    """
    import json as json_module

    synthkit = SynthKit()

    try:
        result = synthkit.suggest_template(
            data_file,
            dataset_id=dataset_id,
            api_url=api_url,
            api_token=api_token,
            target_rows=rows,
            synthesis_method=synthesis_method,
            output_path=output,
        )

        if as_json:
            click.echo(json_module.dumps({
                'synthesis_method': result.synthesis_method,
                'method_reason': result.method_reason,
                'suggestions': [s.to_dict() for s in result.suggestions],
            }, indent=2))
        else:
            if result.metadata is not None:
                click.echo(f"Using catalog metadata for dataset: "
                           f"{result.metadata.dataset_id}")
            else:
                click.echo("No catalog metadata — using name/dtype heuristics only")
            click.echo("\nSuggested column actions:")
            click.echo(result.summary_frame().to_string(index=False))
            click.echo(f"\nColumns to synthesize: "
                       f"{result.columns_to_synthesize or '(none)'}")
            click.echo(f"Columns to anonymize:  "
                       f"{result.columns_to_anonymize or '(none)'}")
            click.echo(f"\nRecommended synthesis method: "
                       f"{result.synthesis_method}")
            click.echo(f"  {result.method_reason}")

        if output:
            click.echo(f"\nSuggested template saved to: {output}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.argument('dataset_id')
@click.option('--api-url', type=str,
              help='Internal metadata API base URL (default: SYNTHKIT_API_URL '
                   'env var, or offline placeholder catalog)')
@click.option('--api-token', type=str,
              help='Bearer token for the API (default: SYNTHKIT_API_TOKEN env var)')
@click.option('--json', 'as_json', is_flag=True,
              help='Print raw metadata as JSON')
def metadata(dataset_id, api_url, api_token, as_json):
    """Fetch NPI metadata for a dataset from the internal catalog API"""
    import json as json_module

    from .metadata_client import get_metadata_client

    try:
        client = get_metadata_client(api_url=api_url, api_token=api_token)
        meta = client.get_dataset_metadata(dataset_id)

        if as_json:
            click.echo(json_module.dumps(meta.to_dict(), indent=2))
            return

        click.echo(f"Dataset: {meta.dataset_id}")
        if meta.name:
            click.echo(f"Name: {meta.name}")
        if meta.description:
            click.echo(f"Description: {meta.description}")
        if meta.source:
            click.echo(f"Source: {meta.source}")
        click.echo(f"\nColumns ({len(meta.columns)}):")
        for col in meta.columns:
            npi_type = f", type={col.npi_type}" if col.npi_type else ""
            click.echo(f"  - {col.name} ({col.data_type}): "
                       f"{col.npi_classification.value}{npi_type}")
            if col.description:
                click.echo(f"    {col.description}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.option('--api-url', type=str,
              help='Internal metadata API base URL (default: SYNTHKIT_API_URL '
                   'env var, or offline placeholder catalog)')
@click.option('--api-token', type=str,
              help='Bearer token for the API (default: SYNTHKIT_API_TOKEN env var)')
def list_datasets(api_url, api_token):
    """List datasets available in the internal metadata catalog"""
    from .metadata_client import get_metadata_client

    try:
        client = get_metadata_client(api_url=api_url, api_token=api_token)
        datasets = client.list_datasets()

        if not datasets:
            click.echo("No datasets available")
            return

        click.echo("Available datasets:")
        for entry in datasets:
            name = entry.get('name', '')
            suffix = f" - {name}" if name else ""
            click.echo(f"  - {entry.get('dataset_id', '?')}{suffix}")
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
def list_anonymizers():
    """List available anonymization types"""
    from .anonymizers import Anonymizer

    anonymizer = Anonymizer()
    types = anonymizer.get_supported_types()

    click.echo("Available anonymization types:")
    for anon_type in sorted(types):
        click.echo(f"  - anonymize:{anon_type}")


@main.command()
def list_synthesizers():
    """List available synthesis methods with descriptions"""
    from .processors import DataProcessor

    processor = DataProcessor()
    methods = processor.get_supported_synthesis_methods()

    click.echo("Available synthesis methods:")
    for method, description in methods.items():
        click.echo(f"  - synthesize:{method}")
        click.echo(f"    {description}")
        click.echo()


if __name__ == '__main__':
    main()
