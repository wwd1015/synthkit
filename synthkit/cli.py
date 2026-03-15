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
