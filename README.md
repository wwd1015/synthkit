# SynthKit

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

Template-driven synthetic data generation with anonymization and synthesis capabilities.

## Features

- **Template-based configuration**: Define data transformations using simple YAML/JSON templates
- **Multiple data actions**:
  - `drop`: Remove columns from output
  - `keep`: Preserve columns as-is
  - `anonymize:<type>`: Replace with realistic fake data using Faker
  - `synthesize`: Generate statistically similar synthetic data using SDV
- **Correlation-preserving synthesis**: All columns are fed to the synthesizer together, preserving inter-column relationships
- **Multiple data formats**: Support for CSV, JSON, Excel, and Parquet files
- **Structured results**: `GenerationResult` return type with metadata (columns dropped/anonymized/synthesized, fallback status)
- **Quality reports**: Compare synthetic data against originals with per-column and correlation metrics
- **Plugin registry**: Register custom anonymization types via `Anonymizer.register()` or the `@register_type` decorator
- **Command-line interface**: Easy-to-use CLI for common tasks
- **Programmatic API**: Python API for integration into existing workflows
- **Reproducible**: Isolated RNG per processor instance — no global state mutation
- **Extensible**: Modular design with separated I/O (`DataIO`), processing (`DataProcessor`), and orchestration (`SynthKit`)

## Installation

### Using Requirements File

```bash
# Install from requirements.txt
pip install -r requirements.txt

# For development with all dependencies
pip install -r requirements-dev.txt
```

### Local Development

```bash
# Clone and install in development mode
git clone <repo-url>
cd synthkit
pip install -e .

# Or with development dependencies
pip install -e ".[dev]"
```

## Quick Start

### 1. Command Line Usage

Create a template from your data:
```bash
synthkit create-template data.csv --rows 1000 --output template.yaml
```

Generate synthetic data:
```bash
synthkit generate data.csv template.yaml --output synthetic_data.csv
```

Get information about your data:
```bash
synthkit info data.csv
```

### 2. Python API Usage

```python
from synthkit import SynthKit

# Initialize with optional seed for reproducibility
sk = SynthKit(seed=42)

# Generate from files — returns a GenerationResult
result = sk.generate(
    data_source="data.csv",
    template="template.yaml",
    output_path="synthetic_output.csv"
)

# Access the DataFrame
print(result.data.head())

# Inspect metadata
print(result.columns_dropped)
print(result.columns_anonymized)
print(result.columns_synthesized)
print(result.synthesis_method)
print(result.fallback_used)
```

### 3. Quality Report

```python
import pandas as pd
from synthkit import SynthKit

original = pd.read_csv("data.csv")
sk = SynthKit(seed=42)
result = sk.generate(original, "template.yaml")

report = result.quality_report(original)
# Per-column: mean, std, mean_diff_pct
print(report['per_column'])
# Overall: correlation matrix MAE
print(report['overall']['correlation_mae'])
```

### 4. Custom Anonymization Types

```python
from synthkit import Anonymizer

# Register via classmethod
Anonymizer.register('employee_id', lambda: f"EMP-{__import__('random').randint(1000, 9999)}")

# Or via decorator
@Anonymizer.register_type('department_code')
def gen_dept():
    import random
    return random.choice(['ENG', 'MKT', 'FIN', 'OPS'])
```

### 5. Template Examples

**Basic template** — methods are specified inline and normalized automatically:
```yaml
target_rows: 5000
default_action: keep
actions:
  "*_id": anonymize:unique_id
  "*name*": anonymize:name
  "*email*": anonymize:email
  age: synthesize:gaussian
  income: synthesize:gaussian
  state: keep
```

**Template-level synthesis method** — use bare `synthesize` with a global method:
```yaml
target_rows: 5000
synthesis_method: ctgan
default_action: keep
actions:
  "*_id": anonymize:unique_id
  "*name*": anonymize:name
  age: synthesize
  income: synthesize
  state: keep
```

**For large datasets (100+ columns)**:
```yaml
target_rows: 5000
synthesis_method: gaussian
default_action: synthesize
actions:
  "*_id": anonymize:unique_id
  "*name*": anonymize:name
  "*email*": anonymize:email
  "*ssn*": anonymize:ssn
  status: keep
  category: keep
```

**Key features**:
- **`synthesis_method`**: Set the method once at template level instead of repeating per-column
- **`default_action`**: Handles undefined columns automatically
- **Wildcard patterns**: `*_id`, `*name*`, `user_*` for bulk actions
- **Unique ID generation**: `anonymize:unique_id` creates sequential numbers
- Mixed synthesis methods in the same template are disallowed (use one method globally)

## Anonymization Types

SynthKit supports 20+ anonymization types via Faker:

- `name`, `first_name`, `last_name`
- `email`, `phone`, `address`
- `city`, `state`, `zipcode`, `country`
- `ssn`, `credit_card`
- `company`, `job`
- `url`, `ipv4`
- `date`, `datetime`
- `text`, `sentence`, `word`
- `unique_id` (generates sequential numbers: 1, 2, 3, ...)

Custom types can be added via `Anonymizer.register()` or `@Anonymizer.register_type()`.

View all types: `synthkit list-anonymizers`

## Synthesis Methods

SynthKit supports multiple synthesis approaches via the SDV (Synthetic Data Vault) library:

### Statistical Methods
- **`gaussian`** (default): Gaussian Copula model
  - Fast and reliable for continuous data with correlations
  - Good baseline choice for most datasets
  - Works well with mixed data types

### Deep Learning Methods
- **`ctgan`**: Conditional Tabular GAN
  - Deep learning approach using Generative Adversarial Networks
  - Excellent for complex data patterns and mixed data types
  - Handles categorical data very well
  - Longer training time but high-quality results

- **`tvae`**: Tabular Variational AutoEncoder
  - Variational autoencoder approach for tabular data
  - Good for high-dimensional datasets
  - Faster than CTGAN while maintaining quality

### Hybrid Methods
- **`copulagan`**: Copula GAN
  - Combines copula modeling with GAN training
  - Balances speed and quality
  - Good for datasets with complex dependencies

**Aliases**: `copula` (for gaussian), `gan` (for ctgan), `vae` (for tvae)

View all methods: `synthkit list-synthesizers`

## Architecture

```
synthkit/
  __init__.py          # Public API exports
  synthkit.py          # SynthKit orchestrator
  processors.py        # DataProcessor — correlation-preserving pipeline
  anonymizers.py       # Anonymizer with plugin registry
  template.py          # Template dataclass + TemplateParser
  pattern_matcher.py   # Wildcard pattern expansion
  io.py                # DataIO — load/save CSV, JSON, Excel, Parquet
  result.py            # GenerationResult + quality_report()
  cli.py               # Click CLI
```

**Key classes**:
| Class | Purpose |
|---|---|
| `SynthKit` | Main entry point — `generate()`, `create_template()`, `get_column_info()` |
| `GenerationResult` | Structured output — `.data`, `.columns_dropped`, `.quality_report()`, etc. |
| `DataProcessor` | Core pipeline — categorize, synthesize all columns together, post-process anonymization |
| `DataIO` | Static I/O methods — `load_data()`, `save_data()` |
| `Anonymizer` | Faker-based anonymization with plugin registry |
| `Template` / `TemplateParser` | Template schema with `synthesis_method` field |

## CLI Commands

- `synthkit generate <data> <template>` - Generate synthetic data
- `synthkit create-template <data>` - Create template from data
- `synthkit info <data>` - Show data column information
- `synthkit list-anonymizers` - List available anonymization types
- `synthkit list-synthesizers` - List available synthesis methods with descriptions

## Development

### Setup

```bash
git clone <repo-url>
cd synthkit
pip install -e ".[dev]"
```

### Testing

```bash
pytest
```

### Linting

```bash
black synthkit tests
isort synthkit tests
flake8 synthkit tests
mypy synthkit
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [SDV](https://github.com/sdv-dev/SDV) - Synthetic Data Vault for data synthesis
- [Faker](https://github.com/joke2k/faker) - For data anonymization
- [Click](https://github.com/pallets/click) - For the command-line interface
