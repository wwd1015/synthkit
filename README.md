# SynthKit

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Template-driven synthetic data generation with anonymization and synthesis capabilities.

## 🚀 Features

- **Template-based configuration**: Define data transformations using simple YAML/JSON templates
- **Multiple data actions**:
  - `drop`: Remove columns from output
  - `keep`: Preserve columns as-is
  - `anonymize:<type>`: Replace with realistic fake data using Faker
  - `synthesize:<method>`: Generate statistically similar synthetic data using SDV
- **Multiple data formats**: Support for CSV, JSON, Excel, and Parquet files
- **Command-line interface**: Easy-to-use CLI for common tasks
- **Programmatic API**: Python API for integration into existing workflows
- **Reproducible**: Seed support for consistent results
- **Extensible**: Modular design for easy extension

## 📦 Installation

### From Internal Artifactory

```bash
# Configure pip to use your internal artifactory
pip install synthkit --index-url https://your-artifactory.company.com/api/pypi/pypi/simple/

# Or with pip.conf configuration
pip install synthkit
```

### Using Requirements File

```bash
# Install from requirements.txt
pip install -r requirements.txt

# For development with all dependencies
pip install -r requirements-dev.txt
```

### From GitHub Enterprise

```bash
# Install directly from GitHub repository
pip install git+https://github.enterprise.com/your-org/synthkit.git

# Install specific version/branch
pip install git+https://github.enterprise.com/your-org/synthkit.git@v0.1.0
pip install git+https://github.enterprise.com/your-org/synthkit.git@main

# For development with SSH
pip install git+ssh://git@github.enterprise.com/your-org/synthkit.git
```

### Local Development

```bash
# Clone and install in development mode
git clone https://github.enterprise.com/your-org/synthkit.git
cd synthkit
pip install -e .

# Or with development dependencies
pip install -e ".[dev]"
```

## ⚡ Quick Start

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
import pandas as pd

# Initialize with optional seed for reproducibility
synthkit = SynthKit(seed=42)

# Generate from files
synthetic_data = synthkit.generate(
    data_source="data.csv",
    template="template.yaml",
    output_path="synthetic_output.csv"
)

# Generate from DataFrame directly
df = pd.read_csv("data.csv")
template_dict = {
    "target_rows": 1000,
    "actions": {
        "name": "anonymize:name",
        "income": "synthesize:ctgan",
        "state": "keep"
    }
}
synthetic_data = synthkit.generate(
    data_source=df,  # DataFrame input
    template=template_dict
)
```

### 3. Template Example

```yaml
target_rows: 5000
default_action: keep          # Default for columns not listed below
actions:
  "*_id": anonymize:unique_id # Generate sequential IDs (1, 2, 3, ...)
  "*name*": anonymize:name    # Anonymize all name columns
  "*email*": anonymize:email  # Anonymize all email columns  
  "*phone*": anonymize:phone  # Anonymize all phone columns
  age: synthesize:gaussian    # Model age distribution (fast)
  income: synthesize:ctgan    # Learn income distribution using deep learning (high quality)
  state: keep                 # Keep state values as-is
```

**For Large Datasets (100+ Columns)**:
```yaml
target_rows: 5000
default_action: synthesize:gaussian  # Synthesize most columns
actions:
  "*_id": anonymize:unique_id         # Generate unique IDs (1, 2, 3, ...)
  "*name*": anonymize:name            # Anonymize all name fields  
  "*email*": anonymize:email          # Anonymize all email fields
  "*ssn*": anonymize:ssn             # Anonymize SSNs
  status: keep                        # Keep specific columns as-is
  category: keep
```

**Key Features**:
- **`default_action`**: Handles undefined columns automatically
- **Wildcard patterns**: `*_id`, `*name*`, `user_*` for bulk actions
- **Unique ID generation**: `anonymize:unique_id` creates sequential numbers
- **No need to define every column individually**

## 🎭 Anonymization Types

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

View all types: `synthkit list-anonymizers`

## 🧠 Synthesis Methods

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

## 📚 Examples

See the `examples/` directory for complete usage examples including:
- Sample data generation (no external files required)
- Python usage examples
- Different synthesis scenarios
- Privacy-focused templates
- Method comparisons

## 🛠️ CLI Commands

- `synthkit generate <data> <template>` - Generate synthetic data
- `synthkit create-template <data>` - Create template from data
- `synthkit info <data>` - Show data column information  
- `synthkit list-anonymizers` - List available anonymization types
- `synthkit list-synthesizers` - List available synthesis methods with descriptions

## 📖 Documentation

Build documentation locally:

```bash
pip install -e ".[docs]"
cd docs
make html
# Open docs/_build/html/index.html in your browser
```

## 🧪 Development

### Setup

```bash
git clone https://github.enterprise.com/your-org/synthkit.git
cd synthkit
pip install -e ".[dev]"
```

### Testing

```bash
pytest
```

### Linting

```bash
black synthkit tests examples
isort synthkit tests examples
flake8 synthkit tests examples
mypy synthkit
```

### Documentation

```bash
cd docs
make html
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [SDV](https://github.com/sdv-dev/SDV) - Synthetic Data Vault for data synthesis
- [Faker](https://github.com/joke2k/faker) - For data anonymization
- [Click](https://github.com/pallets/click) - For the command-line interface

## 🔗 Links

- [Source Code](https://github.enterprise.com/your-org/synthkit)
- [Issue Tracker](https://github.enterprise.com/your-org/synthkit/issues)
- [Internal Documentation](https://your-company-docs.com/synthkit)