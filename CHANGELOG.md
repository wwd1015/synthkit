# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-08-26

### Added
- Initial release of SynthKit
- Template-driven synthetic data generation
- Support for YAML and JSON template formats
- Multiple data actions: drop, keep, anonymize, synthesize
- 20+ anonymization types using Faker library
- 4 synthesis methods via SDV: Gaussian Copula, CTGAN, TVAE, CopulaGAN
- Support for CSV, JSON, Excel, and Parquet file formats
- Command-line interface with 5 commands
- Full Python API for programmatic access
- Comprehensive test suite with pytest
- Sphinx documentation
- Examples with generated data (no external files)
- Type hints and mypy support
- Code formatting with black and isort
- Reproducible results with seed support

### Features
- **Template System**: YAML/JSON configuration files for data transformations
- **Anonymization**: Replace sensitive data with realistic fake data
- **Synthesis**: Generate statistically similar synthetic data using machine learning
- **Multi-format Support**: Read and write multiple data formats
- **CLI Tools**: Easy-to-use command-line interface
- **Reproducibility**: Seed support for consistent results
- **Extensibility**: Modular design for easy extension

### CLI Commands
- `synthkit generate` - Generate synthetic data from template
- `synthkit create-template` - Create template from existing data
- `synthkit info` - Display data column information
- `synthkit list-anonymizers` - List available anonymization types
- `synthkit list-synthesizers` - List available synthesis methods

### Python API
- `SynthKit` - Main class for data generation
- `Template` - Template data structure
- `TemplateParser` - Template file parsing
- `DataProcessor` - Core data processing
- `Anonymizer` - Data anonymization functionality