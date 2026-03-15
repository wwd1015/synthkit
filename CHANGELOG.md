# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-03-15

### Fixed
- **Correlation preservation (P0)**: Rewrote synthesis pipeline to feed ALL remaining columns to SDV together, then post-process anonymized columns with Faker. Previously, non-synthesized columns were independently sampled and concatenated, silently destroying inter-column correlations.
- **Global RNG mutation (P0)**: Replaced `np.random.seed(seed)` with isolated `np.random.default_rng(seed)` — no more global state side effects.
- **Pattern matcher regex escaping (P0)**: Column names containing regex metacharacters (`.`, `+`, `(`, etc.) are now properly escaped before wildcard expansion.
- **`create_template` producing empty actions (P0)**: Now generates explicit `{col: default_action}` for all columns instead of an empty dict.
- **Synthesis fallback exception handling**: Catches specific exception types (`RuntimeError`, `ValueError`, `TypeError`) instead of bare `Exception`.

### Added
- **`GenerationResult`** return type: `generate()` and `process_data()` now return a structured result with `.data`, `.columns_dropped`, `.columns_anonymized`, `.columns_synthesized`, `.synthesis_method`, `.fallback_used`, and DataFrame-like access (`len()`, `[]`, `iter()`, `.columns`, `.shape`).
- **`quality_report(original)`**: Method on `GenerationResult` that computes per-column mean/std comparison, mean_diff_pct, and overall correlation matrix MAE.
- **`DataIO` class** (`synthkit/io.py`): Separated I/O into static methods, removed from `DataProcessor`.
- **`synthesis_method` template field**: Set the synthesis method once at the template level. `synthesize:<method>` actions are normalized to bare `synthesize` during validation. Mixed methods in the same template raise an error.
- **Anonymizer plugin registry**: `Anonymizer.register(name, func)` classmethod and `@Anonymizer.register_type(name)` decorator for custom anonymization types.
- **Unmatched template column warnings**: Non-pattern template keys not found in the DataFrame now emit a `logger.warning`.
- **Lazy SDV imports**: SDV is only imported when synthesis is actually needed, improving startup time.
- **Logging**: All `print()` calls replaced with `logging.getLogger(__name__)` — `logger.warning()` for errors, `logger.info()` for status messages.
- New test files: `test_io.py`, `test_result.py`, `test_pattern_matcher.py`

### Changed
- `SynthKit.generate()` returns `GenerationResult` instead of `pd.DataFrame`
- `DataProcessor.process_data()` returns `GenerationResult` instead of `pd.DataFrame`
- `SynthKit` uses `DataIO` for file I/O instead of `DataProcessor.load_data()`/`save_data()`
- Template validation now accepts bare `synthesize` as a valid action
- Anonymizer map is built once in `__init__` (cached) instead of on every `anonymize_value()` call
- Anonymizer uses `hasattr` checks for locale-dependent Faker methods (e.g., `state` unavailable in `en_GB`)
- `__init__.py` exports `DataIO` and `GenerationResult`

### Removed
- `DataProcessor.load_data()` and `DataProcessor.save_data()` (moved to `DataIO`)
- `DataProcessor._synthesize_data()` and `DataProcessor._generate_synthetic_columns()` (replaced by `_synthesize_full()`)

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
