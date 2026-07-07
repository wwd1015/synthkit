SynthKit Documentation
======================

.. image:: https://img.shields.io/pypi/v/synthkit.svg
   :target: https://pypi.org/project/synthkit/
   :alt: PyPI version

.. image:: https://img.shields.io/pypi/pyversions/synthkit.svg
   :target: https://pypi.org/project/synthkit/
   :alt: Python versions

.. image:: https://img.shields.io/github/license/synthkit/synthkit.svg
   :target: https://github.com/synthkit/synthkit/blob/main/LICENSE
   :alt: License

SynthKit is a powerful, template-driven synthetic data generation library that combines anonymization and statistical synthesis capabilities. It provides an easy-to-use interface for creating realistic synthetic datasets while protecting sensitive information.

Key Features
------------

* **Template-based configuration**: Define data transformations using simple YAML/JSON templates
* **Multiple data actions**: Drop, keep, anonymize, and synthesize columns with fine-grained control
* **Advanced anonymization**: 20+ anonymization types using the Faker library
* **Statistical synthesis**: Multiple synthesis methods via SDV (Synthetic Data Vault)
* **Multiple formats**: Support for CSV, JSON, Excel, and Parquet files
* **Command-line interface**: Easy-to-use CLI for common tasks
* **Python API**: Full programmatic access for integration into existing workflows

Quick Start
-----------

Installation
~~~~~~~~~~~~

.. code-block:: bash

   pip install synthkit

Basic Usage
~~~~~~~~~~~

.. code-block:: python

   from synthkit import SynthKit
   import pandas as pd

   # Initialize SynthKit
   synthkit = SynthKit(seed=42)

   # Create sample data
   df = pd.DataFrame({
       'name': ['John Doe', 'Jane Smith', 'Bob Johnson'],
       'email': ['john@example.com', 'jane@example.com', 'bob@example.com'],
       'age': [25, 30, 35],
       'salary': [50000, 60000, 70000]
   })

   # Define template
   template = {
       "target_rows": 100,
       "actions": {
           "name": "anonymize:name",
           "email": "anonymize:email", 
           "age": "synthesize:gaussian",
           "salary": "synthesize:ctgan"
       }
   }

   # Generate synthetic data
   synthetic_data = synthkit.generate(df, template)
   print(f"Generated {len(synthetic_data)} synthetic records")

Table of Contents
-----------------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   templates
   synthesis_methods
   anonymization
   cli_reference
   examples

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/synthkit
   api/template
   api/processors
   api/anonymizers
   api/metadata
   api/advisor
   api/cli

.. toctree::
   :maxdepth: 1
   :caption: Development

   contributing
   changelog

Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex` 
* :ref:`search`