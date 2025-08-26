Quick Start Guide
=================

This guide will get you up and running with SynthKit in minutes.

Installation
------------

Install SynthKit using pip:

.. code-block:: bash

   pip install synthkit

Basic Usage
-----------

Here's a simple example to get started:

.. code-block:: python

   from synthkit import SynthKit
   import pandas as pd

   # Create sample data
   data = pd.DataFrame({
       'name': ['John Doe', 'Jane Smith', 'Bob Johnson'],
       'email': ['john@example.com', 'jane@example.com', 'bob@example.com'],
       'age': [25, 30, 35],
       'salary': [50000, 60000, 70000]
   })

   # Initialize SynthKit
   synthkit = SynthKit(seed=42)

   # Define what to do with each column
   template = {
       "target_rows": 100,
       "actions": {
           "name": "anonymize:name",      # Replace with fake names
           "email": "anonymize:email",    # Replace with fake emails
           "age": "synthesize:gaussian",  # Generate similar ages
           "salary": "synthesize:ctgan"   # Use deep learning for salary
       }
   }

   # Generate synthetic data
   synthetic_data = synthkit.generate(data, template)
   print(f"Generated {len(synthetic_data)} synthetic records")

Command Line Usage
------------------

SynthKit also provides a command-line interface:

.. code-block:: bash

   # Get information about your data
   synthkit info data.csv

   # Create a template from your data
   synthkit create-template data.csv --output template.yaml

   # Generate synthetic data
   synthkit generate data.csv template.yaml --output synthetic.csv

Template Format
---------------

Templates define how to transform your data. Here's the structure:

.. code-block:: yaml

   target_rows: 1000  # How many rows to generate
   actions:
     column_name: action_type

**Available Actions:**

* ``drop`` - Remove the column from output
* ``keep`` - Keep the column as-is (optionally shuffle)
* ``anonymize:<type>`` - Replace with fake data
* ``synthesize:<method>`` - Generate statistically similar data

**Anonymization Types:**

* ``name``, ``email``, ``phone``, ``address``
* ``company``, ``job``, ``city``, ``state``
* ``date``, ``text``, ``url``, ``ipv4``
* And many more! See :doc:`anonymization` for the full list

**Synthesis Methods:**

* ``gaussian`` - Fast statistical method (default)
* ``ctgan`` - Deep learning with GANs
* ``tvae`` - Variational autoencoder
* ``copulagan`` - Hybrid approach

Next Steps
----------

* Explore :doc:`templates` for advanced template configurations
* Learn about :doc:`synthesis_methods` to choose the right approach
* Check out :doc:`examples` for real-world use cases
* Review the :doc:`api/synthkit` for programmatic usage