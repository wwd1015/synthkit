Installation
============

Requirements
------------

SynthKit requires Python 3.11 or later and the following dependencies:

* pandas >= 1.3.0
* pyyaml >= 6.0
* faker >= 18.0.0
* sdv >= 1.0.0, < 2.0.0
* click >= 8.0.0
* numpy >= 1.20.0

Installation Methods
--------------------

From Internal Artifactory (Recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Configure pip to use your internal artifactory
   pip install synthkit --index-url https://your-artifactory.company.com/api/pypi/pypi/simple/

   # Or with pip.conf configuration
   pip install synthkit

From GitHub Enterprise
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Install directly from GitHub repository
   pip install git+https://github.enterprise.com/your-org/synthkit.git

   # Install specific version/branch
   pip install git+https://github.enterprise.com/your-org/synthkit.git@v0.1.0
   pip install git+https://github.enterprise.com/your-org/synthkit.git@main

   # For development with SSH
   pip install git+ssh://git@github.enterprise.com/your-org/synthkit.git

From Source
~~~~~~~~~~~

.. code-block:: bash

   git clone https://github.enterprise.com/your-org/synthkit.git
   cd synthkit
   pip install -e .

Development Installation
~~~~~~~~~~~~~~~~~~~~~~~~

For development, install with development dependencies:

.. code-block:: bash

   git clone https://github.enterprise.com/your-org/synthkit.git
   cd synthkit
   pip install -e ".[dev,docs]"

Verification
------------

Verify your installation by running:

.. code-block:: bash

   synthkit --version

Or in Python:

.. code-block:: python

   import synthkit
   print(synthkit.__version__)

Optional Dependencies
---------------------

For development:

.. code-block:: bash

   pip install "synthkit[dev]"

This includes:
* pytest >= 7.0.0
* pytest-cov >= 4.0.0
* black >= 22.0.0
* isort >= 5.0.0
* flake8 >= 5.0.0
* mypy >= 1.0.0

For documentation:

.. code-block:: bash

   pip install "synthkit[docs]"

This includes:
* sphinx >= 5.0.0
* sphinx-rtd-theme >= 1.0.0
* sphinx-autodoc-typehints >= 1.19.0
* myst-parser >= 0.18.0

Troubleshooting
---------------

Common Issues
~~~~~~~~~~~~~

**ImportError with SDV**

If you encounter issues with SDV installation, try:

.. code-block:: bash

   pip install --upgrade pip setuptools wheel
   pip install synthkit

**Memory Issues**

For large datasets, you may need to increase available memory:

.. code-block:: python

   import os
   os.environ['OMP_NUM_THREADS'] = '1'  # Limit OpenMP threads
   
   from synthkit import SynthKit
   # Your code here

**Performance Optimization**

For better performance with deep learning models:

1. Install with CUDA support (if available):

.. code-block:: bash

   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

2. Use smaller datasets for prototyping
3. Consider using 'gaussian' method for faster synthesis