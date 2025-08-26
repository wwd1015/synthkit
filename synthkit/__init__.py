"""
SynthKit - Template-driven synthetic data generation
"""

from .synthkit import SynthKit
from .template import TemplateParser, Template
from .processors import DataProcessor
from .anonymizers import Anonymizer

__version__ = "0.1.0"
__all__ = ["SynthKit", "TemplateParser", "Template", "DataProcessor", "Anonymizer"]