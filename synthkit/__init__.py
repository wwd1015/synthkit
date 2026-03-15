"""
SynthKit - Template-driven synthetic data generation
"""

from .synthkit import SynthKit
from .template import TemplateParser, Template
from .processors import DataProcessor
from .anonymizers import Anonymizer
from .io import DataIO
from .result import GenerationResult

__version__ = "0.2.0"
__all__ = [
    "SynthKit",
    "TemplateParser",
    "Template",
    "DataProcessor",
    "Anonymizer",
    "DataIO",
    "GenerationResult",
]
