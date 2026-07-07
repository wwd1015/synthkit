"""
SynthKit - Template-driven synthetic data generation
"""

from .synthkit import SynthKit
from .template import TemplateParser, Template
from .processors import DataProcessor
from .anonymizers import Anonymizer
from .io import DataIO
from .result import GenerationResult
from .metadata import ColumnMetadata, DatasetMetadata, NPIClassification
from .metadata_client import (
    InternalAPIClient,
    MetadataClient,
    MetadataClientError,
    PlaceholderMetadataClient,
    get_metadata_client,
)
from .advisor import ColumnSuggestion, SuggestionResult, SynthesisAdvisor

__version__ = "0.3.0"
__all__ = [
    "SynthKit",
    "TemplateParser",
    "Template",
    "DataProcessor",
    "Anonymizer",
    "DataIO",
    "GenerationResult",
    "ColumnMetadata",
    "DatasetMetadata",
    "NPIClassification",
    "MetadataClient",
    "MetadataClientError",
    "InternalAPIClient",
    "PlaceholderMetadataClient",
    "get_metadata_client",
    "ColumnSuggestion",
    "SuggestionResult",
    "SynthesisAdvisor",
]
