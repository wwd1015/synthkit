"""
Metadata models for dataset and column-level NPI classification

NPI (Nonpublic Personal Information) classification levels describe how
sensitive a column is, and drive the automatic synthesis suggestions:

- direct_identifier: uniquely identifies a person (SSN, email, full name)
- quasi_identifier:  identifying in combination (zipcode, birth date, gender)
- sensitive:         confidential values that should not be exposed as-is
                     (salary, account balance, health status)
- non_npi:           safe to keep as-is
- unknown:           no classification available — heuristics decide
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class NPIClassification(str, Enum):
    """NPI sensitivity classification for a column"""

    DIRECT_IDENTIFIER = "direct_identifier"
    QUASI_IDENTIFIER = "quasi_identifier"
    SENSITIVE = "sensitive"
    NON_NPI = "non_npi"
    UNKNOWN = "unknown"

    @classmethod
    def from_value(cls, value: Any) -> "NPIClassification":
        """Parse a classification from an API value, defaulting to UNKNOWN"""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
            for member in cls:
                if member.value == normalized:
                    return member
        return cls.UNKNOWN


@dataclass
class ColumnMetadata:
    """Metadata about a single column, typically from the internal catalog API"""

    name: str
    data_type: str = "unknown"
    description: str = ""
    npi_classification: NPIClassification = NPIClassification.UNKNOWN
    npi_type: Optional[str] = None  # semantic type, e.g. 'email', 'ssn', 'name'
    tags: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColumnMetadata":
        """Create ColumnMetadata from an API response dictionary"""
        if "name" not in data:
            raise ValueError("Column metadata must include 'name'")
        return cls(
            name=data["name"],
            data_type=data.get("data_type", data.get("type", "unknown")),
            description=data.get("description", ""),
            npi_classification=NPIClassification.from_value(
                data.get("npi_classification", data.get("classification"))
            ),
            npi_type=data.get("npi_type", data.get("semantic_type")),
            tags=list(data.get("tags", [])),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dictionary"""
        return {
            "name": self.name,
            "data_type": self.data_type,
            "description": self.description,
            "npi_classification": self.npi_classification.value,
            "npi_type": self.npi_type,
            "tags": list(self.tags),
        }


@dataclass
class DatasetMetadata:
    """Metadata about a dataset from the internal catalog API"""

    dataset_id: str
    name: str = ""
    description: str = ""
    columns: List[ColumnMetadata] = field(default_factory=list)
    source: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetMetadata":
        """Create DatasetMetadata from an API response dictionary"""
        if "dataset_id" not in data and "id" not in data:
            raise ValueError("Dataset metadata must include 'dataset_id' or 'id'")
        return cls(
            dataset_id=data.get("dataset_id", data.get("id", "")),
            name=data.get("name", ""),
            description=data.get("description", ""),
            columns=[ColumnMetadata.from_dict(c) for c in data.get("columns", [])],
            source=data.get("source", ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dictionary"""
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "description": self.description,
            "columns": [c.to_dict() for c in self.columns],
            "source": self.source,
        }

    def column(self, name: str) -> Optional[ColumnMetadata]:
        """Look up column metadata by name (case-insensitive)"""
        lowered = name.lower()
        for col in self.columns:
            if col.name.lower() == lowered:
                return col
        return None
