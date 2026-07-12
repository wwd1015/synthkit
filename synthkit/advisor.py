"""
Automatic template suggestion driven by NPI metadata and heuristics

``SynthesisAdvisor`` inspects a DataFrame together with (optional) dataset
metadata from the internal catalog API and recommends a template action for
every column:

- direct identifiers  -> anonymize:<type> (never fed to the synthesizer)
- quasi identifiers   -> anonymize when a fake type exists, else synthesize
- sensitive values    -> synthesize (distribution preserved, values not real)
- non-NPI columns     -> keep

Columns without API metadata fall back to column-name patterns, then to
dtype/cardinality heuristics.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .anonymizers import Anonymizer
from .metadata import DatasetMetadata, NPIClassification
from .template import Template

logger = logging.getLogger(__name__)

# Suggestion sources, in decreasing order of confidence
SOURCE_API = "api_metadata"
SOURCE_NAME = "name_heuristic"
SOURCE_DTYPE = "dtype_heuristic"

_CONFIDENCE_BY_SOURCE = {
    SOURCE_API: "high",
    SOURCE_NAME: "medium",
    SOURCE_DTYPE: "low",
}


@dataclass
class ColumnSuggestion:
    """A recommended template action for one column"""

    column: str
    action: str  # 'drop', 'keep', 'synthesize', or 'anonymize:<type>'
    npi_classification: NPIClassification
    reason: str
    source: str  # SOURCE_API, SOURCE_NAME, or SOURCE_DTYPE

    @property
    def confidence(self) -> str:
        """Confidence level derived from the suggestion source"""
        return _CONFIDENCE_BY_SOURCE.get(self.source, "low")

    def to_dict(self) -> Dict[str, str]:
        """Serialize to a plain dictionary"""
        return {
            "column": self.column,
            "action": self.action,
            "npi_classification": self.npi_classification.value,
            "reason": self.reason,
            "source": self.source,
            "confidence": self.confidence,
        }


@dataclass
class SuggestionResult:
    """Output of SynthKit.suggest_template()"""

    template: Template
    suggestions: List[ColumnSuggestion]
    metadata: Optional[DatasetMetadata] = None
    method_reason: str = ""

    @property
    def synthesis_method(self) -> str:
        """The recommended (or explicitly chosen) synthesis method"""
        return self.template.synthesis_method

    @property
    def columns_to_synthesize(self) -> List[str]:
        """Columns recommended for synthesis"""
        return [s.column for s in self.suggestions if s.action == "synthesize"]

    @property
    def columns_to_anonymize(self) -> List[str]:
        """Columns recommended for anonymization"""
        return [s.column for s in self.suggestions if s.action.startswith("anonymize:")]

    def summary_frame(self) -> pd.DataFrame:
        """Suggestions as a DataFrame for display"""
        return pd.DataFrame([s.to_dict() for s in self.suggestions])


# Column-name patterns: (regex, npi_classification, anonymize_type or None).
# Order matters — the first match wins. A None anonymize_type means the
# column should be synthesized rather than replaced with fake values.
_NAME_PATTERNS: List[Tuple[str, NPIClassification, Optional[str]]] = [
    (r"ssn|social[_ ]?security", NPIClassification.DIRECT_IDENTIFIER, "ssn"),
    (r"credit[_ ]?card|card[_ ]?(number|num)", NPIClassification.DIRECT_IDENTIFIER, "credit_card"),
    (r"e[-_ ]?mail", NPIClassification.DIRECT_IDENTIFIER, "email"),
    (r"phone|mobile|fax", NPIClassification.DIRECT_IDENTIFIER, "phone"),
    (r"first[_ ]?name", NPIClassification.DIRECT_IDENTIFIER, "first_name"),
    (r"last[_ ]?name|surname", NPIClassification.DIRECT_IDENTIFIER, "last_name"),
    (r"(full[_ ]?name|customer[_ ]?name|user[_ ]?name|(^|_)name($|_))",
     NPIClassification.DIRECT_IDENTIFIER, "name"),
    (r"address|street", NPIClassification.DIRECT_IDENTIFIER, "address"),
    (r"ip[_ ]?(addr|address)|ipv4", NPIClassification.DIRECT_IDENTIFIER, "ipv4"),
    (r"((^|_)id($|_)|uuid|guid|account[_ ]?(number|num))",
     NPIClassification.DIRECT_IDENTIFIER, "unique_id"),
    (r"zip|postal", NPIClassification.QUASI_IDENTIFIER, "zipcode"),
    (r"city", NPIClassification.QUASI_IDENTIFIER, "city"),
    (r"(birth|dob)", NPIClassification.QUASI_IDENTIFIER, "date"),
    (r"(^|_)age($|_)", NPIClassification.QUASI_IDENTIFIER, None),
    (r"gender|(^|_)sex($|_)|race|ethnicity", NPIClassification.QUASI_IDENTIFIER, None),
    (r"salary|income|balance|revenue|(^|_)amount($|_)|net[_ ]?worth",
     NPIClassification.SENSITIVE, None),
    (r"credit[_ ]?score", NPIClassification.SENSITIVE, None),
    (r"diagnosis|medical|health", NPIClassification.SENSITIVE, None),
]

# Uniqueness ratio above which an unclassified string column is treated as
# a probable identifier
_IDENTIFIER_UNIQUENESS_THRESHOLD = 0.9

# Thresholds for synthesis method recommendation
_WIDE_DATASET_COLUMNS = 50   # above this many synthesized columns -> tvae
_DEEP_LEARNING_MIN_ROWS = 5000  # ctgan/tvae need enough rows to train well
_CATEGORICAL_HEAVY_SHARE = 0.5  # share of categorical synth columns -> ctgan


class SynthesisAdvisor:
    """Suggests per-column template actions from NPI metadata and heuristics"""

    def __init__(self, anonymizer: Optional[Anonymizer] = None):
        self._supported_fake_types = set(
            (anonymizer or Anonymizer()).get_supported_types()
        )
        self._name_patterns = [
            (re.compile(pattern, re.IGNORECASE), classification, fake_type)
            for pattern, classification, fake_type in _NAME_PATTERNS
        ]

    def suggest(
        self,
        df: pd.DataFrame,
        metadata: Optional[DatasetMetadata] = None,
    ) -> List[ColumnSuggestion]:
        """Recommend a template action for every column in the DataFrame"""
        suggestions = []
        for column in df.columns:
            col_meta = metadata.column(column) if metadata else None
            if col_meta and col_meta.npi_classification != NPIClassification.UNKNOWN:
                suggestion = self._suggest_from_metadata(df[column], col_meta)
            else:
                suggestion = self._suggest_from_name(df[column])
                if suggestion is None:
                    suggestion = self._suggest_from_dtype(df[column])
            suggestions.append(suggestion)
        return suggestions

    def recommend_method(
        self,
        df: pd.DataFrame,
        suggestions: List[ColumnSuggestion],
    ) -> Tuple[str, str]:
        """Recommend a synthesis method for the columns marked 'synthesize'

        Returns:
            (method, reason) — e.g. ('gaussian', 'mostly numeric columns...')
        """
        synth_cols = [s.column for s in suggestions if s.action == "synthesize"]
        if not synth_cols:
            return "gaussian", "No columns to synthesize — default method"

        n_rows = len(df)
        categorical = [
            c for c in synth_cols
            if not pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_datetime64_any_dtype(df[c])
        ]
        categorical_share = len(categorical) / len(synth_cols)

        if len(synth_cols) > _WIDE_DATASET_COLUMNS and n_rows >= _DEEP_LEARNING_MIN_ROWS:
            return "tvae", (
                f"{len(synth_cols)} columns to synthesize — TVAE handles "
                "high-dimensional data faster than CTGAN"
            )
        if categorical_share >= _CATEGORICAL_HEAVY_SHARE and n_rows >= _DEEP_LEARNING_MIN_ROWS:
            return "ctgan", (
                f"{categorical_share:.0%} of synthesized columns are "
                "categorical and there are enough rows to train a GAN — "
                "CTGAN models categorical data best"
            )
        return "gaussian", (
            "Mostly numeric columns or a small dataset — Gaussian Copula is "
            "fast, reliable, and preserves correlations"
        )

    def build_template(
        self,
        suggestions: List[ColumnSuggestion],
        target_rows: int = 1000,
        synthesis_method: str = "gaussian",
    ) -> Template:
        """Turn suggestions into a validated SynthKit template"""
        template = Template(
            target_rows=target_rows,
            actions={s.column: s.action for s in suggestions},
            default_action="keep",
            synthesis_method=synthesis_method,
        )
        template.validate()
        return template

    def _anonymize_action(self, fake_type: Optional[str]) -> Optional[str]:
        """Return an anonymize action if the fake type is supported"""
        if fake_type and fake_type in self._supported_fake_types:
            return f"anonymize:{fake_type}"
        return None

    def _suggest_from_metadata(
        self, series: pd.Series, col_meta
    ) -> ColumnSuggestion:
        """Suggest an action using the column's API NPI classification"""
        classification = col_meta.npi_classification
        anonymize = self._anonymize_action(col_meta.npi_type)

        if classification == NPIClassification.DIRECT_IDENTIFIER:
            # Never expose or synthesize direct identifiers; drop when no
            # suitable fake type exists.
            action = anonymize or "drop"
            reason = (
                f"Catalog classifies '{series.name}' as a direct identifier"
                + ("" if anonymize else " and no fake type is available")
            )
        elif classification == NPIClassification.QUASI_IDENTIFIER:
            action = anonymize or "synthesize"
            reason = (
                f"Catalog classifies '{series.name}' as a quasi-identifier"
            )
        elif classification == NPIClassification.SENSITIVE:
            action = "synthesize"
            reason = (
                f"Catalog classifies '{series.name}' as sensitive — synthesis "
                "preserves its distribution without exposing real values"
            )
        else:  # NON_NPI
            action = "keep"
            reason = f"Catalog classifies '{series.name}' as non-NPI"

        return ColumnSuggestion(
            column=str(series.name),
            action=action,
            npi_classification=classification,
            reason=reason,
            source=SOURCE_API,
        )

    def _suggest_from_name(self, series: pd.Series) -> Optional[ColumnSuggestion]:
        """Suggest an action by matching the column name against NPI patterns"""
        name = str(series.name)
        for pattern, classification, fake_type in self._name_patterns:
            if not pattern.search(name):
                continue
            anonymize = self._anonymize_action(fake_type)
            if classification == NPIClassification.DIRECT_IDENTIFIER:
                action = anonymize or "drop"
            elif classification == NPIClassification.SENSITIVE:
                action = "synthesize"
            else:  # QUASI_IDENTIFIER
                action = anonymize or "synthesize"
            return ColumnSuggestion(
                column=name,
                action=action,
                npi_classification=classification,
                reason=(
                    f"Column name matches NPI pattern '{pattern.pattern}' "
                    f"({classification.value})"
                ),
                source=SOURCE_NAME,
            )
        return None

    def _suggest_from_dtype(self, series: pd.Series) -> ColumnSuggestion:
        """Fallback suggestion from dtype and cardinality"""
        name = str(series.name)

        if pd.api.types.is_bool_dtype(series):
            return ColumnSuggestion(
                column=name,
                action="keep",
                npi_classification=NPIClassification.UNKNOWN,
                reason="Boolean column with no NPI signal",
                source=SOURCE_DTYPE,
            )

        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            return ColumnSuggestion(
                column=name,
                action="synthesize",
                npi_classification=NPIClassification.UNKNOWN,
                reason=(
                    "Numeric/datetime column — synthesis preserves its "
                    "distribution and correlations"
                ),
                source=SOURCE_DTYPE,
            )

        non_null = series.dropna()
        uniqueness = non_null.nunique() / len(non_null) if len(non_null) else 0.0
        if uniqueness >= _IDENTIFIER_UNIQUENESS_THRESHOLD:
            return ColumnSuggestion(
                column=name,
                action="anonymize:unique_id",
                npi_classification=NPIClassification.QUASI_IDENTIFIER,
                reason=(
                    f"String column with {uniqueness:.0%} unique values — "
                    "likely an identifier"
                ),
                source=SOURCE_DTYPE,
            )

        return ColumnSuggestion(
            column=name,
            action="keep",
            npi_classification=NPIClassification.UNKNOWN,
            reason="Low-cardinality categorical column with no NPI signal",
            source=SOURCE_DTYPE,
        )
