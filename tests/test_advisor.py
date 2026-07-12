"""
Tests for the NPI-aware synthesis advisor
"""

import pandas as pd
import pytest

from synthkit.advisor import (
    SOURCE_API,
    SOURCE_DTYPE,
    SOURCE_NAME,
    SynthesisAdvisor,
)
from synthkit.metadata import DatasetMetadata, NPIClassification
from synthkit.metadata_client import PlaceholderMetadataClient
from synthkit.synthkit import SynthKit


@pytest.fixture
def advisor():
    return SynthesisAdvisor()


def suggestions_by_column(suggestions):
    return {s.column: s for s in suggestions}


class TestNameHeuristics:
    """Suggestions driven by column-name patterns"""

    def test_direct_identifiers_anonymized(self, advisor):
        df = pd.DataFrame({
            "ssn": ["1", "2"],
            "email_address": ["a@x.com", "b@x.com"],
            "phone": ["555", "556"],
            "first_name": ["A", "B"],
            "customer_id": ["c1", "c2"],
        })
        by_col = suggestions_by_column(advisor.suggest(df))

        assert by_col["ssn"].action == "anonymize:ssn"
        assert by_col["email_address"].action == "anonymize:email"
        assert by_col["phone"].action == "anonymize:phone"
        assert by_col["first_name"].action == "anonymize:first_name"
        assert by_col["customer_id"].action == "anonymize:unique_id"
        for s in by_col.values():
            assert s.npi_classification == NPIClassification.DIRECT_IDENTIFIER
            assert s.source == SOURCE_NAME
            assert s.confidence == "medium"

    def test_sensitive_columns_synthesized(self, advisor):
        df = pd.DataFrame({
            "annual_income": [1.0, 2.0],
            "account_balance": [10.0, 20.0],
            "credit_score": [700, 650],
        })
        for s in advisor.suggest(df):
            assert s.action == "synthesize"
            assert s.npi_classification == NPIClassification.SENSITIVE

    def test_quasi_identifiers(self, advisor):
        df = pd.DataFrame({
            "zipcode": ["12345", "54321"],
            "birth_date": ["1990-01-01", "1991-02-02"],
            "age": [30, 40],
        })
        by_col = suggestions_by_column(advisor.suggest(df))
        assert by_col["zipcode"].action == "anonymize:zipcode"
        assert by_col["birth_date"].action == "anonymize:date"
        # No fake type for age — synthesize preserves the distribution
        assert by_col["age"].action == "synthesize"


class TestDtypeHeuristics:
    """Fallback suggestions from dtype and cardinality"""

    def test_numeric_synthesized(self, advisor):
        df = pd.DataFrame({"metric_x": [1.5, 2.5, 3.5]})
        s = advisor.suggest(df)[0]
        assert s.action == "synthesize"
        assert s.source == SOURCE_DTYPE
        assert s.confidence == "low"

    def test_bool_kept(self, advisor):
        df = pd.DataFrame({"flag": [True, False, True]})
        assert advisor.suggest(df)[0].action == "keep"

    def test_high_uniqueness_string_flagged_as_identifier(self, advisor):
        df = pd.DataFrame({"token": [f"tok-{i}" for i in range(20)]})
        s = advisor.suggest(df)[0]
        assert s.action == "anonymize:unique_id"
        assert s.npi_classification == NPIClassification.QUASI_IDENTIFIER

    def test_low_cardinality_string_kept(self, advisor):
        df = pd.DataFrame({"tier": ["gold", "silver", "gold", "bronze"] * 5})
        assert advisor.suggest(df)[0].action == "keep"


class TestMetadataDriven:
    """API metadata takes priority over heuristics"""

    def make_metadata(self):
        return DatasetMetadata.from_dict({
            "dataset_id": "d",
            "columns": [
                {"name": "email", "npi_classification": "direct_identifier",
                 "npi_type": "email"},
                {"name": "secret_code", "npi_classification": "direct_identifier"},
                {"name": "zipcode", "npi_classification": "quasi_identifier",
                 "npi_type": "zipcode"},
                {"name": "score", "npi_classification": "sensitive"},
                # Catalog overrides the name heuristic (income -> sensitive)
                {"name": "income_bracket", "npi_classification": "non_npi"},
            ],
        })

    def test_metadata_actions(self, advisor):
        df = pd.DataFrame({
            "email": ["a@x.com"],
            "secret_code": ["s3cr3t"],
            "zipcode": ["12345"],
            "score": [0.5],
            "income_bracket": ["low"],
        })
        by_col = suggestions_by_column(advisor.suggest(df, self.make_metadata()))

        assert by_col["email"].action == "anonymize:email"
        # Direct identifier with no fake type must be dropped, never synthesized
        assert by_col["secret_code"].action == "drop"
        assert by_col["zipcode"].action == "anonymize:zipcode"
        assert by_col["score"].action == "synthesize"
        assert by_col["income_bracket"].action == "keep"
        for s in by_col.values():
            assert s.source == SOURCE_API
            assert s.confidence == "high"

    def test_unknown_classification_falls_back(self, advisor):
        metadata = DatasetMetadata.from_dict({
            "dataset_id": "d",
            "columns": [{"name": "ssn", "npi_classification": "unknown"}],
        })
        df = pd.DataFrame({"ssn": ["1"]})
        s = advisor.suggest(df, metadata)[0]
        assert s.action == "anonymize:ssn"
        assert s.source == SOURCE_NAME


class TestBuildTemplate:
    """Turning suggestions into templates"""

    def test_build_template(self, advisor):
        df = pd.DataFrame({
            "ssn": ["1", "2"],
            "annual_income": [1.0, 2.0],
            "tier": ["a", "a"],
        })
        suggestions = advisor.suggest(df)
        template = advisor.build_template(suggestions, target_rows=500)

        assert template.target_rows == 500
        assert template.actions["ssn"] == "anonymize:ssn"
        assert template.actions["annual_income"] == "synthesize"
        assert template.actions["tier"] == "keep"
        assert template.synthesis_method == "gaussian"


class TestRecommendMethod:
    """Synthesis method recommendation from data shape"""

    def test_numeric_small_dataset_gaussian(self, advisor):
        df = pd.DataFrame({"annual_income": [1.0] * 100,
                           "account_balance": [2.0] * 100})
        method, reason = advisor.recommend_method(df, advisor.suggest(df))
        assert method == "gaussian"
        assert reason

    def test_no_synthesize_columns_gaussian(self, advisor):
        df = pd.DataFrame({"tier": ["a", "b"] * 5})
        method, _ = advisor.recommend_method(df, advisor.suggest(df))
        assert method == "gaussian"

    def test_categorical_heavy_large_dataset_ctgan(self, advisor):
        n = 6000
        df = pd.DataFrame({
            "annual_income": [1.0] * n,
            "diagnosis_a": (["flu", "cold", "none"] * n)[:n],
            "diagnosis_b": (["x", "y", "z"] * n)[:n],
        })
        suggestions = advisor.suggest(df)
        # sanity: the two diagnosis columns are sensitive -> synthesize
        assert sum(s.action == "synthesize" for s in suggestions) == 3
        method, reason = advisor.recommend_method(df, suggestions)
        assert method == "ctgan"
        assert "categorical" in reason

    def test_categorical_heavy_small_dataset_stays_gaussian(self, advisor):
        df = pd.DataFrame({
            "diagnosis_a": ["flu", "cold"] * 10,
            "diagnosis_b": ["x", "y"] * 10,
        })
        method, _ = advisor.recommend_method(df, advisor.suggest(df))
        assert method == "gaussian"

    def test_wide_large_dataset_tvae(self, advisor):
        n = 6000
        df = pd.DataFrame({f"metric_{i}": [1.5] * n for i in range(60)})
        method, reason = advisor.recommend_method(df, advisor.suggest(df))
        assert method == "tvae"
        assert "high-dimensional" in reason


class TestSynthKitSuggestTemplate:
    """End-to-end suggestion through the SynthKit facade"""

    def make_customers_df(self):
        return pd.DataFrame({
            "customer_id": ["c1", "c2"],
            "full_name": ["A B", "C D"],
            "ssn": ["111", "222"],
            "account_balance": [10.0, 20.0],
            "account_type": ["checking", "savings"],
            "notes": ["x", "y"],  # not in catalog -> heuristics
        })

    def test_suggest_with_placeholder_catalog(self):
        sk = SynthKit()
        result = sk.suggest_template(
            self.make_customers_df(),
            dataset_id="customers",
            client=PlaceholderMetadataClient(),
            target_rows=200,
        )

        assert result.metadata.dataset_id == "customers"
        by_col = suggestions_by_column(result.suggestions)
        assert by_col["ssn"].action == "anonymize:ssn"
        assert by_col["ssn"].source == SOURCE_API
        assert by_col["account_balance"].action == "synthesize"
        assert by_col["account_type"].action == "keep"
        # Column absent from catalog falls back to heuristics
        assert by_col["notes"].source in (SOURCE_NAME, SOURCE_DTYPE)

        assert "account_balance" in result.columns_to_synthesize
        assert "ssn" in result.columns_to_anonymize
        assert result.synthesis_method == "gaussian"
        assert result.method_reason
        assert result.template.target_rows == 200
        assert set(result.template.actions) == set(self.make_customers_df().columns)

    def test_explicit_method_respected(self):
        sk = SynthKit()
        result = sk.suggest_template(
            self.make_customers_df(), synthesis_method="ctgan")
        assert result.synthesis_method == "ctgan"
        assert result.method_reason == "Explicitly requested"

    def test_suggest_without_metadata(self):
        sk = SynthKit()
        result = sk.suggest_template(self.make_customers_df())
        assert result.metadata is None
        by_col = suggestions_by_column(result.suggestions)
        assert by_col["ssn"].action == "anonymize:ssn"
        assert by_col["ssn"].source == SOURCE_NAME

    def test_suggest_writes_template(self, tmp_path):
        sk = SynthKit()
        out = tmp_path / "suggested.yaml"
        sk.suggest_template(
            self.make_customers_df(),
            dataset_id="customers",
            client=PlaceholderMetadataClient(),
            output_path=str(out),
        )
        assert out.exists()

        from synthkit.template import TemplateParser
        template = TemplateParser.from_file(str(out))
        assert template.actions["ssn"] == "anonymize:ssn"

    def test_summary_frame(self):
        sk = SynthKit()
        result = sk.suggest_template(self.make_customers_df())
        frame = result.summary_frame()
        assert list(frame["column"]) == list(self.make_customers_df().columns)
        assert {"action", "npi_classification", "reason", "source",
                "confidence"} <= set(frame.columns)
