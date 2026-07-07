"""
Tests for metadata models and catalog clients
"""

import io
import json
from unittest import mock

import pytest

from synthkit.metadata import ColumnMetadata, DatasetMetadata, NPIClassification
from synthkit.metadata_client import (
    InternalAPIClient,
    MetadataClientError,
    PlaceholderMetadataClient,
    get_metadata_client,
)


class TestNPIClassification:
    """Test cases for NPIClassification parsing"""

    def test_from_value_exact(self):
        assert NPIClassification.from_value("sensitive") == NPIClassification.SENSITIVE

    def test_from_value_normalizes_separators_and_case(self):
        assert (NPIClassification.from_value("Direct-Identifier")
                == NPIClassification.DIRECT_IDENTIFIER)
        assert (NPIClassification.from_value("quasi identifier")
                == NPIClassification.QUASI_IDENTIFIER)

    def test_from_value_unknown_inputs(self):
        assert NPIClassification.from_value(None) == NPIClassification.UNKNOWN
        assert NPIClassification.from_value("bogus") == NPIClassification.UNKNOWN
        assert NPIClassification.from_value(42) == NPIClassification.UNKNOWN

    def test_from_value_passthrough(self):
        assert (NPIClassification.from_value(NPIClassification.NON_NPI)
                == NPIClassification.NON_NPI)


class TestColumnMetadata:
    """Test cases for ColumnMetadata"""

    def test_from_dict_full(self):
        col = ColumnMetadata.from_dict({
            "name": "email",
            "data_type": "string",
            "description": "Contact email",
            "npi_classification": "direct_identifier",
            "npi_type": "email",
            "tags": ["pii"],
        })
        assert col.name == "email"
        assert col.npi_classification == NPIClassification.DIRECT_IDENTIFIER
        assert col.npi_type == "email"
        assert col.tags == ["pii"]

    def test_from_dict_alternate_keys(self):
        col = ColumnMetadata.from_dict({
            "name": "email",
            "type": "string",
            "classification": "sensitive",
            "semantic_type": "email",
        })
        assert col.data_type == "string"
        assert col.npi_classification == NPIClassification.SENSITIVE
        assert col.npi_type == "email"

    def test_from_dict_requires_name(self):
        with pytest.raises(ValueError, match="name"):
            ColumnMetadata.from_dict({"data_type": "string"})

    def test_roundtrip(self):
        col = ColumnMetadata.from_dict({
            "name": "ssn", "npi_classification": "direct_identifier"})
        assert ColumnMetadata.from_dict(col.to_dict()) == col


class TestDatasetMetadata:
    """Test cases for DatasetMetadata"""

    def test_from_dict(self):
        meta = DatasetMetadata.from_dict({
            "dataset_id": "customers",
            "name": "Customer Master",
            "columns": [{"name": "ssn", "npi_classification": "direct_identifier"}],
        })
        assert meta.dataset_id == "customers"
        assert len(meta.columns) == 1

    def test_from_dict_accepts_id_key(self):
        meta = DatasetMetadata.from_dict({"id": "tx"})
        assert meta.dataset_id == "tx"

    def test_from_dict_requires_id(self):
        with pytest.raises(ValueError, match="dataset_id"):
            DatasetMetadata.from_dict({"name": "no id"})

    def test_column_lookup_case_insensitive(self):
        meta = DatasetMetadata.from_dict({
            "dataset_id": "d",
            "columns": [{"name": "Email"}],
        })
        assert meta.column("email").name == "Email"
        assert meta.column("missing") is None


class TestPlaceholderMetadataClient:
    """Test cases for the offline placeholder client"""

    def test_list_datasets(self):
        client = PlaceholderMetadataClient()
        ids = [d["dataset_id"] for d in client.list_datasets()]
        assert "customers" in ids
        assert "transactions" in ids

    def test_get_dataset_metadata(self):
        client = PlaceholderMetadataClient()
        meta = client.get_dataset_metadata("customers")
        assert meta.dataset_id == "customers"
        ssn = meta.column("ssn")
        assert ssn.npi_classification == NPIClassification.DIRECT_IDENTIFIER

    def test_unknown_dataset_raises(self):
        client = PlaceholderMetadataClient()
        with pytest.raises(MetadataClientError, match="not found"):
            client.get_dataset_metadata("nope")

    def test_custom_catalog_and_register(self):
        client = PlaceholderMetadataClient(catalog={})
        assert client.list_datasets() == []
        client.register_dataset({
            "dataset_id": "mine",
            "columns": [{"name": "a", "npi_classification": "sensitive"}],
        })
        meta = client.get_dataset_metadata("mine")
        assert meta.column("a").npi_classification == NPIClassification.SENSITIVE


def _fake_response(payload):
    """Build a context-manager response like urllib returns"""
    response = mock.MagicMock()
    response.read.return_value = json.dumps(payload).encode("utf-8")
    response.__enter__ = mock.Mock(return_value=response)
    response.__exit__ = mock.Mock(return_value=False)
    return response


class TestInternalAPIClient:
    """Test cases for the HTTP client (network mocked)"""

    def test_get_dataset_metadata(self):
        payload = {
            "dataset_id": "customers",
            "columns": [{"name": "ssn", "npi_classification": "direct_identifier"}],
        }
        client = InternalAPIClient("https://api.internal.example/v1/", api_token="t")
        with mock.patch("urllib.request.urlopen",
                        return_value=_fake_response(payload)) as urlopen:
            meta = client.get_dataset_metadata("customers")

        assert meta.dataset_id == "customers"
        request = urlopen.call_args[0][0]
        assert request.full_url == (
            "https://api.internal.example/v1/datasets/customers/metadata")
        assert request.get_header("Authorization") == "Bearer t"

    def test_list_datasets(self):
        payload = {"datasets": [{"dataset_id": "a", "name": "A"}]}
        client = InternalAPIClient("https://api.internal.example")
        with mock.patch("urllib.request.urlopen",
                        return_value=_fake_response(payload)):
            assert client.list_datasets() == [{"dataset_id": "a", "name": "A"}]

    def test_http_error_wrapped(self):
        import urllib.error
        client = InternalAPIClient("https://api.internal.example")
        error = urllib.error.HTTPError(
            "https://api.internal.example/datasets", 500, "boom", {}, io.BytesIO())
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with pytest.raises(MetadataClientError, match="HTTP 500"):
                client.list_datasets()

    def test_unreachable_wrapped(self):
        import urllib.error
        client = InternalAPIClient("https://api.internal.example")
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("refused")):
            with pytest.raises(MetadataClientError, match="Could not reach"):
                client.list_datasets()


class TestGetMetadataClient:
    """Test cases for client selection"""

    def test_placeholder_when_unconfigured(self, monkeypatch):
        monkeypatch.delenv("SYNTHKIT_API_URL", raising=False)
        assert isinstance(get_metadata_client(), PlaceholderMetadataClient)

    def test_api_client_from_argument(self):
        client = get_metadata_client(api_url="https://api.internal.example")
        assert isinstance(client, InternalAPIClient)

    def test_api_client_from_env(self, monkeypatch):
        monkeypatch.setenv("SYNTHKIT_API_URL", "https://api.internal.example")
        monkeypatch.setenv("SYNTHKIT_API_TOKEN", "secret")
        client = get_metadata_client()
        assert isinstance(client, InternalAPIClient)
        assert client.api_token == "secret"
