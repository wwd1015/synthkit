"""
Clients for fetching dataset metadata from the internal catalog API

Two implementations share the ``MetadataClient`` interface:

- ``InternalAPIClient``: talks to the real internal metadata service over
  HTTPS (base URL and token from arguments or the ``SYNTHKIT_API_URL`` /
  ``SYNTHKIT_API_TOKEN`` environment variables).
- ``PlaceholderMetadataClient``: an offline stand-in with realistic sample
  NPI metadata, used automatically when no API URL is configured.

``get_metadata_client()`` picks the right one, so callers never need to
care which backend is active.
"""

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .metadata import ColumnMetadata, DatasetMetadata, NPIClassification

logger = logging.getLogger(__name__)

API_URL_ENV_VAR = "SYNTHKIT_API_URL"
API_TOKEN_ENV_VAR = "SYNTHKIT_API_TOKEN"


class MetadataClientError(Exception):
    """Raised when the metadata API cannot be reached or returns an error"""


class MetadataClient(ABC):
    """Interface for metadata catalog clients"""

    @abstractmethod
    def list_datasets(self) -> List[Dict[str, str]]:
        """Return available datasets as [{'dataset_id': ..., 'name': ...}, ...]"""

    @abstractmethod
    def get_dataset_metadata(self, dataset_id: str) -> DatasetMetadata:
        """Fetch full metadata (including NPI classification) for a dataset"""


class InternalAPIClient(MetadataClient):
    """HTTP client for the internal metadata catalog API.

    Expected endpoints (adjust ``base_url`` to your deployment):
        GET {base_url}/datasets                     -> {"datasets": [...]}
        GET {base_url}/datasets/{dataset_id}/metadata -> dataset metadata JSON
    """

    def __init__(
        self,
        base_url: str,
        api_token: Optional[str] = None,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token or os.environ.get(API_TOKEN_ENV_VAR)
        self.timeout = timeout

    def _request(self, path: str) -> Dict[str, Any]:
        """Perform a GET request and return the parsed JSON body"""
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {"Accept": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise MetadataClientError(
                f"Metadata API returned HTTP {exc.code} for {url}"
            ) from exc
        except urllib.error.URLError as exc:
            raise MetadataClientError(
                f"Could not reach metadata API at {url}: {exc.reason}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise MetadataClientError(
                f"Metadata API returned invalid JSON for {url}"
            ) from exc

    def list_datasets(self) -> List[Dict[str, str]]:
        payload = self._request("datasets")
        return payload.get("datasets", [])

    def get_dataset_metadata(self, dataset_id: str) -> DatasetMetadata:
        encoded_id = urllib.parse.quote(dataset_id, safe="")
        payload = self._request(f"datasets/{encoded_id}/metadata")
        return DatasetMetadata.from_dict(payload)


# Sample catalog used by the placeholder client. Mirrors the JSON shape the
# real internal API is expected to return.
_PLACEHOLDER_CATALOG: Dict[str, Dict[str, Any]] = {
    "customers": {
        "dataset_id": "customers",
        "name": "Customer Master",
        "description": "Customer account records with contact and financial details",
        "source": "placeholder",
        "columns": [
            {"name": "customer_id", "data_type": "string",
             "npi_classification": "direct_identifier", "npi_type": "unique_id",
             "description": "Internal customer identifier"},
            {"name": "full_name", "data_type": "string",
             "npi_classification": "direct_identifier", "npi_type": "name",
             "description": "Customer legal name"},
            {"name": "email", "data_type": "string",
             "npi_classification": "direct_identifier", "npi_type": "email",
             "description": "Primary contact email"},
            {"name": "ssn", "data_type": "string",
             "npi_classification": "direct_identifier", "npi_type": "ssn",
             "description": "Social security number"},
            {"name": "phone", "data_type": "string",
             "npi_classification": "direct_identifier", "npi_type": "phone",
             "description": "Contact phone number"},
            {"name": "zipcode", "data_type": "string",
             "npi_classification": "quasi_identifier", "npi_type": "zipcode",
             "description": "Mailing zip code"},
            {"name": "birth_date", "data_type": "date",
             "npi_classification": "quasi_identifier", "npi_type": "date",
             "description": "Date of birth"},
            {"name": "account_balance", "data_type": "float",
             "npi_classification": "sensitive",
             "description": "Current account balance in USD"},
            {"name": "annual_income", "data_type": "float",
             "npi_classification": "sensitive",
             "description": "Self-reported annual income"},
            {"name": "credit_score", "data_type": "integer",
             "npi_classification": "sensitive",
             "description": "Latest credit bureau score"},
            {"name": "account_type", "data_type": "string",
             "npi_classification": "non_npi",
             "description": "Checking, savings, or brokerage"},
            {"name": "state", "data_type": "string",
             "npi_classification": "non_npi",
             "description": "US state of residence"},
        ],
    },
    "transactions": {
        "dataset_id": "transactions",
        "name": "Transaction History",
        "description": "Account-level transaction records",
        "source": "placeholder",
        "columns": [
            {"name": "transaction_id", "data_type": "string",
             "npi_classification": "direct_identifier", "npi_type": "unique_id",
             "description": "Unique transaction identifier"},
            {"name": "customer_id", "data_type": "string",
             "npi_classification": "direct_identifier", "npi_type": "unique_id",
             "description": "Internal customer identifier"},
            {"name": "amount", "data_type": "float",
             "npi_classification": "sensitive",
             "description": "Transaction amount in USD"},
            {"name": "merchant", "data_type": "string",
             "npi_classification": "quasi_identifier", "npi_type": "company",
             "description": "Merchant name"},
            {"name": "transaction_date", "data_type": "datetime",
             "npi_classification": "quasi_identifier", "npi_type": "datetime",
             "description": "Timestamp of the transaction"},
            {"name": "category", "data_type": "string",
             "npi_classification": "non_npi",
             "description": "Spending category"},
        ],
    },
}


class PlaceholderMetadataClient(MetadataClient):
    """Offline stand-in for the internal metadata API.

    Serves sample NPI metadata so the full suggestion workflow can run
    without network access. Pass a ``catalog`` dict (same JSON shape as the
    API) to serve custom fixtures.
    """

    def __init__(self, catalog: Optional[Dict[str, Dict[str, Any]]] = None):
        self._catalog = catalog if catalog is not None else _PLACEHOLDER_CATALOG

    def list_datasets(self) -> List[Dict[str, str]]:
        return [
            {"dataset_id": entry["dataset_id"], "name": entry.get("name", "")}
            for entry in self._catalog.values()
        ]

    def get_dataset_metadata(self, dataset_id: str) -> DatasetMetadata:
        if dataset_id not in self._catalog:
            available = ", ".join(sorted(self._catalog)) or "(none)"
            raise MetadataClientError(
                f"Dataset '{dataset_id}' not found in placeholder catalog. "
                f"Available datasets: {available}"
            )
        return DatasetMetadata.from_dict(self._catalog[dataset_id])

    def register_dataset(self, metadata: Dict[str, Any]) -> None:
        """Add or replace a dataset fixture in the placeholder catalog"""
        parsed = DatasetMetadata.from_dict(metadata)  # validate shape
        self._catalog[parsed.dataset_id] = metadata


def get_metadata_client(
    api_url: Optional[str] = None,
    api_token: Optional[str] = None,
) -> MetadataClient:
    """Return the appropriate metadata client.

    Uses ``InternalAPIClient`` when an API URL is given (directly or via the
    ``SYNTHKIT_API_URL`` environment variable); otherwise falls back to the
    offline ``PlaceholderMetadataClient``.
    """
    url = api_url or os.environ.get(API_URL_ENV_VAR)
    if url:
        logger.info("Using internal metadata API at %s", url)
        return InternalAPIClient(url, api_token=api_token)
    logger.info(
        "No metadata API configured (%s unset) — using placeholder catalog",
        API_URL_ENV_VAR,
    )
    return PlaceholderMetadataClient()
