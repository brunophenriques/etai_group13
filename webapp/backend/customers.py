"""Read-only catalogue profiles and coded-territory counts, independent of ML.

No transaction files, model artifacts, geocoding or history reconstruction. CSV
identifiers remain strings; sensitive address columns never enter response DTOs.
"""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import logging
from pathlib import Path
import re

from .schemas import (CatalogueSource, CustomerProfile, CustomerProfileResponse,
                      CustomerSearchResponse, CustomerSummary, CustomerTerritories,
                      TerritoryCount)

DEFAULT_CATALOGUE = Path(__file__).resolve().parents[2] / "Project_data/clientes.csv"
EXPECTED_COLUMNS = ("customer_id", "country_or_region", "commercial_region", "island",
    "municipality", "city", "postal_area", "postal_code", "street", "address",
    "customer_type", "company_name", "customer_since_year")
SUMMARY_FIELDS = tuple(CustomerSummary.model_fields)
PROFILE_FIELDS = tuple(CustomerProfile.model_fields)
NOTES = [
    "Catalogue snapshot date is unknown. Attributes are not verified as purchase-time facts.",
    "Geographic labels are fictionalized codes, not verified locations or coordinates.",
    "Catalogue membership does not establish first/returning purchase status or complete history.",
    "Commercial region is not the transaction commercial_zone. Registration year is not purchase tenure.",
    "Only the selected ID may populate a returning reference after explicit context choice; no history is inferred.",
]
LOGGER = logging.getLogger(__name__)


class CatalogueUnavailable(RuntimeError):
    """The local source is missing or fails catalogue validation."""


class CustomerNotFound(LookupError):
    """No exact catalogue identifier matches; this does not imply a first purchase."""


def normalized(text):
    """Normalize case/whitespace for literal name matching, never regex matching."""
    return " ".join(text.split()).casefold()


class CustomerCatalogueService:
    """Load once per application, return allowlisted copies, never write source data.

    Parameters:
        path: Operator/app-factory path for isolated tests; never a request parameter.
    Attributes:
        available/reason: Independent directory readiness; ML capabilities are separate.
    """

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else DEFAULT_CATALOGUE
        self.available = False
        self.reason = "Customer catalogue is not initialized."
        self._initialized = False

    def initialize(self):
        """Validate complete CSV structure/IDs and build deterministic read-only indexes.

        Empty cells become None only in memory. No record is silently dropped or
        deduplicated. Duplicate IDs, malformed rows/year/IDs fail the whole source.
        Duplicate company names are legitimate and never used as join keys.
        """
        if self._initialized: return
        self._initialized = True
        try:
            payload = self.path.read_bytes()
            reader = csv.DictReader(StringIO(payload.decode("utf-8-sig"), newline=""))
            if not reader.fieldnames or len(reader.fieldnames) != len(EXPECTED_COLUMNS) or set(reader.fieldnames) != set(EXPECTED_COLUMNS):
                raise ValueError("Catalogue schema mismatch")
            profiles = {}
            for record in reader:
                if None in record or any(value is None for value in record.values()): raise ValueError("Malformed CSV row")
                row = {key: value.strip() or None for key, value in record.items()}
                identifier = row["customer_id"]
                if (identifier is None or re.fullmatch(r"[0-9]{1,19}", identifier) is None
                        or int(identifier) > 2**63 - 1 or identifier in profiles):
                    raise ValueError("Missing/malformed/duplicate customer ID")
                year = row["customer_since_year"]
                if year is not None:
                    if re.fullmatch(r"[0-9]{4}", year) is None or int(year) == 0: raise ValueError("Invalid registration year")
                    row["customer_since_year"] = int(year)
                # Drop street/address/postal-code/customer-type before indexing.
                profile = CustomerProfile(**{key: row[key] for key in PROFILE_FIELDS})
                profiles[identifier] = profile.model_dump()
            self._profiles = profiles
            self._ordered = tuple(sorted(profiles, key=lambda identifier: (int(identifier), identifier)))
            self._summaries = tuple(CustomerSummary(**{key: profiles[identifier][key] for key in SUMMARY_FIELDS})
                                    for identifier in self._ordered)
            self._names = {identifier: normalized(row["company_name"] or "") for identifier, row in profiles.items()}
            self._counts = Counter(row["commercial_region"] for row in profiles.values())
            self._sha256 = sha256(payload).hexdigest()
            self.available = True
            self.reason = "Read-only customer catalogue and coded commercial territories are ready."
        except (OSError, UnicodeError, ValueError, csv.Error) as error:
            LOGGER.error("Customer catalogue unavailable (%s)", type(error).__name__)
            self.reason = "The customer catalogue is missing or invalid. No profiles or territories are available; prediction readiness is separate."

    def _require(self):
        if not self.available: raise CatalogueUnavailable(self.reason)

    def source(self):
        """Return provenance without implying current/historical attribute validity."""
        self._require()
        return CatalogueSource(sha256=self._sha256, notes=list(NOTES))

    def profile(self, customer_id):
        """Exact string-ID lookup; preserve leading zeros, never guess customer status."""
        self._require()
        row = self._profiles.get(customer_id.strip())
        if row is None: raise CustomerNotFound()
        return CustomerProfileResponse(customer=CustomerProfile(**row), source=self.source())

    def summaries(self):
        """Return the public fields in stable catalogue order."""
        self._require()
        return self._summaries

    def search(self, query="", territory=None, missing_territory=False, limit=20, offset=0):
        """Bounded exact-ID or casefolded literal-name search with intersecting filters.

        Empty search with no filter returns no records, avoiding implicit catalogue
        dumps. Territory-only browsing is paginated. Numeric queries mean exact ID,
        not name fragments. Pagination uses stable numeric-ID/string tie ordering.
        """
        self._require()
        if not 1 <= limit <= 50 or offset < 0: raise ValueError("Invalid pagination")
        if territory is not None and missing_territory: raise ValueError("Conflicting territory filters")
        query = " ".join(query.split())
        if not query and territory is None and not missing_territory:
            matches = []
        else:
            needle = normalized(query)
            numeric = re.fullmatch(r"[0-9]+", query) is not None
            matches = [identifier for identifier in self._ordered
                if (not query or (identifier == query if numeric else needle in self._names[identifier]))
                and (territory is None or self._profiles[identifier]["commercial_region"] == territory)
                and (not missing_territory or self._profiles[identifier]["commercial_region"] is None)]
        selected = matches[offset:offset + limit]
        next_offset = offset + len(selected) if offset + len(selected) < len(matches) else None
        return CustomerSearchResponse(items=[CustomerSummary(**{key: self._profiles[identifier][key] for key in SUMMARY_FIELDS})
            for identifier in selected], total_matches=len(matches), limit=limit, offset=offset,
            next_offset=next_offset, source=self.source())

    def territories(self):
        """Count unique catalogue IDs, including an explicit missing-region bucket.

        share is a fraction using all catalogue customers as denominator, not only
        nonmissing regions. Counts are unrelated to transactions or model outputs.
        """
        self._require()
        total = len(self._profiles)
        entries = sorted(self._counts.items(), key=lambda item: (-item[1], item[0] or ""))
        return CustomerTerritories(total_customers=total,
            represented_territories=sum(key is not None for key in self._counts),
            missing_territory_customers=self._counts.get(None, 0),
            items=[TerritoryCount(territory=key, customer_count=count, share=count / total if total else 0.)
                   for key, count in entries], source=self.source())
