"""The filters are frozen. Changing any threshold or definition must be deliberate.

If this fails after an intended change: bump FILTER_VERSION in config.py, record
the change and its reason in docs/filters.md, and update the hash below.
"""

import hashlib
import json
from pathlib import Path

from fitrec.config import (
    ALL_TIERS, COMPARABLE_TIERS, FILTER_VERSION, PRIMARY_TIER, EligibilityConfig, config_snapshot,
)

FROZEN_VERSION = "v2 (2026-11-07)"
FROZEN_SHA256 = "9a02ab3868f4ba8d7a2e2f601345a90d8b94018838e1a4c6148d64303a04fcbf"


def test_filter_configuration_is_frozen():
    digest = hashlib.sha256(json.dumps(config_snapshot(), sort_keys=True).encode()).hexdigest()
    assert FILTER_VERSION == FROZEN_VERSION
    assert digest == FROZEN_SHA256, "filters changed: bump FILTER_VERSION and document it in docs/filters.md"


def test_main_tiers_require_metadata_ascent():
    assert all(t.ascent_source == "meta" for t in COMPARABLE_TIERS)
    assert {t.ascent_source for t in ALL_TIERS} == {"meta", "meta_or_trace", "trace", "none"}


def test_eligibility_uses_the_primary_tier():
    assert EligibilityConfig().tier == PRIMARY_TIER


def test_documentation_names_the_frozen_version():
    docs = Path(__file__).resolve().parents[1] / "docs" / "filters.md"
    assert FROZEN_VERSION in docs.read_text()
