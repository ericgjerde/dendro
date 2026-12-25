"""The reference bank in the package, tested with real samples from public archives."""

import json
from pathlib import Path

import pytest

from dendro.dating import NetworkModel, date_series, default_bank
from dendro.reference.measurements import load_measurement_values

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests/fixtures"
CASES = json.loads((FIXTURES / "holdouts_v1.json").read_text(encoding="utf-8"))["cases"]
KNOWN = [case for case in CASES if "expected_outer_ring_year" in case]
CATALOG = json.loads((ROOT / "data/network/catalog.json").read_text(encoding="utf-8"))
SITES = {site["id"]: site for site in CATALOG["sites"]}
DATED = {"nh001_pcru_1971", "ny016_qual_2002", "ny036_quru_2001", "vt013_tsca_1824"}


@pytest.fixture(scope="module")
def bank():
    return default_bank()


@pytest.mark.parametrize("case", KNOWN, ids=lambda case: case["id"])
def test_known_samples_get_the_right_year_or_none(bank, case):
    """The references of the sample's own site and of all sites within 15 km are left out."""
    own = SITES[case["source_site_ids"][0]]
    place = own["latitude"], own["longitude"]
    result = date_series(
        load_measurement_values(FIXTURES / case["measurement_artifact"]),
        model=NetworkModel(bank, ~bank.related(own["name"], *place)),
        species=own["species"],
        location=place,
    )
    assert (result.status == "recommended") == (case["id"] in DATED)
    assert result.status != "placed"
    if case["id"] in DATED:
        assert result.outer_ring_year == case["expected_outer_ring_year"]


def test_shuffled_rings_get_no_date(bank):
    widths = load_measurement_values(FIXTURES / "holdouts/bp7s_permuted_seed_421.csv")
    result = date_series(widths, model=NetworkModel(bank), species="TSCA", location=(43.08, -72.43))
    assert result.status in ("candidate", "undated")


def test_the_bank_follows_the_corrections_and_the_documents(bank):
    corrections = json.loads((ROOT / "data/network/corrections.json").read_text(encoding="utf-8"))
    sites = {site.site_id: site for site in bank.sites}
    assert not sites.keys() & {item["site"] for item in corrections["excluded_sites"]}
    unconfirmed = {item["site"] for item in corrections["unconfirmed_sites"]}
    assert {name for name, site in sites.items() if not site.confirmed} == unconfirmed & sites.keys()
    assert f"{len(bank)} dated sites" in (ROOT / "README.md").read_text(encoding="utf-8")
