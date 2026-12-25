"""Dating one series: right dates, honest doubts and clear errors."""

import json
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from dendro.dating import NetworkModel, ReferenceBank, date_series
from dendro.dating.model import wood_group
from dendro.dating.report import to_dict
from dendro.dating.series import standardize_widths
from dendro.dating.single import classify, resolve_search, resolve_species
from dendro.dating.species import GROUPS, NAMES, species_codes
from dendro.reference.metadata import SPECIES_CODES
from tests.dating_world import PLACE, World


@pytest.fixture(scope="module")
def world():
    return World()


@pytest.fixture(autouse=True)
def _same_numbers_for_every_test(world):
    world.restart()


@pytest.fixture(scope="module")
def model(world):
    return NetworkModel(world.bank)


def test_dates_a_clear_sample(world, model):
    result = date_series(
        world.tree(1789, 140),
        model=model,
        species="TSCA",
        location=PLACE,
        ring_count="verified",
        bark_edge=True,
    )
    assert (result.status, result.outer_ring_year) == ("recommended", 1789)
    assert result.year_range == (1789, 1789)
    assert result.ring_years[0] == 1789 - 139
    assert result.evidence and result.evidence[0].t > 3
    assert sum(item.weight for item in result.evidence) <= 1.0 + 1e-9


def test_probabilities_are_complete(world, model):
    result = date_series(world.tree(1700, 60, response=0.4), model=model, species="TSCA", location=PLACE)
    total = result.posterior.sum() + result.undatable_probability + result.outside[1]
    assert total == pytest.approx(1.0, abs=1e-9)
    assert (result.posterior >= 0).all()
    assert result.placement_probability >= result.probability


def test_noise_is_not_dated(world, model):
    rng = np.random.default_rng(5)
    for _ in range(20):
        noise = np.exp(0.3 * rng.normal(size=100))
        assert date_series(noise, model=model, species="TSCA", location=PLACE).status in (
            "undated",
            "candidate",
        )


def test_a_lost_ring_is_located_and_lowers_the_claim(world, model):
    widths = np.delete(world.tree(1850, 160), 100)
    result = date_series(widths, model=model, species="TSCA", location=PLACE)
    assert result.outer_ring_year == 1850
    zones = [check for check in result.rings_to_check if check.kind == "missing"]
    assert any(zone.from_ring - 3 <= 101 <= zone.to_ring + 3 for zone in zones)
    assert result.ring_years[0] == 1850 - 159


def test_an_unverified_count_blocks_the_exact_year(world, model):
    widths = world.tree(1850, 160)
    strict = date_series(widths, model=model, species="TSCA", location=PLACE, ring_count="verified")
    loose = date_series(widths, model=model, species="TSCA", location=PLACE, ring_count="automatic")
    assert strict.outer_ring_year == 1850 and strict.probability > 0.95
    # The place is still clear, but not the year.
    assert loose.status in ("placed", "candidate")
    assert loose.placement_probability > 0.9 and abs(loose.outer_ring_year - 1850) <= 2


def test_reads_a_reversed_series(world, model):
    widths = world.tree(1820, 150)[::-1]
    result = date_series(widths, model=model, species="TSCA", location=PLACE, orientation="auto")
    assert (result.orientation, result.outer_ring_year) == ("bark_to_pith", 1820)


def test_a_year_outside_the_search_is_named_and_not_forced_inside(world, model):
    widths = world.tree(1789, 140)
    result = date_series(widths, model=model, species="TSCA", location=PLACE, year_range=(1800, 1900))
    assert result.posterior[: 1800 - 1300].sum() == 0
    assert result.status == "undated"
    assert result.outside[0] == 1789 and result.outside[1] > 0.99
    assert any("1789" in warning for warning in result.warnings)
    assert "1789" in to_dict(result)["next_step"]


@pytest.mark.parametrize(
    ("year_range", "first", "last"),
    [
        (None, 1400, 2030),
        ((None, 1850), 1400, 1850),
        ((1700, None), 1700, 2030),
        ((1350, None), 1350, 2030),
        ((None, 1350), 1300, 1350),
        ((2035, None), 2035, 2049),
        ((1200, 2100), 1300, 2049),
    ],
)
def test_the_search_runs_from_1400_to_today(monkeypatch, year_range, first, last):
    monkeypatch.setattr("dendro.dating.single.date", SimpleNamespace(today=lambda: date(2030, 6, 1)))
    years = np.flatnonzero(resolve_search(year_range)) + 1300
    assert (years[0], years[-1], len(years)) == (first, last, last - first + 1)


def test_a_new_core_fits_into_the_calendar():
    """The references end in 2020, and the tree was cored after its growth in 2026."""
    world = World(seed=5, last=2020)
    model, widths = NetworkModel(world.bank), world.tree(2026, 150)
    options = {"model": model, "species": "TSCA", "location": PLACE, "ring_count": "verified"}
    assert date_series(widths, **options).outer_ring_year == 2026
    early = date_series(widths, **options, year_range=(None, 2025))
    assert early.status == "undated"
    assert early.outside[0] == 2026


def test_zeros_at_the_ends_are_no_rings(world, model):
    widths = np.r_[0.0, world.tree(1789, 150), 0.0, 0.0, 0.0]
    options = {"model": model, "species": "TSCA", "location": PLACE, "ring_count": "verified"}
    result = date_series(widths, **options)
    assert (result.status, result.outer_ring_year, result.rings) == ("recommended", 1789, 150)
    assert "starts or ends with a width of 0" in result.warnings[0]
    lost = np.r_[0.0, 0.0, np.delete(world.tree(1840, 180), slice(80, 92))]
    assert date_series(lost, **options, gaps={82: (5, 20)}).ring_years[0] == 1840 - 179


def test_unmeasured_rings_at_the_bark_are_named(world, model):
    widths = np.r_[world.tree(1789, 150), np.nan, np.nan]
    options = {"model": model, "species": "TSCA", "location": PLACE, "ring_count": "verified"}
    for turn, orientation in ((1, "pith_to_bark"), (-1, "bark_to_pith")):
        result = date_series(widths[::turn], **options, orientation=orientation)
        assert result.outer_ring_year == 1791
        assert "Ring 150 is the last one with a width. It grew in 1789." in result.warnings[0]


def test_a_correct_range_changes_little(world, model):
    widths = world.tree(1789, 90)
    wide = date_series(widths, model=model, species="TSCA", location=PLACE)
    narrow = date_series(widths, model=model, species="TSCA", location=PLACE, year_range=(1700, 1800))
    assert narrow.outer_ring_year == wide.outer_ring_year == 1789
    assert narrow.probability >= wide.probability - 0.01


def test_unknown_species_and_place(world, model):
    result = date_series(world.tree(1789, 150), model=model, ring_count="verified")
    assert result.outer_ring_year == 1789
    assert result.likely_species


def test_species_without_references_uses_relatives(world, model):
    result = date_series(world.tree(1789, 150), model=model, species="CADN", location=PLACE)
    assert any("no reference for American chestnut" in warning for warning in result.warnings)


def test_trees_that_share_letters_keep_their_own_wood():
    """The wood group follows from the first two letters of the code, with these exceptions."""
    wood = {code: wood_group(code) for code in ("CADE", "CANO", "MEGL", "SEGI", "CADN", "CYTE")}
    assert wood == dict.fromkeys(("CADE", "CANO", "MEGL", "SEGI"), "conifer") | {
        "CADN": "ring-porous",
        "CYTE": "ring-porous",
    }
    assert species_codes("chestnut") == ("CADN",)


def test_species_can_be_names_codes_or_groups(world, model):
    def codes(*species):
        return resolve_species(species, world.bank)[0]

    assert codes("Eastern  Hemlock") == codes("tsca") == ["TSCA"]
    assert codes("white-pine", "hemlock") == ["PIST", "TSCA"]
    # A group holds only species with references. "pine" is a group, never a code.
    assert codes("pine") == ["PIST"] and codes("oak") == ["QUAL"]
    assert codes("conifer") == ["PIST", "TSCA"]
    assert codes("spruce") == ["PCGL", "PCMA", "PCRU"]  # none of them is in this bank
    with pytest.raises(ValueError, match="Did you mean hemlock"):
        codes("hemlok")
    with pytest.raises(ValueError, match="Unknown species 'ABCD'"):
        codes("ABCD")


def test_every_name_leads_to_one_known_code():
    names = [name.lower() for known in NAMES.values() for name in known]
    assert len(names) == len(set(names)) and not set(names) & set(GROUPS)
    assert set(NAMES) <= set(SPECIES_CODES)
    assert {code for codes in GROUPS.values() for code in codes} <= set(NAMES)


def test_a_known_gap_is_bridged(world, model):
    widths = np.delete(world.tree(1840, 180), slice(80, 92))
    result = date_series(widths, model=model, species="TSCA", location=PLACE, gaps={80: (5, 20)})
    assert result.outer_ring_year == 1840
    assert result.ring_years[0] == 1840 - 179


def test_is_repeatable(world, model):
    widths = world.tree(1789, 90)
    first, second = (date_series(widths, model=model, species="TSCA", location=PLACE) for _ in range(2))
    np.testing.assert_array_equal(first.posterior, second.posterior)


@pytest.mark.parametrize(
    ("widths", "message"),
    [
        (np.ones(100), "do not vary"),
        (np.ones(10), "At least 20"),
        (np.full(50, np.nan), "At least 20"),
        (np.r_[np.ones(50), -1.0], "negative"),
        (np.r_[np.ones(50), np.inf], "infinite"),
        (np.ones((5, 20)), "one-dimensional"),
    ],
)
def test_rejects_unusable_widths(model, widths, message):
    with pytest.raises(ValueError, match=message):
        date_series(widths, model=model, species="TSCA", location=PLACE)


@pytest.mark.parametrize(
    "options",
    [
        {"species": "hemlock?"},
        {"location": (143.0, -72.0)},
        {"ring_count": "perfect"},
        {"orientation": "sideways"},
        {"year_range": (1900, 1800)},
        {"year_range": (2100, 2200)},
    ],
)
def test_rejects_unusable_options(world, model, options):
    with pytest.raises(ValueError):
        date_series(world.tree(1789, 80), model=model, **{"species": "TSCA", "location": PLACE, **options})


def test_statuses_follow_the_probabilities():
    assert classify(0.99, 1.0) == "recommended"
    assert classify(0.98, 0.99) == "placed"
    assert classify(0.5, 0.6) == "candidate"
    assert classify(0.2, 0.3) == "undated"


@pytest.mark.parametrize("rings", [30, 80, 150])
def test_report_is_valid_json(world, model, rings):
    result = date_series(world.tree(1789, rings), model=model, species="TSCA", location=PLACE)
    record = json.loads(json.dumps(to_dict(result), allow_nan=False))
    assert record["status"] == result.status
    assert record["summary"].endswith(".")
    assert (record["felling"] is None) == (record["status"] not in ("recommended", "placed"))
    assert record["best_candidate"]["outer_ring_year"] == result.outer_ring_year


def test_an_undated_record_names_no_year(world, model):
    result = date_series(world.tree(1789, 150), model=model, species="TSCA", location=PLACE)
    record = to_dict(replace(result, status="undated"))
    assert record["outer_ring_year"] is record["probability"] is record["placement_probability"] is None
    assert record["curve"] is record["sample"]["first_ring_year"] is None
    assert record["rings_to_check"] == record["local_support"] == []
    assert record["best_candidate"]["outer_ring_year"] == record["alternatives"][0]["year"] == 1789


@pytest.mark.parametrize(
    ("status", "bark_edge", "text"),
    [
        ("recommended", True, "cut between spring 1789 and spring 1790"),
        ("recommended", False, "cut in 1789 or later"),
        ("recommended", None, "With the bark edge present, it was cut before growth began in 1790"),
        ("placed", True, "cut within two years of 1789"),
        ("placed", None, "cut about 1789 or later"),
    ],
)
def test_only_the_bark_edge_gives_a_cutting_date(world, model, status, bark_edge, text):
    result = date_series(world.tree(1789, 150), model=model, species="TSCA", location=PLACE)
    assert text in to_dict(replace(result, status=status, bark_edge=bark_edge))["felling"]


def test_an_unverified_count_asks_for_a_second_look(world, model):
    widths = world.tree(1789, 150)
    for ring_count, asks in (("reviewed", True), ("verified", False)):
        result = date_series(widths, model=model, species="TSCA", location=PLACE, ring_count=ring_count)
        assert result.status == "recommended"
        assert ("last ten rings" in (to_dict(result)["next_step"] or "")) == asks


def test_zero_width_is_evidence_and_nan_is_not():
    rng = np.random.default_rng(2)
    widths = np.exp(0.3 * rng.normal(size=80))
    absent, unknown = widths.copy(), widths.copy()
    absent[40], unknown[40] = 0.0, np.nan
    assert standardize_widths(absent)[40] < -1.5
    assert np.isnan(standardize_widths(unknown)[40])


def test_scale_does_not_matter():
    widths = np.exp(0.3 * np.random.default_rng(3).normal(size=80))
    np.testing.assert_allclose(standardize_widths(widths), standardize_widths(widths * 1000), atol=1e-9)


def test_bank_survives_saving(world, tmp_path):
    path = tmp_path / "bank.npz"
    world.bank.save(path)
    loaded = ReferenceBank.load(path)
    assert loaded.fingerprint == world.bank.fingerprint
    assert loaded.sites == world.bank.sites


def test_a_damaged_or_foreign_bank_file_is_refused(world, tmp_path, monkeypatch):
    world.bank.save(tmp_path / "bank.npz")
    whole = (tmp_path / "bank.npz").read_bytes()
    np.save(tmp_path / "array.npy", np.ones(3))
    contents = {
        "text": b"not a bank",
        "empty": b"",
        "cut short": whole[: len(whole) // 2],
        "damaged": whole[:2000] + bytes(2000) + whole[4000:],
        "array": (tmp_path / "array.npy").read_bytes(),
    }
    for name, content in contents.items():
        (tmp_path / f"{name}.npz").write_bytes(content)
        with pytest.raises(ValueError, match="not a readable reference bank"):
            ReferenceBank.load(tmp_path / f"{name}.npz")
    with pytest.raises(ValueError, match="not a readable reference bank"):
        ReferenceBank.load(tmp_path / "missing.npz")
    monkeypatch.setattr("dendro.dating.bank.LAST_YEAR", 2100)
    with pytest.raises(ValueError, match="another version of Dendro"):
        ReferenceBank.load(tmp_path / "bank.npz")
