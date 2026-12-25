"""Two radii of one timber confirm a ring count or show where it differs."""

import json

import numpy as np
import pytest

from dendro.dating import combine_radii, compare_radii
from dendro.dating.report import describe_radii, radii_to_dict


def radii(seed, rings=130, shared=0.85):
    rng = np.random.default_rng(seed)
    common = rng.normal(size=rings)
    return tuple(
        np.exp(0.3 * (np.sqrt(shared) * common + np.sqrt(1 - shared) * rng.normal(size=rings)))
        for _ in range(2)
    )


def test_equal_counts_agree():
    first, second = radii(1)
    result = compare_radii(first, second[20:])
    assert (result.status, result.offset, result.overlap) == ("agree", 0, 110)
    combined = combine_radii({"A": first, "B": second[20:]})
    assert combined.ring_count == "verified"
    assert len(combined.widths) == 130


def test_a_lost_ring_is_located():
    first, second = radii(2)
    result = compare_radii(first, np.delete(second, 70))
    assert result.status == "differ"
    zone = result.differences[0]
    assert (zone.longer, zone.shorter) == ("A", "B")
    assert zone.longer_rings[0] - 2 <= 71 <= zone.longer_rings[1] + 2
    combined = combine_radii({"A": first, "B": np.delete(second, 70)})
    assert combined.ring_count == "reviewed"
    # Rings after the difference still line up with the longer radius.
    np.testing.assert_array_equal(combined.comparisons[0].positions[-20:], np.arange(110, 130))
    assert "Look at both places" in describe_radii(result)


def test_a_ring_that_only_one_radius_shows_under_the_bark_is_not_confirmed():
    first, second = radii(1)
    combined = combine_radii({"A": first, "B": np.delete(second, 127)})
    assert (combined.comparisons[0].status, combined.comparisons[0].offset) == ("agree", -1)
    assert combined.ring_count == "reviewed"
    assert "B ends one ring before A" in describe_radii(combined.comparisons[0])
    # A third radius that reaches the same outermost ring settles it.
    third = combine_radii({"A": first, "B": np.delete(second, 127), "C": second})
    assert third.ring_count == "verified"


def test_the_combined_series_covers_the_rings_of_all_radii():
    first, second = radii(9, rings=150)
    combined = combine_radii({"long": first[10:140], "short": second[60:]})
    assert (combined.reference, combined.older_rings, combined.newer_rings) == ("long", 0, 10)
    assert len(combined.widths) == 140
    np.testing.assert_allclose(combined.widths[:50], first[10:60])
    inner = combine_radii({"long": first[10:], "short": second[:120]})
    assert (inner.older_rings, inner.newer_rings, len(inner.widths)) == (10, 0, 150)
    assert radii_to_dict(inner)["older_rings"] == 10


def test_the_caller_can_choose_the_radius_that_gives_the_count():
    first, second = radii(2)
    short = np.delete(second, 70)
    combined = combine_radii({"A": first, "B": short}, "B")
    assert (combined.reference, combined.ring_count) == ("B", "reviewed")
    assert len(combined.widths) == 129
    assert combine_radii({"A": first, "B": short}).reference == "A"


def test_unrelated_radii_do_not_match():
    first, _ = radii(3)
    _, second = radii(4)
    result = compare_radii(first, second)
    assert result.status == "unmatched"
    combined = combine_radii({"A": first, "B": second})
    assert combined.ring_count == "reviewed"
    np.testing.assert_allclose(combined.widths, first)


def test_a_weak_match_is_not_called_a_difference():
    statuses = {compare_radii(*radii(seed, rings=45, shared=0.6)).status for seed in range(12)}
    assert "differ" not in statuses


def test_combining_reduces_noise():
    rng = np.random.default_rng(6)
    common = rng.normal(size=150)
    first, second = (np.exp(0.3 * (common + 0.6 * rng.normal(size=150))) for _ in range(2))
    combined = combine_radii({"A": first, "B": second * 3})
    single = np.corrcoef(np.log(first), common)[0, 1]
    assert np.corrcoef(np.log(combined.widths), common)[0, 1] > single + 0.03


def test_one_radius_is_never_verified():
    combined = combine_radii({"A": radii(5)[0]})
    assert (combined.ring_count, combined.comparisons) == ("reviewed", [])
    with pytest.raises(ValueError, match="at least one radius"):
        combine_radii({})


def test_radius_report_is_valid_json():
    first, second = radii(7)
    combined = combine_radii({"A": first, "B": np.delete(second, 40), "C": radii(8)[0]})
    record = json.loads(json.dumps(radii_to_dict(combined), allow_nan=False))
    assert {item["status"] for item in record["comparisons"]} == {"differ", "unmatched"}
