"""Reference sites must carry the right years before they enter a bank."""

import numpy as np
import pytest

from dendro.dating import NetworkModel, check_site
from tests.dating_world import PLACE, World


@pytest.fixture(scope="module")
def world():
    return World(seed=5)


@pytest.fixture(scope="module")
def site(world):
    return {f"T{number:02d}": (1700, world.tree(1700 + 199, 200)) for number in range(8)}


def check(world, series):
    return check_site(NetworkModel(world.bank), "TSCA", *PLACE, series)


def test_a_correct_site_is_confirmed(world, site):
    whole, segments, series = check(world, site)
    assert (whole.shift, whole.verdict) == (0, "confirmed")
    assert all(item.shift == 0 for item in segments)
    assert all(item.verdict == "confirmed" for item in series)


@pytest.mark.parametrize("shift", [-2, 1, 40])
def test_a_shifted_site_is_found(world, site, shift):
    moved = {name: (first + shift, widths) for name, (first, widths) in site.items()}
    whole, _, _ = check(world, moved)
    assert (whole.shift, whole.verdict) == (-shift, "misdated")


def test_one_shifted_series_is_found(world, site):
    mixed = dict(site)
    mixed["T03"] = (1703, site["T03"][1])
    whole, _, series = check(world, mixed)
    assert whole.shift == 0
    assert {item.name: item.shift for item in series if item.verdict == "misdated"} == {"T03": -3}


def test_noise_is_not_confirmed(world):
    rng = np.random.default_rng(1)
    noise = {f"N{number}": (1700, np.exp(0.3 * rng.normal(size=150))) for number in range(5)}
    whole, _, series = check(world, noise)
    assert whole.verdict == "unconfirmed"
    assert all(item.verdict == "unconfirmed" for item in series)


def test_a_site_without_long_series_is_an_error(world):
    with pytest.raises(ValueError, match="long enough"):
        check(world, {"A": (1800, np.ones(10))})
