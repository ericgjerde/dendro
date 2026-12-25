"""Figures must show the status in words and the years the engine reports."""

import pytest

from dendro.dating import NetworkModel, Timber, date_building, date_series
from dendro.dating.plot import plot_building, plot_series, save
from dendro.dating.report import to_dict
from tests.dating_world import PLACE, World


@pytest.fixture(scope="module")
def world():
    return World(seed=7)


@pytest.fixture(autouse=True)
def _same_numbers_for_every_test(world):
    world.restart()


@pytest.fixture(scope="module")
def model(world):
    return NetworkModel(world.bank)


def words(figure) -> str:
    texts = [figure.get_suptitle(), *(item.get_text() for item in figure.texts)]
    for axis in figure.axes:
        labels = (*axis.get_yticklabels(), *axis.get_xticklabels())
        texts += [axis.get_title(loc="left"), *(item.get_text() for item in (*axis.texts, *labels))]
    return "\n".join(texts)


def test_a_dated_sample_shows_its_year_and_its_rings(world, model, tmp_path):
    result = date_series(world.tree(1789, 160), model=model, species="TSCA", location=PLACE, name="sill")
    assert result.status == "recommended"
    figure = plot_series(result)
    assert "● sill: 1789, probability" in words(figure)
    sample, expected = figure.axes[1].lines[-2:]
    assert sample.get_xdata()[-1] == 1789
    curve = to_dict(result)["curve"]
    assert curve["years"] == sample.get_xdata().tolist()
    assert curve["expected"] == pytest.approx(expected.get_ydata().tolist(), abs=0.006)
    for ending in ("png", "svg", "pdf"):
        save(figure, tmp_path / f"sill.{ending}")
        assert (tmp_path / f"sill.{ending}").stat().st_size > 5000


def test_an_undated_sample_is_not_drawn_as_a_date(world, model):
    noise = world.rng.uniform(0.5, 2.0, 60)
    result = date_series(noise, model=model, species="TSCA", location=PLACE, name="stray")
    assert result.status == "undated"
    text = words(plot_series(result))
    assert "– stray: no date" in text
    if result.signal is not None:
        assert "This is not a date" in text


def test_the_bar_diagram_names_every_timber(world, model, tmp_path):
    timbers = [
        Timber(f"post {number}", world.tree(1788 + number, 90), "TSCA", bark_edge=edge)
        for number, edge in enumerate((True, False, None))
    ]
    timbers.append(Timber("stray", world.rng.uniform(0.5, 2.0, 60), "TSCA"))
    building = date_building(timbers, location=PLACE, model=model)
    figure = plot_building(building)
    text = words(figure)
    for timber in building.timbers:
        assert timber.name in text
        if timber.status == "recommended":
            assert str(timber.outer_ring_year) in text
    assert "no date" in text
    save(figure, tmp_path / "building.png")


def test_a_building_without_dates_can_be_drawn(world, model, tmp_path):
    timbers = [Timber(f"T{number}", world.rng.uniform(0.5, 2.0, 40), "TSCA") for number in range(2)]
    save(plot_building(date_building(timbers, location=PLACE, model=model)), tmp_path / "none.png")
