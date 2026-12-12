"""Small, data-independent checks for the material control study helpers."""

import numpy as np

from dendro.materials.catalog import infer_material_group_from_species
from dendro.reference.tucson_parser import RingWidthSeries
from scripts.validate_material_controls import (
    _material_outcome,
    extract_complete_window,
)


def test_extract_complete_window_preserves_the_requested_calendar_span():
    source = np.arange(81, dtype=np.float64) + 0.1
    series = RingWidthSeries("SAMPLE", 1700, 1780, source)

    window, reason = extract_complete_window(series)

    assert reason is None
    assert window is not None
    assert len(window) == 79
    np.testing.assert_array_equal(window, source[1:80])


def test_extract_complete_window_excludes_gaps_and_zero_widths():
    widths_with_gap = np.ones(79, dtype=np.float64)
    widths_with_gap[38] = np.nan
    gap_series = RingWidthSeries("GAP", 1701, 1779, widths_with_gap)
    zero_series = RingWidthSeries("ZERO", 1701, 1779, np.zeros(79, dtype=np.float64))

    assert extract_complete_window(gap_series) == (None, "missing_or_nonfinite_width")
    assert extract_complete_window(zero_series) == (None, "nonpositive_width")


def test_qusp_species_is_included_as_oak_and_recommendations_are_classified():
    assert infer_material_group_from_species("QUSP") == "oak"
    assert _material_outcome("oak", "oak") == "correct"
    assert _material_outcome("oak", "hemlock") == "false"
    assert _material_outcome("oak", None) == "abstained"
