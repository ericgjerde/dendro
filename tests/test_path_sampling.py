"""Regression tests for the profile along a path and for the one-line ring picker."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dendro.imaging.path_sampler import (
    ProfileSample,
    SamplePath,
    _pick_peaks,
    _sample_profile,
    profile_to_ring_positions,
    sample_along_path,
)
from dendro.imaging.ring_detector import _calculate_gradient, _find_boundaries, to_grayscale


def _rings(jumps: list[float], ring_px: int = 40) -> np.ndarray:
    return np.concatenate([np.linspace(200.0, 200.0 - j, ring_px, endpoint=False) for j in jumps])


def _profile(values: np.ndarray, dpi: int = 1200) -> ProfileSample:
    positions = np.arange(len(values), dtype=np.float64)
    path = SamplePath.from_points([(0, 0), (len(values) - 1, 0)])
    return ProfileSample(values, positions, positions * 25.4 / dpi, path, dpi)


def test_one_crack_does_not_hide_the_rings():
    # The cutoff was a share of the largest gradient on the path, so one black crack removed every ring.
    profile = _rings([60.0] * 20)
    clean = _find_boundaries(_calculate_gradient(profile), 15, 400, 0.5)
    damaged = profile.copy()
    damaged[410:416] = 0.0
    found = _find_boundaries(_calculate_gradient(damaged), 15, 400, 0.5)
    assert len(clean) == 19
    away = [b for b in clean if abs(b - 413) > 20]
    assert set(away) <= set(found)
    largest = _calculate_gradient(damaged)
    assert (largest[away] < 0.3 * largest.max()).all()  # the old cutoff of 0.3 removed them all

    whole, _ = profile_to_ring_positions(_profile(damaged), sensitivity=0.5, min_width_mm=0.2)
    assert len(whole) >= 18


def test_a_flat_peak_has_the_same_place_on_every_processor():
    # Rounding errors made several equal peaks out of one, and an unstable sort chose between them.
    gradient = np.zeros(800)
    for place in range(50, 800, 100):
        gradient[place - 2 : place + 3] = 10.0
    noisy = gradient * (1.0 - 1e-15 * np.random.default_rng(1).integers(0, 9, 800))
    assert _pick_peaks(gradient, 15, 100, 0.5).tolist() == list(range(50, 800, 100))
    assert _pick_peaks(noisy, 15, 100, 0.5).tolist() == list(range(50, 800, 100))


def test_max_distance_sets_the_stretches_that_show_a_typical_peak():
    # max_distance was accepted and never used.
    gradient = np.zeros(800)
    gradient[20::40] = 10.0
    gradient[[120, 440, 760]] = 200.0
    # Three marks fall in 3 of 16 stretches of 50 samples and in 3 of 8 stretches of 100 samples.
    assert len(_pick_peaks(gradient, 10, 50, 0.5)) == 23
    assert _pick_peaks(gradient, 10, 1000, 0.5).tolist() == [120, 440, 760]


def test_a_wide_ring_gets_no_extra_boundary():
    # Rings wider than the expected maximum are common in fast-grown trees.
    jumps = [100.0] * 5 + [20.0] + [100.0] * 5
    profile = _profile(_rings(jumps))
    for widest in (10.0, 1.2):
        boundaries, _ = profile_to_ring_positions(profile, 0.5, 0.2, max_width_mm=widest)
        assert len(boundaries) == 9
        assert np.diff(boundaries).max() * 1200 / 25.4 == pytest.approx(80, abs=3)


def test_an_empty_or_flat_gradient_has_no_boundary():
    assert _pick_peaks(np.zeros(400), 10, 80, 0.5).size == 0
    assert _pick_peaks(np.array([]), 10, 80, 0.5).size == 0
    lonely = np.zeros(400)
    lonely[200] = 1.0
    assert _pick_peaks(lonely, 10, 80, 0.5).tolist() == [200]


def test_a_sample_reads_the_nearest_pixel():
    # Coordinates were cut to the pixel on the left, so profiles lay half a pixel beside the clicked line.
    image = np.tile(np.arange(100, dtype=np.uint8), (60, 1)).T.copy()  # value = row
    level = sample_along_path(image, [(5, 20), (45, 20)], sample_width=1)
    assert set(level.intensities) == {20.0}
    slanted = sample_along_path(image, [(0, 10), (40, 50)], sample_width=1)
    exact = slanted.path.interpolate(len(slanted.intensities))[:, 1]
    assert np.abs(slanted.intensities - exact).max() <= 0.5 + 1e-9
    assert abs(np.mean(slanted.intensities - exact)) < 0.05


def test_chunks_of_a_long_path_join_without_a_seam():
    rng = np.random.default_rng(4)
    image = rng.integers(0, 4096, (300, 5000), dtype=np.uint16)
    path = SamplePath.from_points([(4, 3), (2500, 290), (4995, 10)])
    result = sample_along_path(image, path, sample_width=5)
    points = np.floor(path.interpolate(len(result.intensities)) + 0.5).astype(int)
    for i in (0, 1, 1023, 1024, 1025, 2048, 3000, len(points) - 1):
        x, y = points[i]
        square = image[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        assert result.intensities[i] == pytest.approx(square.mean())


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_color_profile_equals_the_profile_of_the_converted_image(channels, dtype):
    rng = np.random.default_rng(7)
    color = rng.integers(0, np.iinfo(dtype).max, (120, 900, channels), dtype=dtype)
    path = SamplePath.from_points([(890, 100), (300, 20), (3, 60)])
    part = _sample_profile(color, path, 1200, to_gray=to_grayscale).intensities
    code = cv2.COLOR_BGR2GRAY if channels == 3 else cv2.COLOR_BGRA2GRAY
    whole = sample_along_path(cv2.cvtColor(color, code), path).intensities
    assert np.array_equal(part, whole)
    with pytest.raises(ValueError, match="grayscale"):
        sample_along_path(color, path)


def test_even_widths_count_as_the_next_odd_number():
    image = np.random.default_rng(1).integers(0, 255, (50, 200), dtype=np.uint8)
    path = [(5, 25), (190, 25)]
    four, five = (sample_along_path(image, path, sample_width=w).intensities for w in (4, 5))
    assert np.array_equal(four, five)


@pytest.mark.parametrize("dpi", [300, 1200, 4800])
def test_smoothing_covers_the_same_wood_at_every_resolution(dpi):
    # Without the spacing, smoothing followed the length of the path: the same wood changed on a longer path.
    spacing = 25.4 / dpi
    x = np.arange(0, 60, spacing)
    profile = 150 - 80 * ((x / 1.5) % 1.0)
    short, long = _calculate_gradient(profile, spacing), _calculate_gradient(np.tile(profile, 4), spacing)
    middle = slice(len(profile) // 4, len(profile) // 2)
    assert np.allclose(short[middle], long[middle])
