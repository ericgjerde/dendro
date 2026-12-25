"""Straightened strips, local normalisation and the tilt of the rings."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dendro.imaging import strip as S
from dendro.imaging.path_sampler import SamplePath


def _tilted_rings(degrees: float, width: float = 24.0, size: tuple[int, int] = (161, 1200), noise: float = 6.0) -> np.ndarray:
    """Conifer-like rings from the bark (left) to the pith (right), tilted against the horizontal."""
    y, x = np.mgrid[: size[0], : size[1]].astype(np.float64)
    along = x - np.tan(np.radians(degrees)) * (y - size[0] / 2)
    phase = (along / width) % 1.0
    ring = 200.0 - 110.0 * np.clip(1.0 - phase / 0.5, 0.0, 1.0)
    return (ring + np.random.default_rng(0).normal(0, noise, size)).clip(0, 255).astype(np.uint8)


def test_strip_follows_the_path_and_marks_the_outside():
    image = np.tile(np.arange(300, dtype=np.uint8) % 200, (40, 1))
    image = (image + 3 * np.arange(40)[:, None]).astype(np.uint16)
    strip = S.sample_strip(image, SamplePath.from_points([(20, 5), (120, 5)]), half_width=8)
    assert strip.values.shape == (17, 101) and strip.spacing == pytest.approx(1.0)
    assert np.array_equal(strip.values[8], image[5, 20:121].astype(np.float32))
    # The normal of a path to the right points down in the image, so lane +3 lies three rows below.
    assert np.array_equal(strip.values[8 + 3], image[8, 20:121].astype(np.float32))
    assert np.isnan(strip.values[8 - 6]).all()  # row -1
    diagonal = S.sample_strip(image, SamplePath.from_points([(10, 10), (13, 14)]), half_width=0)
    assert diagonal.values[0, 0] == image[10, 10] and diagonal.values[0, -1] == image[14, 13]


def test_strip_works_beyond_the_image_width_that_opencv_can_address():
    image = np.zeros((12, 40_000), np.uint8)
    image[:, 36_000:] = 200
    strip = S.sample_strip(image, SamplePath.from_points([(100, 6), (39_900, 6)]), half_width=2)
    edge = np.flatnonzero(strip.values[2] > 100)[0]
    assert edge == 36_000 - 100


def test_color_is_converted_only_near_the_path_with_the_same_result():
    rng = np.random.default_rng(2)
    color = rng.integers(0, 65535, (80, 500, 3), dtype=np.uint16)
    path = SamplePath.from_points([(480, 60), (15, 22)])
    part = S.sample_strip(color, path, 6).values
    whole = S.sample_strip(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), path, 6).values
    assert np.array_equal(part, whole)


def test_reduced_samples_stand_for_the_middle_of_their_block():
    values = np.tile(np.arange(100, dtype=np.float32), (13, 1))
    strip = S.Strip(values, np.arange(-6.0, 7.0), 1.0)
    small = S.reduce_strip(strip, 4)
    assert small.values.shape == (3, 25) and small.spacing == 4.0
    assert small.values[1, 7] == pytest.approx(4 * 7 + 1.5)
    assert small.offsets == pytest.approx([-4.5, -0.5, 3.5])
    values[:, 50] = np.nan
    assert np.isnan(S.reduce_strip(strip, 4).values[:, 12]).all()


def test_a_crack_does_not_change_the_rings_elsewhere():
    clean = _tilted_rings(0)[40:80].astype(np.float32)
    damaged = clean.copy()
    damaged[:, 600:612] = 0.0
    before, _ = S.normalize_lanes(clean, 48)
    after, _ = S.normalize_lanes(damaged, 48)
    # Four running means over 48 samples follow each other, so the influence ends after 192 samples.
    far = np.r_[0:400, 812:1200]
    assert np.abs(before - after)[:, far].max() < 1e-3
    # Next to the crack the scale changes a little. The crack itself is limited.
    near = np.r_[560:590, 625:655]
    assert np.corrcoef(before[:, near].ravel(), after[:, near].ravel())[0, 1] > 0.98
    assert np.abs(after).max() <= 3.0


def test_normalisation_does_not_depend_on_the_scale_of_the_values():
    lanes = _tilted_rings(0)[40:80].astype(np.float32)
    small, _ = S.normalize_lanes(lanes, 48)
    large, _ = S.normalize_lanes(lanes * 257.0 + 500.0, 48)
    assert np.abs(small - large).max() < 2e-3
    flat, valid = S.normalize_lanes(np.full((9, 300), 77.0, np.float32), 48)
    assert not flat.any() and valid.all()


@pytest.mark.parametrize("degrees", [-45, -30, -12, 0, 12, 30, 45])
def test_tilt_is_found_and_removed(degrees):
    image = _tilted_rings(degrees)
    path = SamplePath.from_points([(60, 80), (1140, 80)])
    strip = S.sample_strip(image, path, 40)
    lanes, valid = S.normalize_lanes(strip.values, 48)
    slope, agreement = S.estimate_slope(lanes, valid, strip.offsets)
    middle = slice(100, -100)
    found = np.degrees(np.arctan(slope[middle]))
    assert np.abs(found - degrees).max() < 0.5
    assert agreement[middle].mean() > 0.5
    aligned = S.align_lanes(lanes, strip.offsets, slope)
    # Aligned lanes show the same rings: their mean keeps the contrast of a single lane, apart from its noise.
    assert aligned.mean(0)[middle].std() > 0.88 * lanes[40, middle].std()


def test_tilt_may_change_along_the_path():
    height, width = 161, 1600
    y, x = np.mgrid[:height, :width].astype(np.float64)
    # Arcs around a pith to the right of the image, below the path.
    radius = np.hypot(1900 - x, 260 - y)
    phase = (-radius / 24.0) % 1.0
    image = (200.0 - 110.0 * np.clip(1.0 - phase / 0.5, 0.0, 1.0)).astype(np.uint8)
    strip = S.sample_strip(image, SamplePath.from_points([(10, 80), (1590, 80)]), 40)
    lanes, valid = S.normalize_lanes(strip.values, 48)
    slope, _ = S.estimate_slope(lanes, valid, strip.offsets)
    at = np.arange(100, 1450)
    expected = -(260 - 80) / (1900 - 10 - at)  # dx/dy of a circle around the pith
    assert np.abs(np.arctan(slope[at]) - np.arctan(expected)).max() < np.radians(3)


@pytest.mark.parametrize("dpi, factor, lanes", [(300, 1, 1), (1200, 1, 1), (2400, 2, 1), (4800, 4, 1)])
def test_working_resolution_keeps_narrow_rings(dpi, factor, lanes):
    assert S.working_factor(dpi, 0.1) == factor
    samples = 0.1 * dpi / 25.4 / factor
    assert samples >= 4.0 or factor == 1


def test_features_have_the_same_shape_and_meaning_at_every_resolution():
    image = _tilted_rings(10)
    path = [(60, 80), (1140, 80)]
    fine = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    one = S.straighten(image, SamplePath.from_points(path), 1200, 0.1)
    two = S.straighten(fine, SamplePath.from_points([(2 * x, 2 * y) for x, y in path]), 2400, 0.1)
    assert one.features.shape[:2] == two.features.shape[:2] == (3, S.GROUPS)
    assert one.factor == 1 and two.factor == 2
    n = min(one.features.shape[2], two.features.shape[2])
    a, b = one.features[0].mean(0)[50 : n - 50], two.features[0].mean(0)[50 : n - 50]
    assert np.corrcoef(a, b)[0, 1] > 0.97


def test_bent_paths_and_paths_that_fold_back_are_accepted():
    image = _tilted_rings(0)
    for points in ([(50, 80), (400, 60), (1100, 90)], [(50, 80), (600, 80), (300, 80)]):
        result = S.straighten(image, SamplePath.from_points(points), 1200, 0.1)
        assert np.isfinite(result.features).all()
