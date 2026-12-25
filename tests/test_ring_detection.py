"""Ring detection on drawn wood with known boundaries: widths, tilt, defects, direction and image formats.

Accuracy on real wood is measured by scripts/validate_imaging.py, not here.
"""

from __future__ import annotations

import numpy as np
import pytest

from dendro.imaging import ring_detector as D
from dendro.imaging import ring_network as N

DPI = 1200
MM = DPI / 25.4  # pixels per millimetre
WIDTHS_MM = np.array([1.2, 0.8, 1.5, 0.9, 0.6, 1.1, 1.4, 0.7, 1.0, 1.3, 0.8, 1.2, 0.9, 1.1, 0.5, 1.0])


def _wood(degrees: float = 0.0, height: int = 240, noise: float = 0.02, start_mm: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Conifer rings with the bark on the left. Return brightness from 0 to 1 and the boundaries at mid height.

    From left to right each ring starts with dark latewood and gets brighter. ``degrees``
    is the tilt of the rings, and ``WIDTHS_MM`` are the widths at right angles to them.
    """
    tilt = np.radians(degrees)
    along = np.concatenate([[0.0], np.cumsum(WIDTHS_MM)]) / np.cos(tilt) + start_mm
    count = int((along[-1] + start_mm) * MM)
    y, x = np.mgrid[0:height, 0:count]
    place = x + np.tan(tilt) * (y - height // 2)
    edges = along * MM
    ring = np.searchsorted(edges, place, side="right")
    left = np.concatenate([[edges[0] - 1.2 * MM], edges])[np.minimum(ring, len(edges))]
    right = np.concatenate([edges, [edges[-1] + 1.2 * MM]])[np.minimum(ring, len(edges))]
    share = np.clip((place - left) / (right - left), 0, 1)
    image = 0.35 + 0.45 * np.clip(share / 0.55, 0, 1) ** 1.5
    return image + np.random.default_rng(0).normal(0, noise, image.shape), edges


def _as_uint16(image: np.ndarray) -> np.ndarray:
    return np.clip(image * 65535, 0, 65535).astype(np.uint16)


def _path(image: np.ndarray) -> list[tuple[int, int]]:
    row = image.shape[0] // 2
    return [(0, row), (image.shape[1] - 1, row)]


def _places(result: D.DetectionResult) -> np.ndarray:
    return np.array([b.position for b in result.boundaries]) * result.path_length_mm


def test_boundaries_widths_and_intervals_belong_together():
    image, edges = _wood()
    result = D.detect_rings_in_array(_as_uint16(image), _path(image), dpi=DPI)
    np.testing.assert_allclose(_places(result), edges / MM, atol=0.05)
    np.testing.assert_allclose(result.ring_widths, WIDTHS_MM, atol=0.05)
    np.testing.assert_allclose(result.ring_widths, np.diff(_places(result)))

    assert result.boundaries[0].width_before is None
    assert [b.width_before for b in result.boundaries[1:]] == pytest.approx(result.ring_widths)
    assert [b.pixel_position for b in result.boundaries] == pytest.approx(edges, abs=2.5)
    assert all(0.5 <= b.confidence <= 1 for b in result.boundaries)

    # One interval on each side of every boundary; together they cover the path.
    assert len(result.intervals) == len(result.boundaries) + 1
    assert [i.complete for i in result.intervals] == [False, *[True] * len(WIDTHS_MM), False]
    assert result.intervals[0].start_mm == 0
    assert result.intervals[-1].end_mm == pytest.approx(result.path_length_mm)
    assert sum(i.width_mm for i in result.intervals) == pytest.approx(result.path_length_mm)
    assert all(0 <= i.missed_probability <= 1 for i in result.intervals)
    assert len(result.boundary_probability) == len(result.profile) == len(result.gradient)
    assert result.direction_agrees is True


@pytest.mark.parametrize("degrees", [-35, -20, 0, 20, 35])
def test_perpendicular_widths_correct_an_oblique_path_and_raw_widths_stay(degrees):
    image, edges = _wood(degrees)
    result = D.detect_rings_in_array(_as_uint16(image), _path(image), dpi=DPI)
    raw = WIDTHS_MM / np.cos(np.radians(degrees))
    np.testing.assert_allclose(result.ring_widths, raw, rtol=0.06)
    np.testing.assert_allclose(result.ring_widths_perpendicular, WIDTHS_MM, rtol=0.06)
    assert result.ring_widths_perpendicular.sum() == pytest.approx(WIDTHS_MM.sum(), rel=0.015)
    rings = [i for i in result.intervals if i.complete]
    assert [i.width_mm for i in rings] == pytest.approx(result.ring_widths)
    assert [i.width_perpendicular_mm for i in rings] == pytest.approx(result.ring_widths_perpendicular)
    assert np.median([i.tilt_degrees for i in rings]) == pytest.approx(abs(degrees), abs=2)
    assert any("angle" in w for w in result.warnings) == (abs(degrees) >= 20)


def test_cracks_and_pen_marks_do_not_hide_rings():
    # Both used to raise the threshold, which was a share of the largest gradient on the whole path.
    image, edges = _wood()
    marked = image.copy()
    crack, scratch = edges[3] + 0.4 * MM, edges[9] + 0.6 * MM
    marked[:, int(crack) :][:, :9] = -0.6  # much darker than any latewood
    marked[60:180, int(scratch) :][:, :7] = 1.8  # bright, across part of the band
    result = D.detect_rings_in_array(_as_uint16(marked / 2.4 + 0.25), _path(image), dpi=DPI)
    distance = np.abs(_places(result)[:, None] - edges[None, :] / MM)
    assert (distance.min(axis=0) < 0.06).all()  # every ring is found
    # A mark can be taken for a boundary. Nothing else may be added.
    for place in _places(result)[distance.min(axis=1) > 0.06]:
        assert min(abs(place - crack / MM), abs(place - scratch / MM)) < 0.3


class _FixedModel:
    """Stands in for the networks and gives planned probabilities in the direction of the path."""

    def __init__(self, evidence: dict[int, float]):
        self.evidence = evidence
        self.calls = 0

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        out = np.full((1, features.shape[2]), 1e-6)
        if self.calls == 0:
            for sample, value in self.evidence.items():
                out[0, sample] = value
        self.calls += 1
        return out


def test_rejected_evidence_becomes_a_possible_missed_ring_in_the_right_interval():
    image, _ = _wood()
    model = _FixedModel({100: 0.98, 200: 0.95, 300: 0.4, 400: 0.99, 500: 0.7})
    result = D.detect_rings_in_array(_as_uint16(image), _path(image), dpi=DPI, model=model)
    assert model.calls == 2  # the second call looks at the opposite direction
    assert [b.pixel_position for b in result.boundaries] == [100, 200, 400, 500]
    assert [b.confidence for b in result.boundaries] == pytest.approx([0.98, 0.95, 0.99, 0.7], abs=0.001)
    assert [i.missed_probability for i in result.intervals] == pytest.approx([0, 0, 0.4, 0, 0], abs=0.002)
    first, second = result.review_list(0.1)
    assert (first.kind, first.index) == ("interval", 2)
    assert first.start_mm < 300 / MM < first.end_mm
    assert (second.kind, second.index) == ("boundary", 3)
    assert result.expected_errors == pytest.approx(0.02 + 0.05 + 0.01 + 0.3 + 0.4, abs=0.005)
    assert any("Places that need a review: 2." in w for w in result.warnings)


def test_review_list_puts_the_weakest_places_first():
    boundaries = [D.RingBoundary(0.2, 20, 0.99), D.RingBoundary(0.5, 50, 0.6), D.RingBoundary(0.8, 80, 0.97)]
    intervals = [
        D.RingInterval(a, b, b - a, b - a, 0.0, p, expected, 0 < a and b < 10)
        for a, b, p, expected in ((0, 2, 0.0, 0.0), (2, 5, 0.7, 1.4), (5, 8, 0.02, 0.02), (8, 10, 0.1, 0.1))
    ]
    empty = np.array([])
    result = D.DetectionResult(boundaries, np.array([3.0, 3.0]), empty, empty, 10.0, DPI, [], intervals)
    items = result.review_list()
    assert [(i.kind, i.index) for i in items] == [("interval", 1), ("boundary", 1), ("interval", 3)]
    assert [i.risk for i in items] == pytest.approx([0.7, 0.4, 0.1])
    assert (items[0].start_mm, items[0].end_mm) == (2, 5)
    assert items[1].start_mm == items[1].end_mm == pytest.approx(5.0)
    assert len(result.review_list(0.0)) == 7
    # The gap from 2 to 5 mm may hide more than one ring, so it counts with 1.4 expected errors.
    assert result.expected_errors == pytest.approx(0.01 + 0.4 + 0.03 + 0.0 + 1.4 + 0.02 + 0.1)


def test_a_path_from_pith_to_bark_is_noticed():
    image, _ = _wood()
    points = _path(image)
    result = D.detect_rings_in_array(_as_uint16(image), points[::-1], dpi=DPI)
    assert result.direction_agrees is False
    assert any("from the pith to the bark" in w for w in result.warnings)


def test_direction_stays_open_without_enough_evidence():
    quiet = np.full(500, 0.01)
    assert D._direction_agrees(quiet, quiet) is None
    rings = quiet.copy()
    rings[50::50] = 0.98
    assert D._direction_agrees(rings, quiet) is True
    assert D._direction_agrees(quiet, rings) is False
    assert D._direction_agrees(rings, rings) is None


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [None, 1, 2, 3, 4])
def test_formats_give_the_same_rings(dtype, channels):
    image, edges = _wood()
    full = {np.uint8: 255, np.uint16: 65535, np.float32: 1.0}[dtype]
    pixels = np.clip(image * full, 0, full).astype(dtype)
    if channels:
        pixels = np.repeat(pixels[:, :, None], channels, axis=2)
        if channels in (2, 4):
            pixels[:, :, -1] = full  # transparency
    result = D.detect_rings_in_array(pixels, _path(image), dpi=DPI)
    np.testing.assert_allclose(_places(result), edges / MM, atol=0.06)


def test_file_and_array_give_the_same_result(tmp_path):
    cv2 = pytest.importorskip("cv2")
    image, _ = _wood()
    pixels = _as_uint16(image)
    assert cv2.imwrite(str(tmp_path / "scan.tif"), pixels)
    from_file = D.detect_rings(tmp_path / "scan.tif", _path(image), dpi=DPI)
    in_memory = D.detect_rings_in_array(pixels, _path(image), dpi=DPI)
    np.testing.assert_array_equal(from_file.ring_widths, in_memory.ring_widths)
    assert [b.confidence for b in from_file.boundaries] == [b.confidence for b in in_memory.boundaries]
    assert from_file.dpi_check is not None and in_memory.dpi_check is None


def test_wood_without_rings_and_blank_images():
    # 19 mm of plain texture: few boundaries, all marked as doubtful.
    found = []
    for seed in range(5):
        texture = _as_uint16(0.6 + np.random.default_rng(seed).normal(0, 0.03, (200, 900)))
        result = D.detect_rings_in_array(texture, [(0, 100), (899, 100)], dpi=DPI)
        assert result.direction_agrees is None
        found.append([b.confidence for b in result.boundaries])
    assert np.mean([len(f) for f in found]) <= 3
    assert max((c for f in found for c in f), default=0) < 0.8
    blank = D.detect_rings_in_array(np.full((200, 900), 30000, np.uint16), [(0, 100), (899, 100)], dpi=DPI)
    assert blank.boundaries == [] and len(blank.ring_widths) == 0 and len(blank.intervals) == 1
    assert any("Low contrast" in w for w in blank.warnings)


def test_warnings_name_narrow_and_wide_rings():
    image, edges = _wood()
    coarse = D.detect_rings_in_array(_as_uint16(image), _path(image), dpi=DPI, max_ring_width_mm=1.35)
    assert any("wider than the expected maximum of 1.35 mm" in w for w in coarse.warnings)
    fine = D.detect_rings_in_array(_as_uint16(image), _path(image), dpi=DPI)
    assert not any("narrower than 5 pixels" in w or "wider than" in w for w in fine.warnings)
    result = D.DetectionResult(
        [], np.array([0.05]), np.linspace(0, 200, 50), np.zeros(50), 1.0, DPI, [],
        [D.RingInterval(0.1, 0.15, 0.05, 0.05, 0.0, 0.0)],
    )
    assert any(w.startswith("Rings narrower than 5 pixels") and ": 1." in w for w in D._warnings(result, 10.0))


@pytest.mark.parametrize(
    "options",
    [{"dpi": 0}, {"dpi": np.nan}, {"min_ring_width_mm": 0}, {"min_ring_width_mm": 2, "max_ring_width_mm": 1},
     {"sensitivity": 1.5}, {"sensitivity": np.nan}],
)
def test_invalid_options_are_rejected(options):
    image, _ = _wood()
    with pytest.raises(ValueError):
        D.detect_rings_in_array(_as_uint16(image), _path(image), **options)


def test_long_paths_are_processed_in_pieces_without_a_seam(monkeypatch):
    network = N.load_model().networks[0]
    features = np.random.default_rng(0).normal(size=(3, 8, 9000)).astype(np.float32)
    whole = network._run(features)
    monkeypatch.setattr(N, "_PIECE", 2048)
    np.testing.assert_allclose(network.log_odds(features), whole, atol=0.02)


def test_packed_networks_come_back_unchanged():
    rng = np.random.default_rng(0)
    shapes = {"stem0": (4, 3, 5), "mix0": (6, 12, 1), "down0": (6, 6, 5), "down1": (6, 6, 5), "up0": (6, 6, 5), "head0": (1, 6, 1)}
    network = {}
    for name, shape in shapes.items():
        network[f"{name}.weight"] = rng.normal(0, 0.05, shape).astype(np.float16)
        network[f"{name}.bias"] = rng.normal(0, 0.05, shape[0]).astype(np.float16)
    model = N.unpack_model(N.pack_model([network, network]))
    assert len(model.networks) == 2
    first = model.networks[0]
    np.testing.assert_array_equal(first.down[1][0], network["down1.weight"].astype(np.float32))
    np.testing.assert_array_equal(first.head[1], network["head0.bias"].astype(np.float32))
    probability = model.probabilities(np.zeros((3, 8, 37), np.float32))
    assert probability.shape == (2, 37) and ((probability > 0) & (probability < 1)).all()


def test_images_beyond_the_opencv_limit_give_a_clear_error(tmp_path):
    # A header that states 40,000 x 40,000 pixels is enough: OpenCV stops before it reads any pixel.
    import struct
    import zlib

    def chunk(name: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))

    header = chunk(b"IHDR", struct.pack(">IIBBBBB", 40_000, 40_000, 8, 0, 0, 0, 0))
    path = tmp_path / "huge.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + header + chunk(b"IDAT", zlib.compress(b"\0")) + chunk(b"IEND", b""))
    with pytest.raises(ValueError, match="Crop"):
        D.load_image(path)
