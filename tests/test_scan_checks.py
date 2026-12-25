"""DPI and contrast checks on scans."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from dendro.cli.main import cli
from dendro.imaging.ring_detector import detect_rings, estimate_dpi
from dendro.imaging.scan_checks import check_contrast, check_dpi, choose_dpi, read_dpi, used_bit_depth


def _scan(path: Path, dpi: tuple[float, float] | None, size: tuple[int, int] = (60, 40), **options) -> Path:
    if dpi:
        options["dpi"] = dpi
    Image.new("L", size, 128).save(path, **options)
    return path


@pytest.mark.parametrize("suffix", [".tif", ".png", ".jpg", ".bmp"])
@pytest.mark.parametrize("dpi", [300, 1200, 2400, 4800])
def test_stored_resolution_is_not_truncated(tmp_path, suffix, dpi):
    # PNG and BMP store whole pixels per metre: 1200 DPI comes back as 1199.9976 and was cut to 1199.
    path = _scan(tmp_path / f"scan{suffix}", (dpi, dpi))
    assert read_dpi(path) == (dpi, dpi)
    assert estimate_dpi(path) == dpi
    assert check_dpi(path, dpi).status == "match"


def test_resolution_in_dots_per_centimetre_is_converted(tmp_path):
    path = tmp_path / "scan.tif"
    Image.new("L", (30, 20)).save(path, resolution_unit=3, x_resolution=1200 / 2.54, y_resolution=1200 / 2.54)
    assert estimate_dpi(path) == 1200


def test_resolution_of_very_large_scans_is_read(tmp_path, monkeypatch):
    # Image.open refuses images above its pixel limit, so estimate_dpi returned None for large scans.
    path = _scan(tmp_path / "large.tif", (2400, 2400), size=(200, 200))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert estimate_dpi(path) == 2400
    assert check_dpi(path, 2400).ok


def test_wrong_resolution_is_reported_with_its_effect(tmp_path):
    check = check_dpi(_scan(tmp_path / "scan.png", (2400, 2400)), 1200)
    assert check.status == "mismatch" and not check.ok
    assert check.width_error == pytest.approx(2.0)
    assert "2400 DPI" in check.message and "1200 DPI" in check.message and "factor of 2" in check.message
    with pytest.raises(ValueError, match="2400 DPI"):
        check.raise_on_conflict()


def test_small_differences_are_accepted(tmp_path):
    path = _scan(tmp_path / "scan.png", (1200, 1200))
    assert check_dpi(path, 1203).status == "match"
    assert check_dpi(path, 1210).status == "mismatch"


def test_unequal_directions_are_a_conflict(tmp_path):
    path = _scan(tmp_path / "scan.tif", (1200, 600))
    check = check_dpi(path, 1200)
    assert check.status == "unequal"
    assert estimate_dpi(path) is None
    with pytest.raises(ValueError, match="600 DPI down"):
        check.raise_on_conflict()


@pytest.mark.parametrize("dpi", [72, 96])
def test_placeholder_resolution_is_not_an_error(tmp_path, dpi):
    check = check_dpi(_scan(tmp_path / "scan.png", (dpi, dpi)), 1200)
    assert check.status == "placeholder" and not check.ok
    check.raise_on_conflict()
    assert check_dpi(_scan(tmp_path / "photo.png", (dpi, dpi)), dpi).status == "match"


def test_missing_resolution(tmp_path):
    check = check_dpi(_scan(tmp_path / "scan.png", None), 1200)
    assert check.status == "missing" and check.ok and check.stored is None
    assert "1200 DPI" in check.message


def test_files_that_are_not_images_have_no_resolution(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("no image")
    assert read_dpi(path) is None
    with pytest.raises(OSError):
        read_dpi(tmp_path / "absent.tif")
    assert estimate_dpi(tmp_path / "absent.tif") is None


@pytest.mark.parametrize("dpi", [0, -300, float("nan"), float("inf")])
def test_invalid_requests_are_rejected(tmp_path, dpi):
    with pytest.raises(ValueError, match="DPI"):
        check_dpi(_scan(tmp_path / "scan.png", (1200, 1200)), dpi)


def test_choice_of_the_resolution(tmp_path):
    stored = _scan(tmp_path / "stored.tif", (2400, 2400))
    assert choose_dpi(stored).requested == 2400
    assert choose_dpi(stored, 1200).requested == 1200 and choose_dpi(stored, 1200).status == "mismatch"
    placeholder = choose_dpi(_scan(tmp_path / "photo.png", (72, 72)))
    assert placeholder.requested == 1200 and placeholder.status == "placeholder"
    assert choose_dpi(_scan(tmp_path / "plain.png", None)).requested == 1200
    assert choose_dpi(_scan(tmp_path / "unequal.tif", (1200, 600))).status == "unequal"


@pytest.mark.parametrize(
    "stored, arguments, used, warning",
    [
        ((2400, 2400), [], 2400, None),
        ((2400, 2400), ["--dpi", "1200"], 1200, "every ring width is wrong by a factor of 2"),
        ((1200, 1200), ["--dpi", "1200"], 1200, None),
        (None, [], 1200, "states no resolution"),
    ],
)
def test_measure_command_states_the_resolution_it_uses(tmp_path, monkeypatch, stored, arguments, used, warning):
    seen = {}

    class Viewer:
        def __init__(self, **options):
            seen.update(options)

        def show(self):
            pass

    monkeypatch.setattr("dendro.imaging.viewer.MeasurementViewer", Viewer)
    path = _scan(tmp_path / "scan.tif", stored)
    result = CliRunner().invoke(cli, ["measure", str(path), *arguments])
    assert result.exit_code == 0, result.output
    assert seen["dpi"] == used
    assert f"Resolution: {used} DPI" in result.output
    assert (warning in result.output) if warning else ("Warning" not in result.output)


@pytest.mark.parametrize("bits", [8, 12, 16])
def test_contrast_check_does_not_depend_on_the_bit_depth(bits):
    # The old rule was a standard deviation below 5, which a 16-bit scan of blank wood passes easily.
    scale = 2**bits - 1
    wave = np.sin(np.linspace(0, 60, 2000))
    strong = np.clip(0.6 + 0.35 * wave, 0, 1) * scale
    weak = (0.96 + 0.01 * wave) * scale
    assert not check_contrast(strong).low
    assert check_contrast(weak).low
    assert np.std(weak) > 5 or bits == 8
    assert check_contrast(weak, bit_depth=bits).share == pytest.approx(0.01 / np.sqrt(2), rel=0.05)


def test_bit_depth_in_use():
    assert used_bit_depth(np.array([0, 200, 255])) == 8
    assert used_bit_depth(np.linspace(0, 4095, 5000)) == 12
    hot = np.linspace(0, 4095, 5000)
    hot[0] = 65535
    assert used_bit_depth(hot) == 12
    assert used_bit_depth(np.array([0, 60000])) == 16
    assert check_contrast(np.array([])).low


def test_detection_warns_about_a_wrong_resolution(tmp_path):
    rng = np.random.default_rng(1)
    image = (120 + 60 * np.sin(np.arange(800) / 8) + rng.normal(0, 4, (60, 800))).clip(0, 255).astype(np.uint8)
    path = tmp_path / "scan.png"
    Image.fromarray(image).save(path, dpi=(2400, 2400))
    right = detect_rings(path, [(10, 30), (790, 30)], dpi=2400)
    wrong = detect_rings(path, [(10, 30), (790, 30)], dpi=1200)
    assert right.dpi_check.status == "match" and not any("DPI was given" in w for w in right.warnings)
    assert wrong.dpi_check.status == "mismatch" and "DPI was given" in wrong.warnings[0]
