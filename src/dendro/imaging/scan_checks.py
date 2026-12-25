"""
Checks on a scan before its ring widths are used: resolution and contrast.

Every ring width is a pixel count divided by the resolution, so a wrong DPI
value scales the whole series. ``check_dpi`` compares the value that the user
gave with the value stored in the file.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Programs write these values when they do not know the resolution.
PLACEHOLDER_DPI = (72, 96)
# A scan has low contrast when the brightness along the path varies by less than this
# share of its bit depth. For an 8-bit scan that is a standard deviation of 5 levels.
MIN_CONTRAST_SHARE = 5.0 / 255.0


@dataclass(frozen=True)
class DpiCheck:
    """Result of comparing a DPI value with the resolution stored in an image file.

    ``status`` is one of:

    - ``"match"``: the file states the same resolution.
    - ``"mismatch"``: the file states another resolution. Ring widths are wrong
      by the factor ``width_error`` if the file is right.
    - ``"unequal"``: the file states different horizontal and vertical values.
    - ``"placeholder"``: the file states 72 or 96 DPI, which programs often write
      without knowing the resolution.
    - ``"missing"``: the file states no resolution.
    """

    requested: float
    stored: tuple[float, float] | None
    status: str
    message: str | None
    width_error: float | None = None

    @property
    def ok(self) -> bool:
        """True when nothing speaks against the requested value."""
        return self.status in ("match", "missing")

    def raise_on_conflict(self) -> None:
        """Raise ``ValueError`` when the file states another resolution."""
        if self.status in ("mismatch", "unequal"):
            raise ValueError(self.message)


def read_dpi(image_path: str | Path) -> tuple[float, float] | None:
    """Read the horizontal and vertical resolution stored in an image file, in dots per inch.

    Returns None when the file states no usable resolution. Raises ``OSError``
    when the file cannot be read. Only the header is read, so the size of the
    scan does not matter.
    """
    from PIL import Image, UnidentifiedImageError
    from PIL.BmpImagePlugin import BmpImageFile
    from PIL.JpegImagePlugin import JpegImageFile
    from PIL.PngImagePlugin import PngImageFile
    from PIL.TiffImagePlugin import TiffImageFile

    info = None
    # Image.open refuses scans above about 179 megapixels. The format classes do not.
    for reader in (TiffImageFile, PngImageFile, JpegImageFile, BmpImageFile):
        try:
            with reader(image_path) as image:
                info = image.info
            break
        except SyntaxError:  # Pillow's signal for "another format".
            continue
    if info is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(image_path) as image:
                    info = image.info
        except (UnidentifiedImageError, Image.DecompressionBombError):
            return None
    try:
        x, y = (float(value) for value in info["dpi"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    # Some formats store whole pixels per metre: 1200 DPI becomes 1199.9976.
    x, y = (round(v) if abs(v - round(v)) < 0.02 else v for v in (x, y))
    if not (np.isfinite(x) and np.isfinite(y)) or min(x, y) <= 1:
        return None
    return float(x), float(y)


def check_dpi(image_path: str | Path, dpi: float, tolerance: float = 0.005) -> DpiCheck:
    """Compare ``dpi`` with the resolution stored in the image file.

    Args:
        image_path: The scan.
        dpi: The resolution that will be used for measuring.
        tolerance: Largest relative difference that counts as equal.
    """
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError("DPI must be finite and positive")
    stored = read_dpi(image_path)
    if stored is None:
        return DpiCheck(dpi, None, "missing", f"The image file states no resolution. Widths assume {dpi:g} DPI.")
    x, y = stored
    if abs(x - y) > tolerance * max(x, y):
        return DpiCheck(
            dpi, stored, "unequal",
            f"The image file states {x:g} DPI across and {y:g} DPI down. Ring widths need the same "
            "resolution in both directions. Scan again or resample the image.",
        )
    if abs(x - dpi) <= tolerance * dpi:
        return DpiCheck(dpi, stored, "match", None, x / dpi)
    if round(x) in PLACEHOLDER_DPI:
        return DpiCheck(
            dpi, stored, "placeholder",
            f"The image file states {x:g} DPI, which programs often write without knowing the resolution. "
            f"Widths assume {dpi:g} DPI. Compare this with the scanner setting.",
        )
    return DpiCheck(
        dpi, stored, "mismatch",
        f"The image file states {x:g} DPI, but {dpi:g} DPI was given. If the file is right, "
        f"every ring width is wrong by a factor of {x / dpi:.3g}.",
        x / dpi,
    )


def choose_dpi(image_path: str | Path, requested: float | None = None, default: float = 1200) -> DpiCheck:
    """Decide which resolution to measure with. The answer is ``.requested`` of the result.

    A requested value always wins and is compared with the file. Without one, the
    value stored in the file is used, unless it is missing, unequal or a
    placeholder. Then ``default`` is used and ``.message`` says so.
    """
    if requested is None:
        stored = read_dpi(image_path)
        if stored and abs(stored[0] - stored[1]) <= 0.005 * max(stored) and round(stored[0]) not in PLACEHOLDER_DPI:
            return DpiCheck(stored[0], stored, "match", None, 1.0)
        requested = default
    return check_dpi(image_path, requested)


@dataclass(frozen=True)
class ContrastCheck:
    """Brightness variation along a path, relative to the bit depth of the scan."""

    spread: float  # standard deviation of the brightness, in image units
    full_scale: float  # largest value at the bit depth that the scan uses
    share: float  # spread / full_scale
    message: str | None

    @property
    def low(self) -> bool:
        return self.message is not None


def used_bit_depth(values: np.ndarray) -> int:
    """Bits that the values need, ignoring a few hot pixels. A 12-bit scan in a 16-bit file gives 12."""
    values = np.asarray(values)
    if not values.size:
        return 8
    top = float(np.nanpercentile(values, 99.9))
    return max(8, int(np.ceil(np.log2(max(top, 1.0) + 1.0))))


def check_contrast(profile: np.ndarray, bit_depth: int | None = None) -> ContrastCheck:
    """Check whether the brightness along a path varies enough to show rings.

    The same wood gives the same answer at 8, 12 or 16 bits. ``bit_depth`` is
    taken from the values when it is not given.
    """
    profile = np.asarray(profile, dtype=np.float64)
    full_scale = float(2 ** (bit_depth or used_bit_depth(profile)) - 1)
    spread = float(np.nanstd(profile)) if profile.size else 0.0
    share = spread / full_scale
    message = None
    if share < MIN_CONTRAST_SHARE:
        message = (
            f"Low contrast along the path: the brightness varies by {100 * share:.1f} % of the range. "
            "Check the sanding, the focus and the exposure."
        )
    return ContrastCheck(spread, full_scale, share, message)
