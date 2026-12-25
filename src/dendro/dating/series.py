"""Turn ring widths into the year-to-year signal that trees share.

References and samples must pass through the same steps, so this module is the
only place where they are defined:

1. Take logarithms. Growth varies in proportion to its level.
2. Remove the trend of age and stand history with a 32-year spline.
3. Remove persistence (a good year helps the next one) with an AR(1) model.
4. Even out slow changes in variability along the series.
5. Compress extreme values, so one damaged ring cannot decide a date.

The result has mean 0 and variance 1.
"""

from __future__ import annotations

import numpy as np

from ..crossdating.detrend import cook_peters_spline

SPLINE_PERIOD = 32.0
VARIANCE_WINDOW = 20.0
SQUASH = 2.5
MIN_RINGS = 20


def standardize_widths(widths: np.ndarray) -> np.ndarray:
    """Return the standardized signal of one oldest-to-newest ring-width series.

    ``NaN`` marks a ring that was not measured and stays ``NaN``. A width of 0
    marks a ring that is known to be absent on this radius. It is evidence of a
    very narrow ring, so it counts as half the narrowest measured width.
    """
    values = np.asarray(widths, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("Expected a one-dimensional series of ring widths.")
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Ring widths cannot be negative or infinite.")
    measured = np.isfinite(values)
    positive = measured & (values > 0)
    if np.count_nonzero(positive) < MIN_RINGS:
        raise ValueError(f"At least {MIN_RINGS} measured rings are required.")
    filled = np.where(measured, values, np.nan)
    filled[measured & ~positive] = 0.5 * values[positive].min()

    logs = np.log(filled)
    period = min(SPLINE_PERIOD, max(4.0, len(values) * 0.8))
    residual = _remove_persistence(logs - cook_peters_spline(logs, period, measured), measured)
    signal = _unit(residual)

    # Local variance: a Gaussian window with a prior worth about one window of
    # ordinary rings, so short series are hardly changed.
    reach = int(3 * VARIANCE_WINDOW)
    window = np.exp(-0.5 * (np.arange(-reach, reach + 1) / VARIANCE_WINDOW) ** 2)
    squares = np.where(measured, np.minimum(signal**2, 9.0), 0.0)
    power = np.convolve(squares, window)[reach : reach + len(values)]
    weight = np.convolve(measured.astype(float), window)[reach : reach + len(values)]
    signal = _unit(signal / np.sqrt((power + VARIANCE_WINDOW) / (weight + VARIANCE_WINDOW)))
    return _unit(SQUASH * np.tanh(signal / SQUASH))


def _unit(values: np.ndarray) -> np.ndarray:
    spread = float(np.nanstd(values))
    if not spread > 1e-9:
        raise ValueError("The ring widths do not vary, so they cannot be dated.")
    return (values - np.nanmean(values)) / spread


def _remove_persistence(values: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Yule-Walker AR(1) residuals. A ring after a gap keeps its own value."""
    centered = np.where(measured, values - values[measured].mean(), 0.0)
    pairs = measured[:-1] & measured[1:]
    variance = float((centered[measured] ** 2).mean())
    if variance <= 0 or np.count_nonzero(pairs) <= 5:
        return np.where(measured, centered, np.nan)
    phi = float(np.clip((centered[:-1][pairs] * centered[1:][pairs]).mean() / variance, -0.99, 0.99))
    residual = centered.copy()
    residual[1:] -= phi * centered[:-1]
    return np.where(measured, residual, np.nan)
