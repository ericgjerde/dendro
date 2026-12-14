"""
Sliding correlation algorithms for cross-dating.

Cross-dating works by sliding a sample series along a reference chronology
and calculating correlation at each position. The position with highest
correlation indicates the calendar year assignment.

Key metrics:
- Pearson correlation coefficient (r)
- Student's t-value (measures statistical significance)
- Gleichläufigkeit (% of agreeing year-to-year signs)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.special import stdtr


@dataclass
class CorrelationResult:
    """Result of correlation at a single position."""

    position: int  # Year offset (sample start year if matched here)
    correlation: float  # Pearson r
    t_value: float  # Student's t
    p_value: float  # Statistical significance
    overlap: int  # Number of overlapping years
    gleichlauf: float  # Gleichläufigkeit (sign agreement)


# A window is treated as constant when its sum of squared deviations is below this
# fraction of the whole series' sum of squared deviations.
_REL_VARIANCE_TOL = 1e-12

# segment_correlation centres each segment on its own mean, so a constant segment
# leaves only rounding residue (about 1e-16 of the values). Same threshold scipy's
# pearsonr uses for its near-constant warning.
_REL_CONSTANT_NORM_TOL = 1e-13

# Smallest positive normal float; below it products lose precision (subnormal) or are 0.
_MIN_NORMAL = float(np.finfo(np.float64).tiny)
_DIRECT_CORRELATION_WORK = 350_000


def _correlate_full(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Choose a low-overhead direct path for short data and FFT for larger pairs."""
    direct_work = first.size * second.size
    if min(first.size, second.size) <= 128 or direct_work <= _DIRECT_CORRELATION_WORK:
        return np.correlate(first, second, mode="full")
    return signal.correlate(first, second, mode="full", method="fft")


@dataclass(frozen=True, slots=True)
class _SeriesStats:
    """Reusable per-series moments for a batch of reference comparisons."""

    values: np.ndarray
    has_nan: bool
    centered: np.ndarray
    prefix_sum: np.ndarray | None
    prefix_sum_sq: np.ndarray | None
    sum_squares: float
    valid_mask: np.ndarray | None
    valid_mask_float: np.ndarray | None
    pair_valid: np.ndarray | None
    diff_sign: np.ndarray | None


def _prepare_series_stats(series: np.ndarray, *, compute_glk: bool = True) -> _SeriesStats:
    """Cache series-only reductions reused by sliding comparisons."""
    values = np.asarray(series, dtype=np.float64)
    has_nan = bool(np.isnan(values).any())
    if not has_nan:
        centered = values - float(np.mean(values))
        prefix_sum = np.empty(len(values) + 1, dtype=np.float64)
        prefix_sum[0] = 0.0
        np.cumsum(centered, out=prefix_sum[1:])
        prefix_sum_sq = np.empty(len(values) + 1, dtype=np.float64)
        prefix_sum_sq[0] = 0.0
        np.cumsum(centered * centered, out=prefix_sum_sq[1:])
        diff_sign = np.sign(np.diff(values)) if compute_glk else None
        return _SeriesStats(
            values=values,
            has_nan=False,
            centered=centered,
            prefix_sum=prefix_sum,
            prefix_sum_sq=prefix_sum_sq,
            sum_squares=float(prefix_sum_sq[-1]),
            valid_mask=None,
            valid_mask_float=np.ones(len(values), dtype=np.float64),
            pair_valid=np.ones(max(len(values) - 1, 0), dtype=bool),
            diff_sign=diff_sign,
        )

    valid_mask = ~np.isnan(values)
    valid_mask_float = valid_mask.astype(np.float64)
    valid_values = values[valid_mask]
    mean = float(np.mean(valid_values)) if valid_values.size else 0.0
    centered = np.where(valid_mask, values - mean, 0.0)
    pair_valid = valid_mask[:-1] & valid_mask[1:] if compute_glk else None
    diff_sign = (
        np.where(pair_valid, np.sign(np.diff(values)), 0.0)
        if pair_valid is not None
        else None
    )
    return _SeriesStats(
        values=values,
        has_nan=True,
        centered=centered,
        prefix_sum=None,
        prefix_sum_sq=None,
        sum_squares=float(np.dot(centered, centered)),
        valid_mask=valid_mask,
        valid_mask_float=valid_mask_float,
        pair_valid=pair_valid,
        diff_sign=diff_sign,
    )


def _compute_sliding_stats(
    sample: np.ndarray,
    reference: np.ndarray,
    reference_start_year: int,
    min_overlap: int = 30,
    min_position: int | None = None,
    max_position: int | None = None,
    compute_glk: bool = True,
    compute_p: bool = True,
    sample_stats: _SeriesStats | None = None,
    reference_stats: _SeriesStats | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized computation of sliding Pearson r, t-value, p-value, overlap, and GLK.

    Returns arrays ``(positions, correlations, t_values, p_values, overlaps, glks)``
    filtered to valid lags with ``overlap >= min_overlap`` and non-constant inputs.

    ``overlap`` is the number of years at that lag that are valid (not NaN) in both
    series; r, t and p are computed on exactly those years. An overlap of fewer
    than 3 years reports ``t = 0`` and ``p = 1``.

    GLK is computed on year-to-year changes. A change is counted only when both
    of its (calendar-consecutive) years are valid in both series, so its
    denominator is the number of such year pairs: ``overlap - 1`` without NaNs,
    fewer when gaps split the overlap. A lag with no countable change reports
    GLK 0.0, the same value ``calculate_gleichlauf`` returns.

    Raises:
        ValueError: if ``min_overlap`` is less than 1.
    """
    sample_stats = sample_stats or _prepare_series_stats(sample, compute_glk=compute_glk)
    reference_stats = reference_stats or _prepare_series_stats(reference, compute_glk=compute_glk)
    sample = sample_stats.values
    reference = reference_stats.values
    if min_overlap < 1:
        raise ValueError(f"min_overlap must be at least 1, got {min_overlap}")

    n_sample = len(sample)
    n_reference = len(reference)
    empty = (
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.float64),
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
    )

    if n_sample < min_overlap or n_reference < min_overlap:
        return empty

    lag_min = -n_sample + min_overlap
    lag_max = n_reference - min_overlap
    if min_position is not None:
        lag_min = max(lag_min, int(min_position) - int(reference_start_year))
    if max_position is not None:
        lag_max = min(lag_max, int(max_position) - int(reference_start_year))

    if lag_min > lag_max:
        return empty

    lags = np.arange(lag_min, lag_max + 1, dtype=np.int64)
    full_idx = lags + (n_sample - 1)

    sample_has_nan = sample_stats.has_nan
    ref_has_nan = reference_stats.has_nan

    if not sample_has_nan and not ref_has_nan:
        # Center globally for numerical stability (invariant for Pearson r).
        s_centered = sample_stats.centered
        r_centered = reference_stats.centered

        s_start = np.maximum(0, -lags)
        s_end = np.minimum(n_sample, n_reference - lags)
        r_start = np.maximum(0, lags)
        r_end = np.minimum(n_reference, lags + n_sample)

        overlaps = (s_end - s_start).astype(np.int64)

        cs_s = sample_stats.prefix_sum
        cs_s2 = sample_stats.prefix_sum_sq
        cs_r = reference_stats.prefix_sum
        cs_r2 = reference_stats.prefix_sum_sq

        sum_x = cs_s[s_end] - cs_s[s_start]
        sum_x2 = cs_s2[s_end] - cs_s2[s_start]
        sum_y = cs_r[r_end] - cs_r[r_start]
        sum_y2 = cs_r2[r_end] - cs_r2[r_start]

        sum_xy_full = _correlate_full(r_centered, s_centered)
        sum_xy = sum_xy_full[full_idx]

        ss_sample = sample_stats.sum_squares
        ss_reference = reference_stats.sum_squares
    else:
        ms = sample_stats.valid_mask_float
        mr = reference_stats.valid_mask_float
        if np.sum(ms) < min_overlap or np.sum(mr) < min_overlap:
            return empty

        s0 = sample_stats.centered
        r0 = reference_stats.centered

        overlaps = np.rint(_correlate_full(mr, ms)[full_idx]).astype(np.int64)
        sum_x = _correlate_full(mr, s0)[full_idx]
        sum_x2 = _correlate_full(mr, s0 * s0)[full_idx]
        sum_y = _correlate_full(r0, ms)[full_idx]
        sum_y2 = _correlate_full(r0 * r0, ms)[full_idx]
        sum_xy = _correlate_full(r0, s0)[full_idx]

        ss_sample = sample_stats.sum_squares
        ss_reference = reference_stats.sum_squares

    n_float = overlaps.astype(np.float64)
    # Guard division by zero for overlaps == 0 before masking.
    safe_n = np.where(overlaps > 0, n_float, 1.0)
    var_x = sum_x2 - (sum_x * sum_x) / safe_n
    var_y = sum_y2 - (sum_y * sum_y) / safe_n
    cov_xy = sum_xy - (sum_x * sum_y) / safe_n

    # Relative variance tolerance. var_x / var_y are windowed sums of squares obtained
    # by subtracting running sums, so a window that is constant in one series comes out
    # as rounding noise (about 1e-16 of that series' total sum of squares) instead of
    # exactly zero. Comparing against each series' own total sum of squares excludes
    # those windows and is unaffected by the units the data is expressed in.
    # The product must also be a normal float: at absurd scales (values near 1e-80 or
    # 1e+80) it under- or overflows and r would be meaningless, so skip those lags.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        var_product = var_x * var_y
    valid = (
        (overlaps >= min_overlap)
        & (var_x > _REL_VARIANCE_TOL * ss_sample)
        & (var_y > _REL_VARIANCE_TOL * ss_reference)
        & (var_product >= _MIN_NORMAL)
        & np.isfinite(var_product)
    )
    if not np.any(valid):
        return empty

    lags_v = lags[valid]
    overlaps_v = overlaps[valid]
    n_v = overlaps_v.astype(np.float64)
    denom = np.sqrt(var_product[valid])
    corrs = np.clip(cov_xy[valid] / denom, -1.0, 1.0)

    # Vectorized Student's t-value and, on request, two-sided p-value. Ranking
    # examines only a few peaks per chronology, so it can defer p-value work
    # until after peak selection.
    one_minus_r2 = 1.0 - corrs * corrs
    t_vals = np.empty_like(corrs)
    # With fewer than 3 points there are no degrees of freedom: any two points lie on
    # a line (r = +/-1), which is no evidence at all. Report t = 0 and p = 1.
    too_few = overlaps_v < 3
    perfect_pos = (corrs >= 1.0 - 1e-15) & ~too_few
    perfect_neg = (corrs <= -1.0 + 1e-15) & ~too_few
    normal = ~(perfect_pos | perfect_neg | too_few)
    t_vals[perfect_pos] = np.inf
    t_vals[perfect_neg] = -np.inf
    t_vals[too_few] = 0.0
    t_vals[normal] = corrs[normal] * np.sqrt((n_v[normal] - 2.0) / one_minus_r2[normal])

    p_vals = np.zeros_like(corrs)
    if compute_p:
        p_vals[too_few] = 1.0
        if np.any(normal):
            p_vals[normal] = 2.0 * stdtr(n_v[normal] - 2.0, -np.abs(t_vals[normal]))

    if compute_glk:
        if not sample_has_nan and not ref_has_nan:
            d1 = sample_stats.diff_sign
            d2 = reference_stats.diff_sign
            diff_corr_full = _correlate_full(d2, d1)
            diff_idx = lags_v + (n_sample - 2)
            m = np.maximum(n_v - 1.0, 1.0)
            glks = 50.0 * (1.0 + diff_corr_full[diff_idx] / m)
        else:
            # A year-to-year change is counted only when both of its years are valid
            # in both series; the change across a gap is not an annual change.
            # pair_*[i] marks that years i and i+1 are both valid in that series.
            pair_s = sample_stats.pair_valid
            pair_r = reference_stats.pair_valid
            d1 = sample_stats.diff_sign
            d2 = reference_stats.diff_sign
            diff_idx = lags_v + (n_sample - 2)
            # Both sums are integers (products of -1/0/+1, and counts); rint removes
            # FFT rounding so the result equals calculate_gleichlauf exactly.
            sign_sum = np.rint(
                _correlate_full(d2, d1)[diff_idx]
            )
            n_changes = np.rint(
                _correlate_full(
                    pair_r.astype(np.float64),
                    pair_s.astype(np.float64),
                )[diff_idx]
            )
            glks = np.where(
                n_changes > 0,
                50.0 * (1.0 + sign_sum / np.maximum(n_changes, 1.0)),
                0.0,
            )
    else:
        glks = np.zeros_like(corrs)

    positions = lags_v + int(reference_start_year)
    return positions, corrs, t_vals, p_vals, overlaps_v, glks


def calculate_pvalue(t_value: float, overlap: int) -> float:
    """Return the two-sided Student's t p-value for a correlation peak."""
    if overlap < 3:
        return 1.0
    if not math.isfinite(t_value):
        return 0.0
    return float(2.0 * stdtr(overlap - 2, -abs(t_value)))


def sliding_correlation(
    sample: np.ndarray,
    reference: np.ndarray,
    reference_start_year: int,
    min_overlap: int = 30,
    min_position: int | None = None,
    max_position: int | None = None,
) -> list[CorrelationResult]:
    """
    Calculate correlation between sample and reference at all valid positions.

    The sample is slid along the reference chronology. At each position,
    correlation and significance statistics are calculated.

    Args:
        sample: The undated sample series (ring width indices).
        reference: The dated reference chronology.
        reference_start_year: Calendar year of first reference value.
        min_overlap: Minimum years of overlap required.
        min_position: Optional minimum sample start year to evaluate.
        max_position: Optional maximum sample start year to evaluate.

    Returns:
        List of CorrelationResult for each valid position.
    """
    positions, corrs, t_vals, p_vals, overlaps, glks = _compute_sliding_stats(
        sample=sample,
        reference=reference,
        reference_start_year=reference_start_year,
        min_overlap=min_overlap,
        min_position=min_position,
        max_position=max_position,
        compute_glk=True,
    )
    if len(positions) == 0:
        return []

    return [
        CorrelationResult(
            position=int(positions[i]),
            correlation=float(corrs[i]),
            t_value=float(t_vals[i]),
            p_value=float(p_vals[i]),
            overlap=int(overlaps[i]),
            gleichlauf=float(glks[i]),
        )
        for i in range(len(positions))
    ]


def calculate_tvalue(r: float, n: int) -> float:
    """
    Calculate Student's t-value for a correlation coefficient.

    t = r * sqrt((n-2) / (1-r^2))

    Higher t-values indicate more statistically significant correlations.
    Rule of thumb: t > 3.5 is often considered significant in dendro.

    Args:
        r: Pearson correlation coefficient.
        n: Number of observations (overlapping years).

    Returns:
        Student's t-value.
    """
    if abs(r) >= 1.0:
        return float("inf") if r > 0 else float("-inf")

    if n <= 2:
        return 0.0

    return float(r * np.sqrt((n - 2) / (1 - r**2)))


def calculate_gleichlauf(series1: np.ndarray, series2: np.ndarray) -> float:
    """
    Calculate Gleichläufigkeit (coefficient of parallel variation).

    This is the percentage of years where both series change in the
    same direction (both increase or both decrease). It's a non-parametric
    measure that's robust to outliers.

    Formula: GLK = 100 * (# agreements + 0.5 * # zeros) / (# counted changes)

    The two series are aligned year by year. A year-to-year change is counted
    only when both of its years are present (not NaN) in both series, so the
    change across a gap of missing years is not treated as an annual change.
    Without NaNs the number of counted changes is n - 1.

    Args:
        series1: First series (may contain NaN for missing years).
        series2: Second series, aligned to the first (may contain NaN).

    Returns:
        Gleichläufigkeit as percentage (0-100). 0.0 if the series differ in
        length, have fewer than 2 values, or share no countable change.
    """
    if len(series1) != len(series2) or len(series1) < 2:
        return 0.0

    diff1 = np.diff(series1)
    diff2 = np.diff(series2)

    counted = ~(np.isnan(diff1) | np.isnan(diff2))
    if not np.any(counted):
        return 0.0

    sign1 = np.sign(diff1[counted])
    sign2 = np.sign(diff2[counted])

    return float(50.0 * (1.0 + np.mean(sign1 * sign2)))


def segment_correlation(
    sample: np.ndarray,
    reference: np.ndarray,
    segment_length: int = 50,
    lag: int = 25,
) -> list[tuple[int, float, float]]:
    """
    Calculate correlation in overlapping segments (COFECHA-style).

    This helps identify segments where correlation is weak, which
    may indicate dating errors or problem areas.

    Args:
        sample: Sample series aligned to reference.
        reference: Reference chronology.
        segment_length: Length of each segment in years.
        lag: Offset between segment starts.

    Returns:
        List of (start_index, correlation, t_value) tuples.
    """
    sample = np.asarray(sample, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    n = min(len(sample), len(reference))

    if n < segment_length or segment_length < 3:
        return []

    starts = np.arange(0, n - segment_length + 1, lag, dtype=np.int64)
    if starts.size == 0:
        return []

    offsets = np.arange(segment_length, dtype=np.int64)
    sample_segments = sample[starts[:, None] + offsets]
    reference_segments = reference[starts[:, None] + offsets]
    return [
        (int(starts[row]), corr, t_value)
        for row, corr, t_value in _segment_statistics(sample_segments, reference_segments)
    ]


def _segment_statistics(
    sample_segments: np.ndarray, reference_segments: np.ndarray
) -> list[tuple[int, float, float]]:
    """Score equal-length paired rows, returning the row index of each usable segment."""
    valid = ~(np.isnan(sample_segments) | np.isnan(reference_segments))
    n_valid = np.sum(valid, axis=1)
    usable = n_valid >= 20
    if not np.any(usable):
        return []

    # Center each short segment using only jointly observed years. Batched row
    # reductions avoid allocating masks and invoking several NumPy reductions
    # separately for each candidate segment.
    with np.errstate(over="ignore", invalid="ignore"):
        sample_values = np.where(valid, sample_segments, 0.0)
        reference_values = np.where(valid, reference_segments, 0.0)
        counts = np.maximum(n_valid, 1).astype(np.float64)
        sample_mean = np.sum(sample_values, axis=1) / counts
        reference_mean = np.sum(reference_values, axis=1) / counts
        sample_centered = np.where(valid, sample_segments - sample_mean[:, None], 0.0)
        reference_centered = np.where(valid, reference_segments - reference_mean[:, None], 0.0)
        ss_sample = np.sum(sample_centered * sample_centered, axis=1)
        ss_reference = np.sum(reference_centered * reference_centered, axis=1)
        raw_ss_sample = np.sum(sample_values * sample_values, axis=1)
        raw_ss_reference = np.sum(reference_values * reference_values, axis=1)

        tol2 = _REL_CONSTANT_NORM_TOL * _REL_CONSTANT_NORM_TOL
        usable &= (
            (ss_sample > tol2 * raw_ss_sample)
            & (ss_reference > tol2 * raw_ss_reference)
        )
        ss_product = ss_sample * ss_reference
        usable &= (ss_product >= _MIN_NORMAL) & np.isfinite(ss_product)
        if not np.any(usable):
            return []

        correlations = np.clip(
            np.sum(sample_centered * reference_centered, axis=1)
            / np.sqrt(np.where(usable, ss_product, 1.0)),
            -1.0,
            1.0,
        )

    results: list[tuple[int, float, float]] = []
    for idx in np.flatnonzero(usable):
        corr = float(correlations[idx])
        t_value = calculate_tvalue(corr, int(n_valid[idx]))
        results.append((int(idx), corr, t_value))
    return results


def find_best_match(
    sample: np.ndarray,
    reference: np.ndarray,
    reference_start_year: int,
    min_overlap: int = 30,
    n_best: int = 5,
    min_position: int | None = None,
    max_position: int | None = None,
    min_peak_separation: int = 0,
) -> list[CorrelationResult]:
    """
    Find the best matching positions for a sample.

    Args:
        sample: Undated sample series.
        reference: Dated reference chronology.
        reference_start_year: First year of reference.
        min_overlap: Minimum overlap required.
        n_best: Number of top matches to return.
        min_position: Optional minimum sample start year.
        max_position: Optional maximum sample start year.
        min_peak_separation: Optional minimum year gap between returned peaks.

    Returns:
        List of top N correlation results, sorted by t-value descending.
        Positions with exactly equal t-values are returned earliest first.
    """
    positions, corrs, t_vals, p_vals, overlaps, glks = _compute_sliding_stats(
        sample=sample,
        reference=reference,
        reference_start_year=reference_start_year,
        min_overlap=min_overlap,
        min_position=min_position,
        max_position=max_position,
        compute_glk=True,
    )
    if len(positions) == 0 or n_best <= 0:
        return []

    # Descending t; exact ties keep position order (earliest first).
    order = np.argsort(-t_vals, kind="stable")
    selected: list[CorrelationResult] = []
    for idx in order:
        pos = int(positions[idx])
        if min_peak_separation > 0 and any(abs(pos - prev.position) < min_peak_separation for prev in selected):
            continue
        selected.append(
            CorrelationResult(
                position=pos,
                correlation=float(corrs[idx]),
                t_value=float(t_vals[idx]),
                p_value=float(p_vals[idx]),
                overlap=int(overlaps[idx]),
                gleichlauf=float(glks[idx]),
            )
        )
        if len(selected) >= n_best:
            break

    return selected


def dating_confidence(result: CorrelationResult) -> str:
    """
    Assess confidence level of a dating result.

    Based on standard dendrochronological thresholds.

    Args:
        result: CorrelationResult to assess.

    Returns:
        Confidence level: "HIGH", "MEDIUM", or "LOW".
    """
    if result.t_value >= 6.0 and result.correlation >= 0.55 and result.overlap >= 50:
        return "HIGH"

    if result.t_value >= 4.0 and result.correlation >= 0.45 and result.overlap >= 30:
        return "MEDIUM"

    return "LOW"
