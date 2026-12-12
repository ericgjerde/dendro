"""Experimental review-only diagnostic for a possible one-ring sample slip."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MIN_SEGMENT_CORRELATION = 0.45
_MIN_PIECEWISE_GAIN = 0.20
_MIN_DIRECTION_MARGIN = 0.05


@dataclass(frozen=True)
class _CumulativePairs:
    """Prefix sums for constant-time Pearson correlation over any slice."""

    count: np.ndarray
    sum_x: np.ndarray
    sum_y: np.ndarray
    sum_xx: np.ndarray
    sum_yy: np.ndarray
    sum_xy: np.ndarray

    @classmethod
    def build(cls, x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> _CumulativePairs:
        x_values = np.where(mask, x, 0.0)
        y_values = np.where(mask, y, 0.0)
        return cls(
            count=np.concatenate(([0], np.cumsum(mask, dtype=np.int64))),
            sum_x=np.concatenate(([0.0], np.cumsum(x_values))),
            sum_y=np.concatenate(([0.0], np.cumsum(y_values))),
            sum_xx=np.concatenate(([0.0], np.cumsum(x_values * x_values))),
            sum_yy=np.concatenate(([0.0], np.cumsum(y_values * y_values))),
            sum_xy=np.concatenate(([0.0], np.cumsum(x_values * y_values))),
        )

    def correlation(self, start: int, end: int) -> tuple[int, float | None]:
        count = int(self.count[end] - self.count[start])
        if count < 3:
            return count, None

        sum_x = float(self.sum_x[end] - self.sum_x[start])
        sum_y = float(self.sum_y[end] - self.sum_y[start])
        sum_xx = float(self.sum_xx[end] - self.sum_xx[start])
        sum_yy = float(self.sum_yy[end] - self.sum_yy[start])
        sum_xy = float(self.sum_xy[end] - self.sum_xy[start])
        variance_x = sum_xx - (sum_x * sum_x) / count
        variance_y = sum_yy - (sum_y * sum_y) / count
        # Series are globally scaled to [-1, 1]. This threshold treats tiny
        # cancellation residue from a constant segment as uninformative.
        if variance_x <= 1e-12 or variance_y <= 1e-12:
            return count, None

        covariance = sum_xy - (sum_x * sum_y) / count
        denominator = float(np.sqrt(variance_x) * np.sqrt(variance_y))
        if denominator == 0.0 or not np.isfinite(denominator):
            return count, None
        return count, float(np.clip(covariance / denominator, -1.0, 1.0))


def _finite_scaled(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(values)
    scale = float(np.max(np.abs(values[finite]))) if finite.any() else 0.0
    if scale == 0.0:
        scale = 1.0
    return np.where(finite, values / scale, 0.0), finite


def _common_mask(sample: np.ndarray, *masters: np.ndarray, conditioned: bool) -> np.ndarray:
    mask = np.isfinite(sample)
    for master in masters:
        mask &= np.isfinite(master)
    if not conditioned:
        mask &= sample > 0.0
        for master in masters:
            mask &= master > 0.0
    return mask


def review_ring_slip(
    sample: np.ndarray,
    master: np.ndarray,
    *,
    sample_start_year: int,
    master_start_year: int,
    min_pairs: int = 20,
    conditioned: bool = False,
) -> dict:
    """Compare a continuous alignment with a one-year offset after an internal split.

    Inputs are oldest-first series with their year at array index zero.
    ``conditioned=False`` uses finite, positive measurements as common pairs,
    which suits raw ring widths. ``conditioned=True`` uses every finite pair,
    including zero and negative standardized index values.

    The diagnostic searches for a split where the sample prefix aligns at its
    nominal years, while the suffix aligns one year earlier or later. For each
    suffix comparison, it uses only indices that are valid under both the
    no-shift and shifted mappings. Prefix sums make the scan linear in the
    sample length. A candidate is for human review only. This function never
    changes either series.

    Candidate thresholds are a prefix and shifted-suffix correlation of at
    least 0.45 and a piecewise correlation gain of at least 0.20. Since the
    prefix is unchanged, the latter equals half the suffix-correlation gain.
    Similar evidence for both directions is reported as ambiguous.
    """
    if isinstance(sample_start_year, bool) or not isinstance(sample_start_year, (int, np.integer)):
        raise ValueError("sample_start_year must be an integer calendar year")
    if isinstance(master_start_year, bool) or not isinstance(master_start_year, (int, np.integer)):
        raise ValueError("master_start_year must be an integer calendar year")
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, (int, np.integer)) or min_pairs < 3:
        raise ValueError("min_pairs must be an integer of at least 3")
    try:
        sample_values = np.asarray(sample, dtype=np.float64)
        master_values = np.asarray(master, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("sample and master must be numeric one-dimensional series") from exc
    if sample_values.ndim != 1 or master_values.ndim != 1:
        raise ValueError("sample and master must be one-dimensional series")

    base: dict = {
        "method": "piecewise_pearson_one_year_v1",
        "status": "insufficient_data",
        "applied_correction": False,
        "conditioned": bool(conditioned),
        "sample_start_year": int(sample_start_year),
        "master_start_year": int(master_start_year),
        "sample_length": int(sample_values.size),
        "master_length": int(master_values.size),
        "min_pairs_per_side": int(min_pairs),
        "candidate": None,
        "strongest_tested": None,
        "tested_splits": 0,
        "notes": [],
    }
    if sample_values.size < 2 * min_pairs or master_values.size < min_pairs:
        base["notes"] = ["The sample or reference is too short for two supported segments."]
        return base

    sample_scaled, sample_finite = _finite_scaled(sample_values)
    master_scaled, master_finite = _finite_scaled(master_values)
    sample_indices = np.arange(sample_values.size, dtype=np.int64)
    nominal_master_indices = sample_start_year + sample_indices - master_start_year
    nominal_in_bounds = (nominal_master_indices >= 0) & (nominal_master_indices < master_values.size)
    safe_nominal_indices = np.clip(nominal_master_indices, 0, max(master_values.size - 1, 0))
    nominal_master = master_values[safe_nominal_indices]
    nominal_master_scaled = master_scaled[safe_nominal_indices]
    nominal_master_finite = master_finite[safe_nominal_indices]
    nominal_mask = nominal_in_bounds & _common_mask(sample_values, nominal_master, conditioned=conditioned)
    nominal_prefix = _CumulativePairs.build(sample_scaled, nominal_master_scaled, nominal_mask)

    direction_data: dict[int, tuple[_CumulativePairs, _CumulativePairs]] = {}
    for offset in (-1, 1):
        shifted_indices = nominal_master_indices + offset
        shifted_in_bounds = (shifted_indices >= 0) & (shifted_indices < master_values.size)
        safe_shifted_indices = np.clip(shifted_indices, 0, max(master_values.size - 1, 0))
        shifted_master = master_values[safe_shifted_indices]
        shifted_master_scaled = master_scaled[safe_shifted_indices]
        shifted_master_finite = master_finite[safe_shifted_indices]
        common = (
            nominal_in_bounds
            & shifted_in_bounds
            & sample_finite
            & nominal_master_finite
            & shifted_master_finite
        )
        if not conditioned:
            common &= (sample_values > 0.0) & (nominal_master > 0.0) & (shifted_master > 0.0)
        suffix_no_shift = _CumulativePairs.build(sample_scaled, nominal_master_scaled, common)
        suffix_shifted = _CumulativePairs.build(sample_scaled, shifted_master_scaled, common)
        direction_data[offset] = (suffix_no_shift, suffix_shifted)

    tested_splits = 0
    feasible_direction_splits = 0
    uninformative_direction_splits = 0
    candidates: list[dict] = []
    for split in range(int(min_pairs), sample_values.size - int(min_pairs) + 1):
        prefix_count, prefix_corr = nominal_prefix.correlation(0, split)
        if prefix_count < min_pairs:
            continue

        split_was_tested = False
        for offset, (suffix_no_shift, suffix_shifted) in direction_data.items():
            no_shift_count, suffix_corr = suffix_no_shift.correlation(split, sample_values.size)
            shifted_count, shifted_corr = suffix_shifted.correlation(split, sample_values.size)
            if no_shift_count < min_pairs or shifted_count < min_pairs:
                continue
            split_was_tested = True
            feasible_direction_splits += 1
            if prefix_corr is None or suffix_corr is None or shifted_corr is None:
                uninformative_direction_splits += 1
                continue

            no_shift_score = (prefix_corr + suffix_corr) / 2.0
            piecewise_score = (prefix_corr + shifted_corr) / 2.0
            suffix_gain = shifted_corr - suffix_corr
            candidates.append(
                {
                    "sample_suffix_year_offset": int(offset),
                    "candidate_direction": (
                        "sample_suffix_later_by_one_year"
                        if offset > 0
                        else "sample_suffix_earlier_by_one_year"
                    ),
                    "split_sample_index": int(split),
                    "boundary_between_sample_indices": [int(split - 1), int(split)],
                    "boundary_nominal_years": [
                        int(sample_start_year + split - 1),
                        int(sample_start_year + split),
                    ],
                    "prefix_pair_count": prefix_count,
                    "suffix_pair_count_no_shift": no_shift_count,
                    "suffix_pair_count_shifted": shifted_count,
                    "prefix_correlation": prefix_corr,
                    "suffix_correlation_no_shift": suffix_corr,
                    "suffix_correlation_shifted": shifted_corr,
                    "suffix_correlation_gain": suffix_gain,
                    "no_shift_piecewise_correlation": no_shift_score,
                    "candidate_piecewise_correlation": piecewise_score,
                    "piecewise_correlation_gain": piecewise_score - no_shift_score,
                }
            )
        if split_was_tested:
            tested_splits += 1

    base["tested_splits"] = int(tested_splits)
    base["tested_direction_split_pairs"] = int(feasible_direction_splits)
    if not candidates:
        if feasible_direction_splits == 0:
            base["notes"] = [
                "No internal split had the required number of finite common pairs on both sides."
            ]
        elif uninformative_direction_splits == feasible_direction_splits:
            base["status"] = "uninformative"
            base["notes"] = [
                "At least one segment was constant or nearly constant for every supported split."
            ]
        else:
            base["status"] = "no_clear_slip_candidate"
            base["notes"] = ["No tested one-year offset met the correlation requirements."]
        return base

    candidates.sort(
        key=lambda item: (
            item["candidate_piecewise_correlation"],
            item["piecewise_correlation_gain"],
            min(item["prefix_pair_count"], item["suffix_pair_count_shifted"]),
        ),
        reverse=True,
    )
    strongest = candidates[0]
    base["strongest_tested"] = strongest
    opposite = [
        item
        for item in candidates
        if item["sample_suffix_year_offset"] != strongest["sample_suffix_year_offset"]
    ]
    opposite_gain = max((item["piecewise_correlation_gain"] for item in opposite), default=-1.0)
    direction_margin = strongest["piecewise_correlation_gain"] - opposite_gain
    meets_evidence = (
        strongest["prefix_correlation"] >= _MIN_SEGMENT_CORRELATION
        and strongest["suffix_correlation_shifted"] >= _MIN_SEGMENT_CORRELATION
        and strongest["piecewise_correlation_gain"] >= _MIN_PIECEWISE_GAIN
    )
    if meets_evidence and direction_margin < _MIN_DIRECTION_MARGIN:
        base["status"] = "ambiguous"
        base["notes"] = [
            "Both one-year directions gave similar improvements. Inspect the measurements around the reported split."
        ]
    elif meets_evidence:
        base["status"] = "candidate_for_review"
        base["candidate"] = strongest
        base["notes"] = [
            "A piecewise one-year alignment improved correlation. Review ring boundaries near the split; no correction was applied."
        ]
    else:
        base["status"] = "no_clear_slip_candidate"
        base["notes"] = [
            "The strongest tested one-year alignment did not meet the correlation and improvement thresholds."
        ]
    return base
