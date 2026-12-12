"""Pool replicate measurements with an externally established common endpoint."""

import numpy as np


def pool_coeval(series: list[np.ndarray]) -> np.ndarray:
    """Geometric mean of synchronized, equally long, oldest-first ring widths.

    A multiplicative width scale on one radius changes only the pooled scale,
    which drops out under log conditioning. No alignment is estimated here.
    """
    if len(series) < 2:
        raise ValueError("Pooling needs at least two independently measured series.")
    rows = [np.asarray(row, dtype=np.float64) for row in series]
    if any(row.ndim != 1 or not row.size for row in rows):
        raise ValueError("Each series must be a nonempty one-dimensional measurement.")
    if len({row.size for row in rows}) != 1:
        raise ValueError("Choose the same explicitly aligned ring interval for every series.")
    widths = np.stack(rows)
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("Pooling requires complete, strictly positive measurements.")
    return np.exp(np.mean(np.log(widths), axis=0))
