"""Aligned replicate pooling is opt-in and never infers missing years."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from dendro.cli.main import cli
from dendro.crossdating.coeval import pool_coeval


def test_geometric_mean_recovers_common_signal_with_opposite_log_noise():
    signal = np.exp(np.linspace(-1, 1, 80))
    noise = np.random.default_rng(312).normal(size=80)
    np.testing.assert_allclose(pool_coeval([signal * np.exp(noise), signal * np.exp(-noise)]), signal)


@pytest.mark.parametrize(
    "series",
    [
        [[1]],
        [[1, 2], [1]],
        [[1, np.nan], [3, 4]],
        [[1, 0], [2, 3]],
        [[-1, 1], [2, 3]],
        [[], []],
        [[[1]], [[1]]],
    ],
)
def test_invalid_replicates_fail_explicitly(series):
    with pytest.raises(ValueError):
        pool_coeval([np.asarray(row) for row in series])


def test_coeval_cli_requires_confirmation_and_distinct_series(tmp_path):
    root = Path(__file__).resolve().parents[1]
    runner = CliRunner()
    paths = [tmp_path / f"r{i}.txt" for i in range(2)]
    signal = np.random.default_rng(72).lognormal(size=60)
    for path in paths:
        np.savetxt(path, signal)
    args = [
        "date-coeval",
        *map(str, paths),
        "--species",
        "PCRU",
        "--reference",
        str(root / "data/reference"),
    ]
    assert runner.invoke(cli, args).exit_code == 2
    args.append("--aligned")
    duplicated = runner.invoke(cli, args)
    assert duplicated.exit_code != 0 and "Duplicate widths" in duplicated.output
    signal[10] *= 1.2
    np.savetxt(paths[1], signal)
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["experimental"] and payload["series_count"] == 2
    assert payload["dating"]["sample"]["length"] == 60
    assert payload["dating"]["sample"]["requested_orientation"] == "oldest_to_newest"
