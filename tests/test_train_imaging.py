"""The parts of scripts/train_imaging.py that do not need PyTorch."""

from __future__ import annotations

import json
import runpy

import numpy as np
import pytest

from dendro.imaging.ring_network import unpack_model
from scripts import train_imaging as T


def test_synthetic_rings_change_from_bright_to_dark_at_each_boundary():
    steps = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        values, truth = T.synthetic_strip(rng)
        assert values.shape[0] % 2 == 1 and np.isfinite(values).all()
        assert ((truth > 0) & (truth < values.shape[1] - 1)).all() and (np.diff(truth) >= 3.99).all()
        middle = values[values.shape[0] // 2].astype(float)
        for place in truth[(truth > 6) & (truth < len(middle) - 6)]:
            k = int(round(place))
            steps.append(np.sign(middle[k - 4 : k - 1].mean() - middle[k + 2 : k + 5].mean()))
    # Thin lines and pores have no clear step, the other kinds do.
    assert np.mean(np.array(steps) > 0) > 0.7


def test_added_defects_keep_the_outside_of_the_image():
    values = np.random.default_rng(0).normal(100, 10, (33, 800)).astype(np.float32)
    values[:5, 300:] = np.nan
    for seed in range(12):
        changed = T.degrade(values, np.random.default_rng(seed), strength=3.0)
        assert changed.dtype == np.float32
        np.testing.assert_array_equal(np.isnan(changed), np.isnan(values))


def test_batches_mark_where_each_boundary_may_be_reported(tmp_path):
    truth = np.arange(20.0, 1500.0, 30.0)
    x = np.zeros((3, 8, 1500), np.float16)
    x[0] = np.interp(np.arange(1500), truth, np.arange(len(truth)))  # the ring number, so places can be checked
    np.savez(tmp_path / "s.npz", x=x, truth=truth, window=np.array([10.0, 1490.0]))
    (tmp_path / "index.json").write_text(json.dumps([
        {"file": "s.npz", "dataset": "spruce", "tree": "none", "rings": len(truth)},
    ]))
    batches = T.Batches(tmp_path, fold=0, seed=3)
    checked = 0
    for _ in range(3):
        features, mask, where, prior = batches.draw()
        assert features.shape == (T.BATCH, 3, 8, T.CROP) and mask.shape == (T.BATCH, T.CROP)
        for k in range(T.BATCH):
            for places, weights in zip(where[k], prior[k], strict=True):
                if weights.max() < -1e3:
                    continue
                best = places[weights.argmax()]
                assert mask[k, best] == 1
                values = features[k, 0, :, best]
                if values.any():
                    checked += 1
                    number = np.median(values[values != 0]) if (values != 0).any() else 0
                    assert abs(number - round(number)) < 0.26  # at most a sample away from a boundary
    assert checked > 500


def test_exported_networks_load_from_the_written_module(tmp_path, capsys):
    rng = np.random.default_rng(0)
    shapes = {"stem0": (4, 3, 5), "mix0": (6, 12, 1), "down0": (6, 6, 5), "head0": (1, 6, 1)}
    arrays = {f"{n}.weight": rng.normal(size=s) for n, s in shapes.items()}
    arrays |= {f"{n}.bias": rng.normal(size=s[0]) for n, s in shapes.items()}
    np.savez(tmp_path / "all-seed0.npz", **arrays)
    target = tmp_path / "weights.py"
    assert T.main(["export", str(tmp_path / "all-seed0.npz"), "--target", str(target)]) == 0
    assert max(map(len, target.read_text().splitlines())) <= 110
    model = unpack_model("".join(runpy.run_path(str(target))["DATA"]))
    np.testing.assert_allclose(model.networks[0].stem[0][0], arrays["stem0.weight"], atol=0.002)
    assert "1 networks" in capsys.readouterr().out


def test_strips_never_overwrite_an_earlier_set(tmp_path):
    with pytest.raises(FileExistsError):
        T.write_strips(tmp_path, tmp_path, 1)
