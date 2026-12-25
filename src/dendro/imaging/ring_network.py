"""
Small convolutional network that rates every sample of a straightened path as a ring boundary.

This module only runs the networks; it needs NumPy and nothing else.
``scripts/train_imaging.py`` trains them with PyTorch and writes ``ring_weights.py``.
``docs/imaging-validation.md`` states the training images and the measured accuracy.

The first filters run along the path in each group of lanes. The groups are then
combined by mean, maximum and minimum, so a mark that covers a few lanes weighs less
than a boundary that crosses all of them. The remaining filters look at growing
stretches of the path (a one-dimensional U-Net).
"""

from __future__ import annotations

import base64
import json
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# Long paths are processed in overlapping pieces, so memory does not grow with the path.
# The overlap exceeds the stretch of path that can influence one output sample.
_PIECE = 8192
_OVERLAP = 1024

Layer = tuple[np.ndarray, np.ndarray]  # filters (outputs x inputs x samples) and offsets


@dataclass(frozen=True)
class RingNetwork:
    """Weights of one trained network. Batch normalisation is already merged into the filters."""

    stem: list[Layer]  # the same filters for every lane group
    mix: Layer  # combines mean, maximum and minimum over the groups
    down: list[Layer]
    up: list[Layer]
    head: Layer

    def log_odds(self, features: np.ndarray) -> np.ndarray:
        """Log-odds of a ring boundary at every sample of ``features`` (channels x lane groups x samples)."""
        count = features.shape[2]
        if count <= _PIECE + 2 * _OVERLAP:
            return self._run(features)
        out = np.empty(count, dtype=np.float32)
        for start in range(0, count, _PIECE):
            left = max(0, start - _OVERLAP)
            stop = min(count, start + _PIECE)
            piece = self._run(features[:, :, left : min(count, stop + _OVERLAP)])
            out[start:stop] = piece[start - left : stop - left]
        return out

    def _run(self, features: np.ndarray) -> np.ndarray:
        channels, groups, count = features.shape
        block = 1 << (len(self.down) - 1)
        x = np.zeros((channels, groups, -(-count // block) * block), dtype=np.float32)
        x[:, :, :count] = features
        for layer in self.stem:
            x = _filter(x, *layer)
        x = _filter(np.concatenate([f(x, axis=1, keepdims=True) for f in (np.mean, np.max, np.min)]), *self.mix)
        kept = []
        for level, layer in enumerate(self.down):
            x = _filter(x, *layer)
            if level < len(self.down) - 1:
                kept.append(x)
                x = 0.5 * (x[:, :, ::2] + x[:, :, 1::2])
        for layer in self.up:
            x = _filter(np.repeat(x, 2, axis=2) + kept.pop(), *layer)
        weight, offset = self.head
        return (weight[0, :, 0] @ x[:, 0] + offset[0])[:count]


def _filter(x: np.ndarray, weight: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """One convolution along the path with zero padding and a rectifier. The input is added when the shape stays the same."""
    outputs, inputs, size = weight.shape
    _, groups, count = x.shape
    reach = size // 2
    wide = np.pad(x, ((0, 0), (0, 0), (reach, reach))) if reach else x
    total = np.repeat(offset[:, None], groups * count, axis=1)
    for k in range(size):
        total += weight[:, :, k] @ wide[:, :, k : k + count].reshape(inputs, -1)
    total = np.maximum(total, 0.0, out=total).reshape(outputs, groups, count)
    return x + total if outputs == inputs else total


@dataclass(frozen=True)
class RingModel:
    """Several networks that were trained from different random starts."""

    networks: tuple[RingNetwork, ...]

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """Probability of a boundary at every sample, one row per network."""
        odds = np.array([network.log_odds(features) for network in self.networks], dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-np.clip(odds, -30.0, 30.0)))


def pack_model(networks: list[dict[str, np.ndarray]]) -> str:
    """Encode networks as text for ``ring_weights.py``. Each network is a table of names and arrays."""
    layout, chunks = [], []
    for network in networks:
        names = {}
        for name, values in network.items():
            half = np.asarray(values, dtype="<f2")
            names[name] = list(half.shape)
            chunks.append(half.tobytes())
        layout.append(names)
    head = json.dumps(layout).encode()
    raw = len(head).to_bytes(4, "little") + head + b"".join(chunks)
    return base64.b85encode(zlib.compress(raw, 9)).decode()


def unpack_model(text: str) -> RingModel:
    """Decode the text written by ``pack_model``."""
    raw = zlib.decompress(base64.b85decode(text))
    size = int.from_bytes(raw[:4], "little")
    place = 4 + size
    networks = []
    for names in json.loads(raw[4:place]):
        arrays = {}
        for name, shape in names.items():
            count = int(np.prod(shape))
            arrays[name] = np.frombuffer(raw, "<f2", count, place).reshape(shape).astype(np.float32)
            place += 2 * count

        def layers(prefix: str, arrays: dict = arrays) -> list[Layer]:
            found = []
            while f"{prefix}{len(found)}.weight" in arrays:
                key = f"{prefix}{len(found)}"
                found.append((arrays[f"{key}.weight"], arrays[f"{key}.bias"]))
            return found

        networks.append(RingNetwork(layers("stem"), layers("mix")[0], layers("down"), layers("up"), layers("head")[0]))
    return RingModel(tuple(networks))


@lru_cache(maxsize=1)
def load_model() -> RingModel:
    """The networks that ship with Dendro."""
    from .ring_weights import DATA

    return unpack_model("".join(DATA))
