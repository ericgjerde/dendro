"""A small synthetic region with a known climate signal, for tests without real data."""

import numpy as np

from dendro.dating.bank import FIRST_YEAR, LAST_YEAR, ReferenceBank, ReferenceSite, reduce_series

YEARS = LAST_YEAR - FIRST_YEAR + 1
PLACE = (43.0, -72.4)


def widths_from(signal: np.ndarray, rng: np.random.Generator, response: float = 0.75) -> np.ndarray:
    """Ring widths with an age trend whose variation follows ``signal``."""
    noise = rng.normal(size=len(signal))
    age = np.arange(len(signal))
    return np.exp(0.3 * (response * signal + np.sqrt(1 - response**2) * noise)) * (
        0.6 + 2.0 * np.exp(-age / 60)
    )


class World:
    """Sites that share one regional signal. ``tree`` cuts samples from an unsampled site."""

    def __init__(self, seed: int = 1, sites: int = 10, first: int = 1600, last: int = 2000):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.region = self.rng.normal(size=YEARS)
        self.local = self._site_signal()
        entries, rows = [], []
        for number in range(sites):
            site = self._site_signal()
            species = ("TSCA", "TSCA", "PIST", "QUAL")[number % 4]
            trees = []
            for _ in range(12):
                start = first + int(self.rng.integers(0, 60))
                part = site[start - FIRST_YEAR : last - FIRST_YEAR + 1]
                trees.append((start, widths_from(part, self.rng)))
            index, depth, coherence, count = reduce_series(trees)
            place = (
                PLACE[0] + float(self.rng.uniform(-1.5, 1.5)),
                PLACE[1] + float(self.rng.uniform(-1.5, 1.5)),
            )
            years = np.flatnonzero(depth) + FIRST_YEAR
            entries.append(
                ReferenceSite(
                    f"T{number:03d}",
                    f"Test site {number}",
                    species,
                    *place,
                    int(years[0]),
                    int(years[-1]),
                    count,
                )
            )
            rows.append((index, depth, coherence))
        index, depth, coherence = zip(*rows, strict=True)
        self.bank = ReferenceBank(
            entries, np.array(index), np.array(depth), np.array(coherence), version="test"
        )

    def restart(self) -> None:
        """Begin a new row of random numbers, so that no test depends on the tests before it."""
        self.rng = np.random.default_rng([self.seed, 1])

    def _site_signal(self) -> np.ndarray:
        return 0.88 * self.region + np.sqrt(1 - 0.88**2) * self.rng.normal(size=YEARS)

    def tree(self, last_year: int, rings: int, *, response: float = 0.75) -> np.ndarray:
        stop = last_year - FIRST_YEAR + 1
        return widths_from(self.local[stop - rings : stop], self.rng, response)
