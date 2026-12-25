"""The reference bank: one standardized master per site, with place and species."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from functools import cached_property, lru_cache
from importlib import resources
from pathlib import Path

import numpy as np

from .series import MIN_RINGS, standardize_widths

FORMAT = "dendro-reference-bank-1"
DEFAULT_BANK = "northeast.npz"
FIRST_YEAR = 1300
# The calendar runs past today, so that trees felled in the coming years fit into it.
LAST_YEAR = 2049
EARTH_DIAMETER_KM = 12742.0
_GENERIC_NAME_WORDS = {"update", "historical", "recollection", "core", "cores", "long", "new", "subset"}


@dataclass(frozen=True, slots=True)
class ReferenceSite:
    """Where a master comes from and who measured it."""

    site_id: str
    name: str
    species: str
    latitude: float
    longitude: float
    first_year: int
    last_year: int
    series: int
    elevation_m: float | None = None
    source: str = ""
    investigators: str = ""
    # Whether other sites confirm the calendar years of this one.
    confirmed: bool = True


def distance_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance. Accepts scalars or arrays that broadcast."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return EARTH_DIAMETER_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def normalized_name(name: str) -> str:
    """Site name without punctuation, version numbers or words such as "update"."""
    words = re.sub(r"[^a-z0-9]+", " ", name.lower()).split()
    kept = [word for word in words if word not in _GENERIC_NAME_WORDS]
    return " ".join(kept or words)


def reduce_series(series: Iterable[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Average the standardized series of one site on the bank's calendar.

    Returns the yearly mean, the number of series per year, the mean correlation
    between series, and the number of series used.
    """
    years = LAST_YEAR - FIRST_YEAR + 1
    rows = []
    for start, widths in series:
        if np.count_nonzero(np.nan_to_num(widths) > 0) < MIN_RINGS:
            continue
        signal = standardize_widths(widths)
        row = np.full(years, np.nan)
        first, last = max(start, FIRST_YEAR), min(start + len(signal) - 1, LAST_YEAR)
        if last < first:
            continue
        row[first - FIRST_YEAR : last - FIRST_YEAR + 1] = signal[first - start : last - start + 1]
        rows.append(row)
    if not rows:
        raise ValueError("No series is long enough for a reference.")
    matrix = np.array(rows)
    present = np.isfinite(matrix)
    values = np.where(present, matrix, 0.0)
    depth = present.sum(axis=0)
    total = values.sum(axis=0)
    shared = depth >= 2
    if np.count_nonzero(shared) >= 30:
        cross = (total**2 - (values**2).sum(axis=0))[shared].sum()
        pairs = (depth * (depth - 1))[shared].sum()
        coherence = float(np.clip(cross / pairs, 0.08, 0.8))
    else:
        coherence = 0.3
    return total / np.maximum(depth, 1), depth, coherence, len(rows)


class ReferenceBank:
    """Yearly reference signals with sample depth, place and species."""

    def __init__(
        self,
        sites: Iterable[ReferenceSite],
        index: np.ndarray,
        depth: np.ndarray,
        coherence: np.ndarray,
        *,
        version: str = "",
        notes: dict | None = None,
    ):
        self.sites = tuple(sites)
        self.index = np.asarray(index, dtype=np.float32)
        self.depth = np.asarray(depth, dtype=np.uint16)
        self.coherence = np.asarray(coherence, dtype=np.float32)
        self.version = version
        self.notes = notes or {}
        shape = (len(self.sites), LAST_YEAR - FIRST_YEAR + 1)
        if self.index.shape != shape or self.depth.shape != shape or self.coherence.shape != shape[:1]:
            raise ValueError("Reference bank arrays do not match the site list.")
        if not np.isfinite(self.index).all() or not ((self.coherence > 0) & (self.coherence < 1)).all():
            raise ValueError("Reference bank contains invalid values.")
        ids = [site.site_id for site in self.sites]
        if len(set(ids)) != len(ids):
            raise ValueError("Reference bank contains a site more than once.")

    def __len__(self) -> int:
        return len(self.sites)

    @cached_property
    def species(self) -> np.ndarray:
        return np.array([site.species for site in self.sites])

    @cached_property
    def latitude(self) -> np.ndarray:
        return np.array([site.latitude for site in self.sites], dtype=float)

    @cached_property
    def longitude(self) -> np.ndarray:
        return np.array([site.longitude for site in self.sites], dtype=float)

    @cached_property
    def present(self) -> np.ndarray:
        return self.depth > 0

    @cached_property
    def signal(self) -> np.ndarray:
        """Site signal scaled to variance 1, before sampling noise."""
        return self.index.astype(float) / np.sqrt(self.coherence.astype(float))[:, None]

    @cached_property
    def noise(self) -> np.ndarray:
        """Variance of ``signal`` that comes from the limited number of trees."""
        r = self.coherence.astype(float)[:, None]
        return np.where(self.present, (1 - r) / r / np.maximum(self.depth, 1), np.inf)

    @cached_property
    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(json.dumps([asdict(site) for site in self.sites], sort_keys=True).encode())
        for array in (self.index, self.depth, self.coherence):
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()

    def subset(self, keep: np.ndarray) -> ReferenceBank:
        """Return a bank with only the selected sites (boolean mask or positions)."""
        positions = np.arange(len(self))[np.asarray(keep)]
        return ReferenceBank(
            [self.sites[i] for i in positions],
            self.index[positions],
            self.depth[positions],
            self.coherence[positions],
            version=f"{self.version} subset".strip(),
            notes=self.notes,
        )

    def related(self, name: str, latitude: float, longitude: float, *, km: float = 15.0) -> np.ndarray:
        """Sites that share a name or lie within ``km``. Validation must leave these out."""
        target = normalized_name(name)
        names = [normalized_name(site.name) for site in self.sites]
        same = [
            bool(target)
            and (
                other == target
                or f"{other} ".startswith(f"{target} ")
                or f"{target} ".startswith(f"{other} ")
            )
            for other in names
        ]
        return np.array(same, dtype=bool) | (
            distance_km(self.latitude, self.longitude, latitude, longitude) < km
        )

    def with_site(self, site: ReferenceSite, series: Iterable[tuple[int, np.ndarray]]) -> ReferenceBank:
        """Return a bank that also contains a site of your own."""
        index, depth, coherence, count = reduce_series(series)
        years = np.flatnonzero(depth) + FIRST_YEAR
        site = replace(site, first_year=int(years[0]), last_year=int(years[-1]), series=count)
        return ReferenceBank(
            [*self.sites, site],
            np.vstack([self.index, index[None]]),
            np.vstack([self.depth, depth[None]]),
            np.append(self.coherence, coherence),
            version=f"{self.version} + {site.site_id}",
            notes=self.notes,
        )

    def save(self, path: str | Path) -> None:
        header = {
            "format": FORMAT,
            "first_year": FIRST_YEAR,
            "last_year": LAST_YEAR,
            "version": self.version,
            "notes": self.notes,
            "sites": [asdict(site) for site in self.sites],
        }
        text = json.dumps(header, sort_keys=True, ensure_ascii=False)
        with open(path, "wb") as stream:
            np.savez_compressed(
                stream,
                header=np.frombuffer(text.encode(), dtype=np.uint8),
                index=self.index,
                depth=self.depth,
                coherence=self.coherence,
            )

    @classmethod
    def load(cls, path: str | Path) -> ReferenceBank:
        try:
            with np.load(path, allow_pickle=False) as data:
                header = json.loads(data["header"].tobytes().decode())
                arrays = [data[key] for key in ("index", "depth", "coherence")]
        except Exception as exc:  # A damaged file can fail in many ways.
            raise ValueError(f"{path} is not a readable reference bank: {exc}") from exc
        expected = {"format": FORMAT, "first_year": FIRST_YEAR, "last_year": LAST_YEAR}
        if any(header.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{path} was made by another version of Dendro. Build the bank again.")
        sites = [ReferenceSite(**site) for site in header["sites"]]
        return cls(sites, *arrays, version=header["version"], notes=header["notes"])


@lru_cache(maxsize=1)
def default_bank() -> ReferenceBank:
    """The bank that ships with Dendro. It needs no download."""
    with resources.as_file(resources.files(__package__) / "data" / DEFAULT_BANK) as path:
        return ReferenceBank.load(path)
