"""Predict the signal of an unsampled site from the reference network.

Nearby sites share more of their year-to-year signal than distant ones, and
related species share more than unrelated ones. The covariance between two sites
is therefore ``B[species a, species b] * exp(-(distance / 700 km) ** 0.8)``.
``B`` is estimated from the bank itself. Kriging then combines all references of
a year into one prediction, and also gives the share of variance it explains.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .bank import ReferenceBank, distance_km

RANGE_KM = 700.0
RANGE_POWER = 0.8
SHRINKAGE = 300.0
NEIGHBORS = 60

_CONIFER_GENERA = {"AB", "CH", "JU", "LA", "PC", "PI", "PS", "TA", "TH", "TS"}
# Conifers whose first two letters also stand for broadleaved trees.
_CONIFER_CODES = {"CADE", "CANO", "MEGL", "SEGI"}
_RING_POROUS_GENERA = {"CA", "FR", "QU", "RO", "UL"}
_RING_POROUS_CODES = {"CYAL", "CYGL", "CYLA", "CYOV", "CYTE", "CYTO", "SAAL"}


def wood_group(species: str) -> str:
    """Broad anatomical group: conifer, ring-porous or diffuse-porous."""
    code = species.upper()
    if code[:2] in _CONIFER_GENERA or code in _CONIFER_CODES:
        return "conifer"
    if code[:2] in _RING_POROUS_GENERA or code in _RING_POROUS_CODES:
        return "ring-porous"
    return "diffuse-porous"


@dataclass(frozen=True, slots=True)
class Prediction:
    """Predicted signal per calendar year for one or more hypothetical sites."""

    mean: np.ndarray  # targets x years
    explained: np.ndarray  # share of the site signal's variance, targets x years


class NetworkModel:
    """Covariance between sites, and predictions from a set of references."""

    def __init__(self, bank: ReferenceBank, use: np.ndarray | None = None):
        self.bank = bank
        self.use = np.ones(len(bank), dtype=bool) if use is None else np.asarray(use, dtype=bool)
        if self.use.shape != (len(bank),) or not self.use.any():
            raise ValueError("No reference sites are available.")
        self._fit()

    def _fit(self) -> None:
        bank = self.bank
        self.codes = sorted(set(bank.species))
        self._code = {code: i for i, code in enumerate(self.codes)}
        species = np.array([self._code[code] for code in bank.species])
        weight = np.where(bank.present, 1 / (1 + np.where(bank.present, bank.noise, 0.0)), 0.0)
        weighted = weight * np.where(bank.present, bank.signal, 0.0)
        overlap = weight @ weight.T
        products = weighted @ weighted.T
        i, j = np.triu_indices(len(bank), 1)
        chosen = self.use[i] & self.use[j] & (overlap[i, j] > 20)
        i, j = i[chosen], j[chosen]
        w = overlap[i, j]
        y = products[i, j] / w
        decay = self._decay(
            distance_km(bank.latitude[i], bank.longitude[i], bank.latitude[j], bank.longitude[j])
        )
        a, b = np.minimum(species[i], species[j]), np.maximum(species[i], species[j])
        top, bottom = w * decay * y, w * decay**2

        # Pool sparse species pairs towards their genus, then their wood group.
        genus = np.array([code[:2] for code in self.codes])
        groups = np.array([wood_group(code) for code in self.codes])
        same = a == b
        congeneric = ~same & (genus[a] == genus[b])
        self.same_species = _ratio(top[same], bottom[same], 0.7)
        self.same_genus = _ratio(top[congeneric], bottom[congeneric], 0.6 * self.same_species)
        self.between_groups = {}
        names = ("conifer", "ring-porous", "diffuse-porous")
        for first in names:
            for second in names:
                pair = ((groups[a] == first) & (groups[b] == second)) | (
                    (groups[a] == second) & (groups[b] == first)
                )
                pair &= ~same & ~congeneric
                self.between_groups[first, second] = _ratio(top[pair], bottom[pair], 0.15)
        size = len(self.codes)
        key = a * size + b
        numerator = np.bincount(key, top, size * size).reshape(size, size)
        denominator = np.bincount(key, bottom, size * size).reshape(size, size)
        prior = np.array([[self._prior(p, q) for q in self.codes] for p in self.codes])
        matrix = np.triu((numerator + SHRINKAGE * prior) / (denominator + SHRINKAGE))
        matrix = matrix + np.triu(matrix, 1).T
        values, vectors = np.linalg.eigh(matrix)
        self.species_covariance = np.minimum((vectors * np.maximum(values, 1e-4)) @ vectors.T, 0.98)

    @staticmethod
    def _decay(km: np.ndarray) -> np.ndarray:
        return np.exp(-((km / RANGE_KM) ** RANGE_POWER))

    def _prior(self, first: str, second: str) -> float:
        if first == second:
            return self.same_species
        if first[:2] == second[:2]:
            return self.same_genus
        return self.between_groups[wood_group(first), wood_group(second)]

    def between(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """Covariance between species, also for species without references."""
        return np.array(
            [
                [
                    self.species_covariance[self._code[p], self._code[q]]
                    if p in self._code and q in self._code
                    else self._prior(p, q)
                    for q in second
                ]
                for p in first
            ]
        )

    def _references(self, targets: list[tuple[str, float, float]]):
        """Covariance of the references with each target, and how much each could explain per year."""
        bank = self.bank
        codes = [code for code, _, _ in targets]
        lat = np.array([target[1] for target in targets], dtype=float)
        lon = np.array([target[2] for target in targets], dtype=float)
        unique = sorted(set(codes))
        kept = np.flatnonzero(self.use)
        rows = np.array([self._code[s] for s in bank.species[kept]])
        cross = self.between(self.codes, unique)[rows][:, [unique.index(code) for code in codes]]
        cross = cross * self._decay(
            distance_km(bank.latitude[kept, None], bank.longitude[kept, None], lat, lon)
        )
        present = bank.present[kept]
        noise = np.where(present, bank.noise[kept], 0.0)
        rank = np.where(present, np.abs(cross).max(axis=1)[:, None] ** 2 / (1 + noise), 0.0)
        return kept, cross, self._among[np.ix_(kept, kept)], rank

    @cached_property
    def _among(self) -> np.ndarray:
        """Covariance between the signals of all reference sites."""
        bank = self.bank
        rows = [self._code[s] for s in bank.species]
        km = distance_km(bank.latitude[:, None], bank.longitude[:, None], bank.latitude, bank.longitude)
        among = self.species_covariance[np.ix_(rows, rows)] * self._decay(km)
        np.fill_diagonal(among, 1.0)
        return among

    def _solve(self, targets, neighbors):
        """Yield, per year, the references used, their covariance to each target and their weights."""
        kept, cross, among, rank = self._references(targets)
        for year in range(self.bank.index.shape[1]):
            rows = np.flatnonzero(rank[:, year] > 0)
            if not rows.size:
                continue
            if rows.size > neighbors:
                rows = rows[np.argsort(-rank[rows, year], kind="stable")[:neighbors]]
            matrix = among[np.ix_(rows, rows)]
            matrix[np.diag_indices(rows.size)] += self.bank.noise[kept[rows], year]
            weights = cho_solve(
                cho_factor(matrix, lower=True, check_finite=False), cross[rows], check_finite=False
            )
            yield year, kept[rows], cross[rows], weights

    def predict(self, targets: list[tuple[str, float, float]], *, neighbors: int = NEIGHBORS) -> Prediction:
        """Predict the signal at each ``(species, latitude, longitude)``."""
        years = self.bank.index.shape[1]
        mean = np.zeros((len(targets), years))
        explained = np.zeros((len(targets), years))
        for year, rows, cross, weights in self._solve(targets, neighbors):
            mean[:, year] = self.bank.signal[rows, year] @ weights
            explained[:, year] = (cross * weights).sum(axis=0)
        return Prediction(mean, np.clip(explained, 0.0, 0.98))

    def group_prior(self, species: list[str]) -> np.ndarray:
        """Covariance between species at one place before any reference is seen."""
        prior = self.between(species, species)
        np.fill_diagonal(prior, 1.0)
        return prior

    def predict_group(
        self, species: list[str], latitude: float, longitude: float, *, neighbors: int = NEIGHBORS
    ):
        """Predict several species at one place, with the covariance between them."""
        targets = [(code, latitude, longitude) for code in species]
        years = self.bank.index.shape[1]
        prior = self.group_prior(species)
        mean = np.zeros((len(species), years))
        covariance = np.repeat(prior[:, :, None], years, axis=2)
        for year, rows, cross, weights in self._solve(targets, neighbors):
            mean[:, year] = self.bank.signal[rows, year] @ weights
            covariance[:, :, year] = prior - cross.T @ weights
        return mean, covariance

    def influence(self, target: tuple[str, float, float], years: np.ndarray, *, neighbors: int = NEIGHBORS):
        """Share of the prediction that each reference carries over ``years``."""
        wanted = np.zeros(self.bank.index.shape[1], dtype=bool)
        wanted[years] = True
        share = np.zeros(len(self.bank))
        for year, rows, cross, weights in self._solve([target], neighbors):
            if wanted[year]:
                share[rows] += np.abs(cross[:, 0] * weights[:, 0])
        return share / max(share.sum(), 1e-12)


def _ratio(top: np.ndarray, bottom: np.ndarray, default: float) -> float:
    total = float(bottom.sum())
    return float(top.sum()) / total if total > 0 else default
