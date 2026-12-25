"""Date several timbers of one building together.

Timbers of one house usually grew near each other and were felled within a few
years. Once one timber has a date, its rings sharpen the predicted signal of the
place, and that helps to date the next one. A short timber that is undatable on
its own can often be dated this way.

The search places timbers one after another and keeps the best partial solutions
(a beam search). Each timber may also stay unplaced, so a stray board does not
force a wrong solution on the others.

Timbers that match each other share a date, right or wrong. The engine therefore
compares all timbers with each other first, without any reference. It then moves
every matching group through all years while the rest of the building stays in
its place. A group may also come from a place that the references do not
describe. It then gets relative dates only.

Two boards of one log are one witness, not two. Timbers that clearly come from
one tree are averaged before the search, and they share its result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np

from .alignment import (
    RESPONSE,
    RESPONSE_WEIGHT,
    RING_COUNT,
    Gaps,
    best_path,
    log_evidence,
    logsumexp,
)
from .bank import FIRST_YEAR, ReferenceBank, default_bank
from .model import NetworkModel
from .replicates import combine_radii
from .series import standardize_widths
from .single import (
    PRIOR_UNDATABLE,
    SeriesDating,
    add_evidence,
    add_warnings,
    count_evidence,
    drop_empty_ends,
    explain_alignment,
    posterior_from,
    resolve_places,
    resolve_search,
    resolve_species,
    summarize,
    with_outside,
)

# Share of the local signal that timbers of one species in a building have in common.
SHARED_STAND = 0.92
# Prior for the last ring of a timber near that of another one: (weight, years).
# The remaining weight covers reused or much later timber.
FELLING = ((0.45, 25), (0.35, 75))
# Prior chance that timbers which match each other do not follow the references.
PRIOR_FOREIGN = 0.5
# Prior chance that two timbers come from one tree.
PRIOR_ONE_TREE = 0.15
# How well two timbers match without any reference: correlations, and their weights for two trees
# of one site and for two cores of one tree (24,600 and 770 archive pairs with 80 shared rings).
MATCH = np.array([0.15, 0.30, 0.45, 0.60, 0.72, 0.84, 0.92])
TWO_TREES = np.array([0.050, 0.306, 0.431, 0.181, 0.030, 0.0018, 0.0002])
ONE_TREE = np.array([0.005, 0.020, 0.170, 0.325, 0.345, 0.120, 0.015])
BEAM = 24
SEEDS = 12
# Placements this far below the best one (in log units) are not extended.
HOPELESS = 12.0
BRANCHES = 3
# Best placements that are also moved as a whole, and rounds of moving all groups.
GROUPS = 4
ROUNDS = 3
# Placements of the other timbers that count for one timber: at most this many, and none that is
# this far below the best one (in log units).
MARGINAL = 64
NEGLIGIBLE = 10.0
# Responses of the first timber of a group that are this far below the best one are left out.
UNLIKELY = 5.0
MAX_SPECIES = 6
# A dated partner counts as support from this t value. Chance reaches it about once in 100.
SUPPORT_T = 2.5
# Timbers are averaged as one tree from this chance and this number of shared rings.
SURELY_ONE_TREE = 0.75
SHARED_RINGS = 50


@dataclass(frozen=True, slots=True)
class Timber:
    """One measured timber, oldest ring first."""

    name: str
    widths: np.ndarray
    species: str | Sequence[str] | None = None
    ring_count: str = "reviewed"
    gaps: Gaps | None = None
    bark_edge: bool | None = None


@dataclass(frozen=True, slots=True)
class TimberMatch:
    """How two timbers compare. ``offset`` is the last ring of ``second`` minus that of ``first``."""

    first: str
    second: str
    offset: int
    probability: float
    correlation: float
    t: float
    overlap: int
    one_tree: float = 0.0  # chance that both come from one tree


@dataclass(slots=True)
class BuildingDating:
    timbers: list[SeriesDating]
    matches: list[TimberMatch] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _Prepared:
    signal: np.ndarray
    gaps: dict
    classes: tuple
    species: np.ndarray  # positions in the building's species list
    weights: np.ndarray


@dataclass(frozen=True, slots=True)
class _Witness:
    """A timber, or the average of several timbers of one tree."""

    item: _Prepared
    # For every timber: chance of each distance from the last ring of the witness to its own last ring.
    members: dict[int, dict[int, float]]


Key = tuple[tuple[int, int], ...]  # (timber, position of its last ring), sorted


@dataclass(frozen=True, slots=True)
class _Group:
    """Timbers that match each other, at the best date for all of them."""

    places: Key
    key: Key  # the placement of the whole building with the group at that date
    odds: float  # log odds of all dates that the search did not visit, and of none, against that date


@dataclass(frozen=True, slots=True)
class _Pair:
    """Two timbers compared directly, without any reference."""

    chance: dict[int, float]  # chance of each offset
    strength: float  # log odds that they match
    one_tree: float  # chance that both come from one tree


class _Placements:
    """Evidence for partial placements. Each one is computed once."""

    def __init__(self, timbers: list[_Prepared], prior, mean, covariance, allowed):
        self.timbers = timbers
        self.prior = prior  # covariance between species where no reference exists
        self.allowed = allowed
        self._states = {(): (0.0, mean, covariance)}
        self._views: dict[tuple[Key, int], tuple] = {}
        self._placed: dict[Key, tuple] = {}  # species, load and ring years of the last timber
        self._pairs: dict[tuple[int, int], _Pair] = {}
        self._together: dict[Key, tuple[float, list]] = {}

    def view(self, key: Key, timber: int):
        """Evidence per year for one more timber, given the timbers already placed."""
        if (key, timber) not in self._views:
            _, mean, covariance = self.state(key)
            detail = self.detail(mean, covariance, self.timbers[timber])
            flat = detail.reshape(-1, detail.shape[-1])
            total = logsumexp(flat, axis=0)
            share = np.exp(detail - total)
            response = np.einsum("chry,r->y", share, RESPONSE**2)
            self._views[key, timber] = total, flat.argmax(axis=0).astype(np.uint16), response
        return self._views[key, timber]

    def detail(self, mean, covariance, item: _Prepared) -> np.ndarray:
        """Evidence per ring-count class, species, response and year."""
        expected, explained = self.expected(mean, covariance, item.species)
        detail = count_evidence(item.signal, expected, explained, item.classes, item.gaps)
        return detail + np.log(item.weights)[None, :, None, None]

    @staticmethod
    def expected(mean, covariance, species):
        known = 1 - covariance[species, species]
        return np.sqrt(SHARED_STAND) * mean[species], np.clip(SHARED_STAND * known, 0.0, 0.98)

    def state(self, key: Key):
        """Joint log evidence of a placement and what it teaches about the local signal."""
        if key in self._states:
            return self._states[key]
        rest, (timber, last) = key[:-1], key[-1]
        score, mean, covariance = self.state(rest)
        total, best, response = self.view(rest, timber)
        item = self.timbers[timber]
        kind, species, level = np.unravel_index(
            int(best[last]), (len(item.classes), len(item.species), len(RESPONSE))
        )
        _, missed, extra = item.classes[kind]
        position = item.species[species]
        expected, explained = self.expected(mean, covariance, position)
        path = best_path(
            item.signal,
            expected,
            explained,
            last,
            response=float(RESPONSE[level]),
            missed=missed,
            extra=extra,
            gaps=item.gaps,
        )
        score += float(total[last] + self.year_prior(rest)[last]) + np.log1p(-PRIOR_UNDATABLE)
        load = float(np.sqrt(response[last] * SHARED_STAND))
        self._states[key] = (score, *_learn(mean, covariance, position, load, item.signal, path))
        self._placed[key] = int(position), load, path
        return self._states[key]

    def year_prior(self, key: Key) -> np.ndarray:
        """Log prior for the last ring of one more timber."""
        uniform = self.allowed / self.allowed.sum()
        prior = uniform.astype(float)
        if key:
            years = np.arange(len(uniform))
            prior = prior * (1 - sum(weight for weight, _ in FELLING))
            for weight, reach in FELLING:
                for _, last in key:
                    near = (np.abs(years - last) <= reach) & self.allowed
                    prior += weight / len(key) * near / near.sum()
        with np.errstate(divide="ignore"):
            return np.log(prior)

    def search(self) -> dict[Key, float]:
        """Beam search. Returns the log weight of every placement that was visited."""
        count, stay = len(self.timbers), np.log(PRIOR_UNDATABLE)
        visited: dict[Key, float] = {(): count * stay}
        frontier = [
            ((timber, int(last)),)
            for timber in range(count)
            for last in _top(self.view((), timber)[0] + self.year_prior(()), SEEDS)
        ]
        frontier = _promising({key: self.state(key)[0] for key in frontier}, 2 * BEAM)
        for depth in range(1, count + 1):
            following: dict[Key, float] = {}
            for key in frontier:
                score = self.state(key)[0]
                visited[key] = score + (count - depth) * stay
                prior = self.year_prior(key)
                placed = {timber for timber, _ in key}
                for timber in set(range(count)) - placed:
                    gain = self.view(key, timber)[0] + prior
                    for last in _top(gain, BRANCHES):
                        extended = tuple(sorted((*key, (timber, int(last)))))
                        following[extended] = max(following.get(extended, -np.inf), score + gain[last])
            frontier = _promising(following, BEAM)
        return visited

    def compare(self, first: int, second: int) -> _Pair:
        """Chance of each offset between two timbers, without any reference."""
        if (first, second) not in self._pairs:
            a, b = self.timbers[first], self.timbers[second]
            known, pad = np.isfinite(a.signal), np.zeros(len(b.signal))
            signal = np.concatenate([pad, np.where(known, np.clip(a.signal, -2.5, 2.5), 0.0), pad])
            explained = np.concatenate([pad, known, pad])
            # The count of either timber can be wrong. The less certain one decides.
            classes = max(a.classes, b.classes, key=lambda kinds: sum(w * (m + e) for w, m, e in kinds))
            errors = [(missed, extra) for _, missed, extra in classes]
            kin = max(self.prior[i, j] for i in a.species for j in b.species)
            detail = log_evidence(
                b.signal, signal[None], explained[None], errors, gaps=b.gaps, response=MATCH * kin
            )[:, 0]
            detail += np.log([weight for weight, _, _ in classes])[:, None, None]
            last = len(pad) + len(a.signal) - 1
            chance_one = PRIOR_ONE_TREE if set(a.species) & set(b.species) else 1e-9
            near = self._blank(len(signal)).year_prior(((first, last),)) + np.log1p(-PRIOR_UNDATABLE)
            two, one = (
                logsumexp((detail + np.log(weights)[None, :, None]).reshape(-1, len(signal)), axis=0)
                + np.log(share)
                + near
                for weights, share in ((TWO_TREES, 1 - chance_one), (ONE_TREE, chance_one))
            )
            total = float(logsumexp(np.logaddexp(two, one)))
            chance = np.exp(np.logaddexp(two, one) - np.logaddexp(total, np.log(PRIOR_UNDATABLE)))
            self._pairs[first, second] = _Pair(
                {int(year) - last: float(chance[year]) for year in np.flatnonzero(chance > 0.01)},
                total - np.log(PRIOR_UNDATABLE),
                float(np.exp(logsumexp(one) - total)),
            )
        return self._pairs[first, second]

    def _blank(self, years: int) -> _Placements:
        """The same timbers on a calendar without references."""
        mean = np.zeros((len(self.prior), years))
        covariance = np.repeat(self.prior[:, :, None], years, axis=2)
        return _Placements(self.timbers, self.prior, mean, covariance, np.ones(years, dtype=bool))

    def matching_groups(self) -> list[Key]:
        """Sets of timbers that match each other, with their places relative to the first one.

        Single linkage: the strongest pair comes first, and every link makes a larger group.
        """
        links = []
        for first, second in combinations(range(len(self.timbers)), 2):
            pair = self.compare(first, second)
            offset = max(sorted(pair.chance), key=pair.chance.get, default=0)
            if pair.chance.get(offset, 0.0) >= 0.5:
                links.append((pair.strength, first, second, offset))
        member = {timber: {timber: 0} for timber in range(len(self.timbers))}
        found = []
        for _, first, second, offset in sorted(links, reverse=True):
            one, other = member[first], member[second]
            if one is not other:
                shift = one[first] + offset - other[second]
                joined = one | {timber: place + shift for timber, place in other.items()}
                member |= dict.fromkeys(joined, joined)
                found.append(_relative(tuple(sorted(joined.items()))))
        return found

    def move_groups(self, visited: dict[Key, float]) -> list[_Group]:
        """Try groups of matching timbers at every calendar position, and at none.

        The search judges one timber at a time, so it sees only a few of the
        dates that a group can have. This adds the likely ones of the others to
        ``visited`` and returns the weight of the rest.
        """
        matching = self.matching_groups()
        fixed_by: dict[Key, Key] = {}
        groups: dict[Key, _Group] = {}
        for _ in range(ROUNDS):
            before = dict(fixed_by)
            ranked = sorted(visited, key=lambda key: (-visited[key], key))
            wholes = list(dict.fromkeys(_relative(key) for key in ranked if len(key) > 1))[:GROUPS]
            for members in dict.fromkeys(matching + wholes):
                best = min(visited, key=lambda key: (-visited[key], key))
                moving = {timber for timber, _ in members}
                fixed = tuple(place for place in best if place[0] not in moving)
                if fixed_by.get(members) != fixed:
                    fixed_by[members] = fixed
                    group = self._move(members, fixed, visited)
                    if group is not None:
                        groups[members] = group
            if fixed_by == before:
                break
        return list(groups.values())

    def _move(self, members: Key, fixed: Key, visited: dict[Key, float]) -> _Group | None:
        """Move one group through all years while the timbers in ``fixed`` stay."""
        lasts = np.array([last for _, last in members])
        searched = np.flatnonzero(self.allowed)
        shifts = np.arange(searched[0] - lasts.min(), searched[-1] - lasts.max() + 1)
        if not len(shifts):
            return None
        absent = (len(self.timbers) - len(fixed) - len(members)) * np.log(PRIOR_UNDATABLE)
        together, signals = self.together(members)
        _, mean, covariance = self.state(fixed)
        weights = self._arrangement(members, fixed, shifts) + logsumexp(
            np.array([share + self._fit(signal, mean, covariance, shifts) for share, signal in signals]),
            axis=0,
        )
        base = self.state(fixed)[0] + absent + together + len(members) * np.log1p(-PRIOR_UNDATABLE)
        # Without a year, only the distances between the timbers have a prior.
        nowhere = np.log(PRIOR_FOREIGN / (1 - PRIOR_FOREIGN)) + np.log(len(searched))
        nowhere += self._arrangement(members, (), shifts[:1])[0]

        def moved(shift: int) -> Key:
            return tuple(sorted((*fixed, *((timber, last + shift) for timber, last in members))))

        keys = [moved(int(shift)) for shift in shifts]
        for rank, choice in enumerate(np.argsort(-weights, kind="stable")[:SEEDS]):
            likely = base + weights[choice] > max(visited.values()) - NEGLIGIBLE
            if keys[choice] not in visited and (likely or rank == 0):
                visited[keys[choice]] = self.state(keys[choice])[0] + absent
        seen = np.array([key in visited for key in keys])
        best = max(np.flatnonzero(seen), key=lambda choice: visited[keys[choice]])
        rest = float(logsumexp(np.append(weights[~seen], nowhere)))
        # The group matches itself equally well at every date and at none. Compare on that basis,
        # unless placing one timber after another explains it even better.
        found = max(weights[best], visited[keys[best]] - base)
        places = tuple((timber, last + int(shifts[best])) for timber, last in members)
        return _Group(places, keys[best], rest - float(found))

    def together(self, members: Key) -> tuple[float, list]:
        """How well the timbers of a group match each other, and their joint signal.

        Nothing tells how closely the first timber follows the others, so every response is
        tried. Each likely one gives a log share and a signal.
        """
        if members not in self._together:
            parts = [self._stack(members, response) for response in RESPONSE]
            evidence = np.array([part[0] for part in parts]) + np.log(RESPONSE_WEIGHT)
            total = float(logsumexp(evidence))
            signals = [
                (share - total, signal)
                for share, (_, signal) in zip(evidence, parts, strict=True)
                if share > evidence.max() - UNLIKELY
            ]
            self._together[members] = total, signals
        return self._together[members]

    def _stack(self, members: Key, response: float) -> tuple[float, dict]:
        """Place a group on a calendar without references, one timber after another.

        Returns the evidence and the joint signal: for each set of species, the years that have
        rings of these species, with a precision and a mean per year and species.
        """
        # Missing rings make a timber older than its number of rings.
        start = min(last - 2 * len(self.timbers[timber].signal) for timber, last in members)
        blank = self._blank(max(last for _, last in members) - start + 1)
        years = blank.allowed.size
        precision, weighted = np.zeros((2, len(self.prior), years))
        evidence, key = 0.0, ()
        for timber, last in members:
            total, best, squares = blank.view(key, timber)
            if not key:
                blank._views[key, timber] = total, best, np.full_like(squares, response**2)
            evidence += float(total[last - start])
            key = (*key, (timber, last - start))
            blank.state(key)
            species, load, path = blank._placed[key]
            signal = self.timbers[timber].signal
            usable = np.isfinite(signal) & (path >= 0)
            np.add.at(precision[species], path[usable], load**2 / (1 - load**2))
            np.add.at(weighted[species], path[usable], load * signal[usable] / (1 - load**2))
        joint = {}
        for pattern in np.unique(precision > 0, axis=1).T:
            rows = np.flatnonzero(pattern)
            if rows.size:
                at = np.flatnonzero(((precision > 0) == pattern[:, None]).all(axis=0))
                known = precision[np.ix_(rows, at)].T
                joint[tuple(rows)] = at + start, known, weighted[np.ix_(rows, at)].T / known
        return evidence, joint

    def _fit(self, signal: dict, mean, covariance, shifts) -> np.ndarray:
        """How much better the signal of a group fits at every shift than on a calendar without references."""
        fits = np.zeros(len(shifts))
        for species, (years, precision, observed) in signal.items():
            at = np.ix_(species, species)
            noise = np.einsum("yi,ij->yij", 1 / precision, np.eye(len(species)))
            unknown = _log_density(observed, self.prior[at] + noise)
            row, column = np.nonzero(
                (years[:, None] + shifts >= 0) & (years[:, None] + shifts < mean.shape[1])
            )
            place = years[row] + shifts[column]
            spread = np.moveaxis(covariance[at][..., place], 2, 0) + noise[row]
            known = _log_density(observed[row] - mean[list(species)][:, place].T, spread)
            fits += np.bincount(column, known - unknown[row], minlength=len(shifts))
        return fits

    def _arrangement(self, moving: Key, fixed: Key, shifts: np.ndarray) -> np.ndarray:
        """Log prior for the last rings of a group at every shift, given the timbers that stay.

        The same as ``year_prior`` for one timber after another.
        """
        searched = np.append(0, np.cumsum(self.allowed))
        total = np.zeros(len(shifts))
        for index, (_, last) in enumerate(moving):
            years, partners = last + shifts, len(fixed) + index
            prior = np.full(len(shifts), 1.0 / searched[-1])
            if partners:
                prior *= 1 - sum(weight for weight, _ in FELLING)
            for weight, reach in FELLING if partners else ():
                places = [np.full(len(shifts), place) for _, place in fixed]
                places += [place + shifts for _, place in moving[:index]]
                for place in places:
                    span = (
                        searched[np.minimum(place + reach + 1, len(self.allowed))]
                        - searched[np.maximum(place - reach, 0)]
                    )
                    prior += weight / partners * (np.abs(years - place) <= reach) / np.maximum(span, 1)
            total += np.log(prior)
        return total

    def marginal(self, visited: dict[Key, float], groups: list[_Group], timber: int):
        """Posterior over all calendar years for one timber, over all placements of the others."""
        count, stay = len(self.timbers), np.log(PRIOR_UNDATABLE)
        others: dict[Key, float] = {}
        weights = [*visited.items(), *((group.key, visited[group.key] + group.odds) for group in groups)]
        for key, weight in weights:
            rest = _without(key, timber)
            others[rest] = max(others.get(rest, -np.inf), weight)
        ranked = sorted(others, key=lambda key: (-others[key], key))[:MARGINAL]
        contexts = [
            (rest, self.state(rest)[0] + (count - 1 - len(rest)) * stay)
            for rest in ranked
            if others[rest] > others[ranked[0]] - NEGLIGIBLE
        ]
        # Another group may have a date that the search did not visit, or none.
        for group in groups:
            here = [(weight, rest) for rest, weight in contexts if set(group.places) <= set(rest)]
            if here:
                weight = float(logsumexp(np.array([weight for weight, _ in here]))) + group.odds
                if weight > max(weight for _, weight in contexts) - NEGLIGIBLE:
                    rest = tuple(place for place in max(here)[1] if place not in group.places)
                    contexts.append((rest, weight))
        joint = np.array(
            [
                weight
                + self.view(rest, timber)[0]
                + with_outside(self.year_prior(rest), self.allowed)
                + np.log1p(-PRIOR_UNDATABLE)
                for rest, weight in contexts
            ]
        )
        # No date: this timber matches nothing, or its own group has another date or none.
        no_date = [weight + stay for _, weight in contexts]
        for group in groups:
            last = dict(group.places).get(timber)
            if last is not None:
                partners = set(_without(group.places, timber))
                here = [
                    row[last] for (rest, _), row in zip(contexts, joint, strict=True) if partners <= set(rest)
                ]
                if here:
                    no_date.append(float(logsumexp(np.array(here))) + group.odds)
        undated = float(logsumexp(np.array(no_date)))
        total = np.logaddexp(float(logsumexp(joint)), undated)
        posterior = np.exp(logsumexp(joint, axis=0) - total)
        top = int(np.where(self.allowed, posterior, 0.0).argmax())
        return posterior, float(np.exp(undated - total)), contexts[int(joint[:, top].argmax())][0]


def _log_density(residual: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Log density of a normal distribution per row, without its constant part."""
    solved = np.linalg.solve(spread, residual[..., None])[..., 0]
    return -0.5 * ((residual * solved).sum(axis=1) + np.linalg.slogdet(spread)[1])


def _without(key: Key, timber: int) -> Key:
    return tuple(place for place in key if place[0] != timber)


def _relative(key: Key) -> Key:
    """The places of a group's timbers relative to the first one."""
    return tuple((timber, last - key[0][1]) for timber, last in key)


def _promising(scores: dict[Key, float], count: int) -> list[Key]:
    ranked = sorted(scores, key=lambda key: (-scores[key], key))[:count]
    return [key for key in ranked if scores[key] > scores[ranked[0]] - HOPELESS]


def _top(values: np.ndarray, count: int) -> np.ndarray:
    order = np.argsort(-values, kind="stable")[:count]
    return order[np.isfinite(values[order])]


def _learn(mean, covariance, species: int, load: float, signal, path):
    """Update the local signal of all species with one dated timber (a Kalman update)."""
    usable = np.isfinite(signal) & (path >= 0)
    years, first = np.unique(path[usable], return_index=True)
    observed = np.clip(signal[usable][first], -2.5, 2.5)
    shared = covariance[:, species, years]
    spread = load**2 * covariance[species, species, years] + 1 - load**2
    surprise = observed - load * mean[species, years]
    mean, covariance = mean.copy(), covariance.copy()
    mean[:, years] += load * shared * surprise / spread
    covariance[:, :, years] -= load**2 * shared[:, None] * shared[None] / spread
    return mean, covariance


def date_building(
    timbers: Sequence[Timber],
    *,
    location: tuple[float, float],
    bank: ReferenceBank | None = None,
    model: NetworkModel | None = None,
    year_range: tuple[int | None, int | None] | None = None,
) -> BuildingDating:
    """Date all timbers of one building with their shared signal."""
    timbers = list(timbers)
    if not timbers:
        raise ValueError("Give at least one timber.")
    remarks = {}
    for index, timber in enumerate(timbers):
        widths, gaps, remarks[index] = drop_empty_ends(timber.widths, timber.gaps)
        timbers[index] = replace(timber, widths=widths, gaps=gaps)
    names = [timber.name for timber in timbers]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"Every timber needs its own name. Used more than once: {', '.join(twice)}.")
    if location is None:
        raise ValueError("Give the location of the building as latitude and longitude.")
    model = model or NetworkModel(bank or default_bank())
    bank = model.bank
    (place,), _ = resolve_places(location, bank)
    allowed = resolve_search(year_range)
    # A timber that cannot be used must not block the others.
    signals: dict[int, np.ndarray] = {}
    problems: dict[int, str] = {}
    for index, timber in enumerate(timbers):
        if timber.ring_count not in RING_COUNT:
            raise ValueError(f"ring_count must be one of {', '.join(RING_COUNT)}.")
        try:
            signals[index] = standardize_widths(timber.widths)
        except ValueError as exc:
            problems[index] = str(exc)
    if not signals:
        raise ValueError("None of the timbers can be dated. " + " ".join(sorted(set(problems.values()))))
    choices = {index: _species_choice(timbers[index].species, bank, place) for index in signals}
    codes = sorted({code for chosen, _ in choices.values() for code in chosen})
    items = {
        index: _Prepared(
            signals[index],
            timbers[index].gaps,
            RING_COUNT[timbers[index].ring_count],
            np.array([codes.index(code) for code in choices[index][0]]),
            choices[index][1],
        )
        for index in signals
    }
    network = model.group_prior(codes), *model.predict_group(codes, *place), allowed
    alone = _Placements(list(items.values()), *network)
    witnesses, notes = _witnesses(alone, [timbers[index] for index in items])

    # Strong timbers come first, so weak ones are judged with all the help there is.
    single = _Placements([witness.item for witness in witnesses], *network)
    strength = [float(single.view((), i)[0][allowed].max()) for i in range(len(witnesses))]
    usable = list(items)
    first_name = [names[usable[min(witness.members)]] for witness in witnesses]
    order = sorted(range(len(witnesses)), key=lambda i: (-strength[i], first_name[i]))
    placements = _Placements([witnesses[i].item for i in order], *network)
    placements._views = {((), order.index(i)): view for ((), i), view in single._views.items()}

    visited = placements.search()
    groups = placements.move_groups(visited)
    results: dict[int, SeriesDating] = {}
    for rank, position in enumerate(order):
        marginal = placements.marginal(visited, groups, rank)
        for member, distances in witnesses[position].members.items():
            index = usable[member]
            results[index] = _timber_result(
                placements, rank, marginal, distances, items[index], timbers[index], codes, model, place
            )
            curve, _ = posterior_from(alone.view((), member)[0], allowed)
            curve = np.where(allowed, curve, 0.0)
            results[index].alone = (int(curve.argmax()) + FIRST_YEAR, float(curve.max()))
    for index, problem in problems.items():
        results[index] = _unusable(timbers[index], problem, allowed, place, bank)
    for index, result in results.items():
        result.warnings[:0] = remarks[index]
    building = BuildingDating([results[index] for index in range(len(timbers))], warnings=notes)
    offsets = _offsets(placements, visited, groups)
    building.matches = _matches(
        alone, [witnesses[position] for position in order], offsets, [names[index] for index in usable]
    )
    _add_support(building)
    return building


def _witnesses(alone: _Placements, timbers: list[Timber]) -> tuple[list[_Witness], list[str]]:
    """Make one witness of all timbers that clearly come from one tree. The notes tell the user about them."""
    items, notes = alone.timbers, []

    def chances(first: int, second: int) -> dict[int, float]:
        """Chance of each distance from the last ring of the first timber to that of the second one."""
        found = alone.compare(min(first, second), max(first, second)).chance
        return found if first < second else {-offset: chance for offset, chance in found.items()}

    linked = {index: (index,) for index in range(len(items))}
    for first, second in combinations(range(len(items)), 2):
        pair = alone.compare(first, second)
        offset = max(sorted(pair.chance), key=pair.chance.get, default=0)
        agreement = _agreement(items[first].signal, items[second].signal, offset)
        related = pair.one_tree >= SURELY_ONE_TREE and agreement and agreement[2] >= SHARED_RINGS
        if related and not items[first].gaps and not items[second].gaps:
            joined = tuple(sorted({*linked[first], *linked[second]}))
            linked |= dict.fromkeys(joined, joined)
    witnesses = []
    for members in dict.fromkeys(linked.values()):
        # The longest timber leads. All others get their place from the direct comparison with it.
        lead = min(members, key=lambda index: (-len(items[index].signal), timbers[index].name))
        near = [i for i in members if i == lead or max(chances(lead, i).values(), default=0.0) >= 0.5]
        witnesses += [_Witness(items[i], {i: {0: 1.0}}) for i in members if i not in near]
        if len(near) == 1:
            witnesses.append(_Witness(items[lead], {lead: {0: 1.0}}))
            continue
        names = {timbers[index].name: index for index in near}
        notes.append(f"{_listed(list(names))} probably come from one tree. They count as one witness.")
        combined = combine_radii({name: timbers[index].widths for name, index in names.items()})
        apart = [item.second for item in combined.comparisons if item.status != "agree"]
        if apart:
            notes.append(
                f"The ring counts of {timbers[lead].name} and {_listed(apart)} do not clearly agree. "
                f"Look for a missed or a false ring."
            )
            same = {name: timbers[index].widths for name, index in names.items() if name not in apart}
            combined = combine_radii(same)
        counts = {timbers[index].ring_count for name, index in names.items() if name not in apart}
        if combined.comparisons:
            count = "verified" if "verified" in counts | {combined.ring_count} else "reviewed"
        else:
            # Another board of the tree contradicts this count, so it is not verified.
            count = "automatic" if "automatic" in counts else "reviewed"
        average = replace(items[lead], signal=standardize_widths(combined.widths), classes=RING_COUNT[count])
        distances = {index: {0: 1.0} if index == lead else chances(lead, index) for index in near}
        shift = combined.newer_rings
        witnesses.append(
            _Witness(
                average, {i: {k - shift: chance for k, chance in d.items()} for i, d in distances.items()}
            )
        )
    return witnesses, notes


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _unusable(timber: Timber, problem: str, allowed, place, bank) -> SeriesDating:
    result = summarize(
        name=timber.name,
        rings=len(timber.widths),
        posterior=np.zeros(len(allowed)),
        undatable=1.0,
        allowed=allowed,
        ring_count=timber.ring_count,
        orientation="pith_to_bark",
        species=(),
        location=place,
        log_evidence=0.0,
        bark_edge=timber.bark_edge,
        bank=bank,
    )
    result.warnings.append(problem)
    return result


def _species_choice(species, bank: ReferenceBank, place) -> tuple[list[str], np.ndarray]:
    """Species hypotheses of a timber. Unknown wood is limited to common local species."""
    codes, weights = resolve_species(species, bank)
    if len(codes) > MAX_SPECIES:
        near = np.exp(-np.hypot(bank.latitude - place[0], 0.75 * (bank.longitude - place[1])) / 3.0)
        weights = np.array([near[bank.species == code].sum() for code in codes])
        kept = np.sort(np.argsort(-weights, kind="stable")[:MAX_SPECIES])
        codes, weights = [codes[i] for i in kept], weights[kept] / weights[kept].sum()
    return codes, weights


def _timber_result(placements, rank, marginal, distances, item, timber, codes, model, place) -> SeriesDating:
    """The result for one timber, whose last ring lies at one of ``distances`` from that of its witness."""
    witness, undatable, others = marginal
    posterior = np.zeros(len(witness))
    for distance, chance in distances.items():
        years = np.arange(max(0, -distance), min(len(witness), len(witness) - distance))
        posterior[years + distance] += chance * witness[years]
    undatable += float(witness.sum() - posterior.sum())
    chosen = tuple(codes[i] for i in item.species)
    evidence = placements.view(others, rank)[0]
    result = summarize(
        name=timber.name,
        rings=len(item.signal),
        posterior=posterior,
        undatable=undatable,
        allowed=placements.allowed,
        ring_count=timber.ring_count,
        orientation="pith_to_bark",
        species=chosen,
        location=place,
        log_evidence=float(evidence[placements.allowed].max()),
        bark_edge=timber.bark_edge,
        bank=model.bank,
    )
    add_warnings(result, model.bank)
    if result.outer_ring_year is None:
        return result
    last = result.outer_ring_year - FIRST_YEAR
    _, mean, covariance = placements.state(others)
    detail = placements.detail(mean, covariance, item)[..., last]
    _, species, response = np.unravel_index(int(detail.argmax()), detail.shape)
    share = np.exp(detail - detail.max()).sum(axis=(0, 2))
    if len(chosen) > 1:
        ranking = np.argsort(-share, kind="stable")[:5]
        result.likely_species = [(chosen[i], float(share[i] / share.sum())) for i in ranking]
    expected, explained = placements.expected(mean, covariance, item.species[species])
    per_class = logsumexp(detail.reshape(len(item.classes), -1), axis=1)
    explain_alignment(
        result,
        item.signal,
        expected,
        explained,
        per_class,
        item.classes,
        float(RESPONSE[response]),
        item.gaps,
    )
    add_evidence(result, model, (chosen[species], *place), item.signal)
    return result


def _offsets(placements, visited, groups) -> dict[tuple[int, int], dict[int, float]]:
    """Chance of each offset between two witnesses. It holds even when the calendar date is open."""
    parts, weights = [(key,) for key in visited], list(visited.values())
    # A group keeps its relative dates at every calendar position and at none. So do the others.
    for group in groups:
        here = [weight for key, weight in visited.items() if set(group.places) <= set(key)]
        parts.append((group.places, tuple(place for place in group.key if place not in group.places)))
        weights.append(float(logsumexp(np.array(here))) + group.odds)
    weights = np.exp(np.array(weights) - float(logsumexp(np.array(weights))))
    offsets = {pair: {} for pair in combinations(range(len(placements.timbers)), 2)}
    for part, weight in zip(parts, weights, strict=True):
        for key in part:
            for (first, last), (second, other) in combinations(key, 2):
                pair = offsets[first, second]
                pair[other - last] = pair.get(other - last, 0.0) + float(weight)
    for (first, second), pair in offsets.items():
        # Wood from elsewhere can match each other and no reference, so compare such pairs directly.
        unsure = 1 - sum(pair.values())
        if unsure > 0.01:
            for offset, probability in placements.compare(first, second).chance.items():
                pair[offset] = pair.get(offset, 0.0) + unsure * probability
    return offsets


def _matches(alone, witnesses, offsets, names) -> list[TimberMatch]:
    """All pairs of timbers that match each other."""
    source = {timber: rank for rank, witness in enumerate(witnesses) for timber in witness.members}
    matches = []
    for first, second in combinations(range(len(names)), 2):
        one, other = source[first], source[second]
        pair = alone.compare(first, second)
        if one == other:
            chances = pair.chance
        else:
            chances, sign = {}, 1 if one < other else -1
            for between, weight in offsets[min(one, other), max(one, other)].items():
                for near, chance in witnesses[one].members[first].items():
                    for far, likely in witnesses[other].members[second].items():
                        offset = sign * between + far - near
                        chances[offset] = chances.get(offset, 0.0) + weight * chance * likely
        offset = max(sorted(chances), key=chances.get, default=0)
        if chances.get(offset, 0.0) < 0.5:
            continue
        agreement = _agreement(alone.timbers[first].signal, alone.timbers[second].signal, offset)
        if agreement is not None:
            probability = min(chances[offset], 1.0)
            matches.append(
                TimberMatch(names[first], names[second], offset, probability, *agreement, pair.one_tree)
            )
    return sorted(matches, key=lambda match: (-match.probability, match.first, match.second))


def _agreement(a: np.ndarray, b: np.ndarray, offset: int) -> tuple[float, float, int] | None:
    """Correlation, t and overlap of two signals when ``b`` ends ``offset`` years after ``a``."""
    start_a, start_b = -len(a), offset - len(b)
    low, high = max(start_a, start_b), min(0, offset)
    if high - low < 20:
        return None
    x, y = a[low - start_a : high - start_a], b[low - start_b : high - start_b]
    both = np.isfinite(x) & np.isfinite(y)
    overlap = int(both.sum())
    if overlap < 20 or x[both].std() == 0 or y[both].std() == 0:
        return None
    r = float(np.clip(np.corrcoef(x[both], y[both])[0, 1], -0.9999, 0.9999))
    return r, float(r * np.sqrt((overlap - 2) / (1 - r * r))), overlap


def _add_support(building: BuildingDating) -> None:
    """Name the dated timbers that match each timber at the reported years."""
    years = {timber.name: timber.outer_ring_year for timber in building.timbers}
    placed = {timber.name for timber in building.timbers if timber.status in ("recommended", "placed")}
    for match in building.matches:
        pair = {match.first, match.second}
        if match.t < SUPPORT_T or None in (years[match.first], years[match.second]):
            continue
        # The other half of the same log proves nothing new.
        if match.one_tree >= SURELY_ONE_TREE:
            continue
        if years[match.second] - years[match.first] != match.offset:
            continue
        for timber in building.timbers:
            if timber.name in pair:
                timber.supported_by += sorted((pair - {timber.name}) & placed)
