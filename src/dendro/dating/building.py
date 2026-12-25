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

Two boards of one log are one witness, not two. Of all timbers that clearly come
from one tree, only the one that the references date best takes part in the
search, or its average with the others if they have the same count. The others
get their years from it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import combinations, pairwise

import numpy as np

from .alignment import (
    RESPONSE,
    RESPONSE_WEIGHT,
    RING_COUNT,
    SLACK,
    Gaps,
    best_path,
    log_evidence,
    logsumexp,
    years_left,
)
from .bank import FIRST_YEAR, ReferenceBank, default_bank
from .model import NetworkModel
from .replicates import combine_radii
from .series import standardize_widths
from .single import (
    CONFIDENT,
    LIKELY,
    PLACEMENT_YEARS,
    PRIOR_UNDATABLE,
    SeriesDating,
    add_evidence,
    add_warnings,
    classify,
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
# From this chance on, two timbers count as one tree. Averages need this number of shared rings.
SURELY_ONE_TREE = 0.75
SHARED_RINGS = 50
# Offsets between two timbers that are less likely than this are left out.
RARE = 1e-4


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
    placement_probability: float  # that the offset is right within two years
    correlation: float
    t: float
    overlap: int
    one_tree: float = 0.0  # chance that both come from one tree

    @property
    def status(self) -> str:
        """The same words as for a calendar date: "recommended", "placed" or "candidate"."""
        return classify(self.probability, self.placement_probability)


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
    """The timber of a tree that takes part in the search, or the average of several ones."""

    lead: int
    item: _Prepared
    # For every timber of the tree: chance of each distance from the last ring of ``item`` to its own.
    members: dict[int, dict[int, float]]
    view: tuple  # evidence per year from the references alone
    fit: float  # the best of it


Key = tuple[tuple[int, int], ...]  # (timber, position of its last ring), sorted


@dataclass(frozen=True, slots=True)
class _Group:
    """Timbers that match each other, at the best date for all of them."""

    places: Key
    key: Key  # the placement of the whole building with the group at that date
    rest: float  # log weight of all dates that the search did not visit, and of none


@dataclass(frozen=True, slots=True)
class _Scenario:
    """One possible placement of the whole building."""

    weight: float  # log weight
    key: Key
    elsewhere: frozenset[int] = frozenset()  # timbers of groups with a date that was not visited, or none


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
        if (first, second) in self._pairs:
            return self._pairs[first, second]
        if first > second:
            pair = self.compare(second, first)
            return replace(pair, chance={-offset: chance for offset, chance in pair.chance.items()})
        a, b = self.timbers[first], self.timbers[second]
        kin = max(self.prior[i, j] for i in a.species for j in b.species)
        reach = max(len(item.signal) + SLACK + sum(h for _, h in item.gaps.values()) for item in (a, b))
        # Both timbers take both roles. A timber with a gap gives a poor calendar for one without.
        runs = []
        if b.gaps or not a.gaps:
            runs.append(_apart(a, b, MATCH * kin, reach))
        if a.gaps or not b.gaps:
            runs.append(_apart(b, a, MATCH * kin, reach)[:, ::-1])
        detail = logsumexp(np.stack(runs), axis=0) - (np.log(2) if a.gaps and b.gaps else 0.0)
        offsets = np.arange(-reach, reach + 1)
        prior = np.full(len(offsets), (1 - sum(weight for weight, _ in FELLING)) / len(offsets))
        for weight, years in FELLING:
            prior += weight / (2 * years + 1) * (np.abs(offsets) <= years)
        chance_one = PRIOR_ONE_TREE if set(a.species) & set(b.species) else 1e-9
        two, one = (
            logsumexp(detail + np.log(share * weights)[:, None], axis=0)
            + np.log(prior)
            + np.log1p(-PRIOR_UNDATABLE)
            for weights, share in ((TWO_TREES, 1 - chance_one), (ONE_TREE, chance_one))
        )
        both = np.logaddexp(two, one)
        total = float(logsumexp(both))
        chance = np.exp(both - np.logaddexp(total, np.log(PRIOR_UNDATABLE)))
        self._pairs[first, second] = _Pair(
            {int(offsets[i]): float(chance[i]) for i in np.flatnonzero(chance > RARE)},
            total - np.log(PRIOR_UNDATABLE),
            float(np.exp(logsumexp(one) - total)),
        )
        return self._pairs[first, second]

    def like(self, timbers: list[_Prepared]) -> _Placements:
        """The same place and calendar for other timbers."""
        _, mean, covariance = self.state(())
        return _Placements(timbers, self.prior, mean, covariance, self.allowed)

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
        # Beforehand, no year is as likely as all years together.
        nowhere = np.log(PRIOR_FOREIGN / (1 - PRIOR_FOREIGN))
        nowhere += float(logsumexp(self._arrangement(members, (), shifts)))

        def moved(shift: int) -> Key:
            return tuple(sorted((*fixed, *((timber, last + shift) for timber, last in members))))

        keys = [moved(int(shift)) for shift in shifts]
        for rank, choice in enumerate(np.argsort(-weights, kind="stable")[:SEEDS]):
            likely = base + weights[choice] > max(visited.values()) - NEGLIGIBLE
            if keys[choice] not in visited and (likely or rank == 0):
                visited[keys[choice]] = self.state(keys[choice])[0] + absent
        seen = np.array([key in visited for key in keys])
        best = max(np.flatnonzero(seen), key=lambda choice: visited[keys[choice]])
        places = tuple((timber, last + int(shifts[best])) for timber, last in members)
        return _Group(places, keys[best], float(logsumexp(np.append(weights[~seen], nowhere))))

    def _odds(self, group: _Group, others: Key) -> float:
        """Log odds that a group has another date or none, against its date, with ``others`` in place."""
        members, shift = _relative(group.places), np.array([group.places[0][1]])
        together, signals = self.together(members)
        score, mean, covariance = self.state(others)
        fit = [share + self._fit(signal, mean, covariance, shift)[0] for share, signal in signals]
        here = self._arrangement(members, others, shift)[0] + logsumexp(np.array(fit))
        # The group matches itself equally well at every date and at none. Compare on that basis,
        # unless placing one timber after another explains it even better.
        whole = self.state(tuple(sorted((*others, *group.places))))[0]
        one_by_one = whole - score - together - len(members) * np.log1p(-PRIOR_UNDATABLE)
        return group.rest - float(max(here, one_by_one))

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

    def scenarios(self, visited: dict[Key, float], groups: list[_Group]) -> list[_Scenario]:
        """The possible placements of the building, the likely ones first.

        All timbers use this one list. So two timbers that belong together also get their dates together.
        """
        found = {(key, frozenset()): weight for key, weight in visited.items()}
        moved = dict.fromkeys((group.key, frozenset()) for group in groups)
        for group in sorted(groups, key=lambda group: (len(group.places), group.places)):
            least = max(found.values()) - NEGLIGIBLE
            likely = [place for place in moved if found[place] > least and set(group.places) <= set(place[0])]
            for key, elsewhere in sorted(likely, key=lambda place: -found[place])[:BEAM]:
                others = tuple(place for place in key if place not in group.places)
                place = others, elsewhere | {timber for timber, _ in group.places}
                weight = found[key, elsewhere] + self._odds(group, others)
                # The same timbers can be elsewhere together, or each on its own.
                found[place] = float(np.logaddexp(found.get(place, -np.inf), weight))
                moved[place] = None
        ranked = sorted(found.items(), key=lambda item: -item[1])
        return [_Scenario(weight, *place) for place, weight in ranked]

    def marginal(self, scenarios: list[_Scenario], timber: int):
        """Posterior over all calendar years for one timber, over all placements of the others.

        A year that a scenario gives to the timber counts with the weight of that scenario, so all
        timbers use the same weights. The evidence of the timber fills in the other years.
        """
        stay = np.log(PRIOR_UNDATABLE)
        contexts: dict[tuple, list[_Scenario]] = {}
        no_date = []
        for scenario in scenarios:
            context = _without(scenario.key, timber), scenario.elsewhere
            if timber in scenario.elsewhere:
                no_date.append(scenario.weight)
            elif context in contexts:
                contexts[context].append(scenario)
            elif not contexts or (
                len(contexts) < MARGINAL and scenario.weight > scenarios[0].weight - NEGLIGIBLE
            ):
                contexts[context] = [scenario]
        joint, signals = [], []
        for (rest, _), alike in contexts.items():
            # These scenarios differ only in this timber. The best one sets the scale of the evidence.
            weights = {dict(scenario.key).get(timber): scenario.weight for scenario in alike}
            place = dict(alike[0].key).get(timber)
            signals.append(rest if place is None else self.others(alike[0].key, timber))
            own = self.view(signals[-1], timber)[0] + with_outside(self.year_prior(rest), self.allowed)
            own = own + np.log1p(-PRIOR_UNDATABLE)
            others = alike[0].weight - (stay if place is None else float(own[place]))
            no_date.append(weights.pop(None, others + stay))
            own += others
            own[list(weights)] = list(weights.values())
            joint.append(own)
        joint = np.array(joint)
        undated = float(logsumexp(np.array(no_date)))
        total = np.logaddexp(float(logsumexp(joint)), undated)
        posterior = np.exp(logsumexp(joint, axis=0) - total)
        top = int(np.where(self.allowed, posterior, 0.0).argmax())
        return posterior, float(np.exp(undated - total)), signals[int(joint[:, top].argmax())]

    def others(self, key: Key, timber: int):
        """The key of what the other timbers of a placement teach about the local signal.

        Each of their rings keeps the year that it has in this placement. Without the timber, a ring
        could seem missing or false that the timber shows to be right.
        """
        rest = _without(key, timber)
        self.state(rest)
        here = [self._placed[key[: n + 1]] for n, (other, _) in enumerate(key) if other != timber]
        without = [self._placed[rest[: n + 1]] for n in range(len(rest))]
        if all(a[0] == b[0] and np.array_equal(a[2], b[2]) for a, b in zip(here, without, strict=True)):
            return rest
        if (key, timber) not in self._states:
            _, mean, covariance = self.state(())
            for (other, _), (species, load, path) in zip(rest, here, strict=True):
                mean, covariance = _learn(mean, covariance, species, load, self.timbers[other].signal, path)
            self._states[key, timber] = np.nan, mean, covariance
        return key, timber


def _apart(axis: _Prepared, moving: _Prepared, response: np.ndarray, reach: int) -> np.ndarray:
    """Log evidence for the years from the last ring of ``axis`` to that of ``moving``, per response.

    ``axis`` serves as the calendar, so an error in either count looks like one of ``moving``. Its
    rings after the last ring of ``moving`` can hold errors too, and nothing shows them. They make
    the result less certain. Without gaps, ``moving`` ends no later than ``axis``: for the other
    dates, the two change their roles. A calendar with gaps consists of its longest part without one.
    """
    start, stop = max(pairwise([0, *sorted(axis.gaps), len(axis.signal)]), key=lambda part: part[1] - part[0])
    part, rings = axis.signal[start:stop], stop - start
    known, before = np.isfinite(part), np.zeros(len(moving.signal))
    after = before if moving.gaps else before[:0]
    detail = log_evidence(
        moving.signal,
        np.concatenate([before, np.where(known, part, 0.0), after])[None],
        np.concatenate([before, known, after])[None],
        [
            (missed + false, extra + lost)
            for _, lost, false in axis.classes
            for _, missed, extra in moving.classes
        ],
        gaps=moving.gaps,
        response=response,
    )[:, 0, :, len(before) :]
    detail = detail.reshape(len(axis.classes), len(moving.classes), len(response), -1)
    detail = logsumexp(detail + np.log([weight for weight, _, _ in moving.classes])[:, None, None], axis=1)
    if not moving.gaps:
        detail[..., -1] -= np.log(2)  # both roles include the same last year
    top = detail.max()
    total = np.zeros((len(response), 2 * reach + 1))
    for (weight, lost, false), row in zip(axis.classes, np.exp(detail - top), strict=True):
        # Without gaps, only the number of remaining rings counts. A longer table serves many timbers.
        size = len(axis.signal) if axis.gaps else -(-len(axis.signal) // 100) * 100
        left = years_left(size, lost, false, tuple(sorted(axis.gaps.items())))[size - len(axis.signal) :]
        left = left[start:stop, : reach + 1]
        total[:, reach - left.shape[1] + 1 : reach + 1] += weight * (row[:, :rings] @ left)[:, ::-1]
        for years in np.flatnonzero(left[-1]) if moving.gaps else ():
            later = slice(reach + 1 - years, reach + 1 - years + len(after))
            total[:, later] += weight * left[-1, years] * row[:, rings:]
    with np.errstate(divide="ignore"):
        return np.log(total) + top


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
    usable = list(items)
    alone = _Placements(
        list(items.values()), model.group_prior(codes), *model.predict_group(codes, *place), allowed
    )
    # Strong timbers come first, so weak ones are judged with all the help there is.
    witnesses, notes = _witnesses(alone, [timbers[index] for index in usable])
    placements = alone.like([witness.item for witness in witnesses])
    placements._views = {((), rank): witness.view for rank, witness in enumerate(witnesses)}
    plain = [rank for rank, witness in enumerate(witnesses) if witness.item is alone.timbers[witness.lead]]
    placements._pairs = {
        (one, other): alone.compare(witnesses[one].lead, witnesses[other].lead)
        for one, other in combinations(plain, 2)
    }

    visited = placements.search()
    scenarios = placements.scenarios(visited, placements.move_groups(visited))
    results: dict[int, SeriesDating] = {}
    for rank, witness in enumerate(witnesses):
        marginal = placements.marginal(scenarios, rank)
        for member, distances in witness.members.items():
            index = usable[member]
            results[index] = _timber_result(
                placements, marginal, distances, items[index], timbers[index], codes, model, place
            )
            curve, _ = posterior_from(alone.view((), member)[0], allowed)
            curve = np.where(allowed, curve, 0.0)
            results[index].alone = (int(curve.argmax()) + FIRST_YEAR, float(curve.max()))
    for index, problem in problems.items():
        results[index] = _unusable(timbers[index], problem, allowed, place, bank)
    for index, result in results.items():
        result.warnings[:0] = remarks[index]
    building = BuildingDating([results[index] for index in range(len(timbers))], warnings=notes)
    building.matches = _matches(alone, [results[index] for index in usable])
    _add_support(building)
    return building


def _witnesses(alone: _Placements, timbers: list[Timber]) -> tuple[list[_Witness], list[str]]:
    """Make one witness of all timbers that clearly come from one tree. The notes tell the user about them.

    The timber that the references date best leads. The others get their place from the direct
    comparison with it.
    """
    notes, witnesses = [], []
    fits = [float(alone.view((), index)[0][alone.allowed].max()) for index in range(len(timbers))]
    waiting = sorted(range(len(timbers)), key=lambda index: (-fits[index], timbers[index].name))
    while waiting:
        lead = waiting[0]
        tree = [i for i in waiting if i == lead or alone.compare(lead, i).one_tree >= SURELY_ONE_TREE]
        waiting = [index for index in waiting if index not in tree]
        distances = {i: {0: 1.0} if i == lead else alone.compare(lead, i).chance for i in tree}
        witness = _Witness(lead, alone.timbers[lead], distances, alone.view((), lead), fits[lead])
        if len(tree) > 1:
            named = _listed([timbers[index].name for index in sorted(tree)])
            notes.append(f"{named} probably come from one tree. They count as one witness.")
            witness = _best_of_tree(alone, timbers, witness, notes)
        witnesses.append(witness)
    return sorted(witnesses, key=lambda one: (-one.fit, timbers[one.lead].name)), notes


def _best_of_tree(alone: _Placements, timbers: list[Timber], witness: _Witness, notes: list[str]) -> _Witness:
    """Average the leading timber with the others of its tree, if that gives better evidence."""
    lead, items = witness.lead, alone.timbers

    def shared(index: int) -> int:
        chance = witness.members[index]
        agreement = _agreement(items[lead].signal, items[index].signal, max(sorted(chance), key=chance.get))
        return agreement[2] if agreement else 0

    def changed(widths: np.ndarray, count: str, members) -> _Witness:
        item = replace(items[lead], signal=standardize_widths(widths), classes=RING_COUNT[count])
        view = alone.like([item]).view((), 0)
        return _Witness(lead, item, members, view, float(view[0][alone.allowed].max()))

    names = {timbers[i].name: i for i in witness.members if not items[i].gaps and shared(i) >= SHARED_RINGS}
    first = timbers[lead].name
    if items[lead].gaps or len(names) < 2:
        return witness
    combined = combine_radii({name: timbers[i].widths for name, i in names.items()}, first)
    apart = [item.second for item in combined.comparisons if item.status != "agree"]
    if apart:
        notes.append(
            f"The ring counts of {first} and {_listed(apart)} do not clearly agree. "
            f"Look for a missed or a false ring."
        )
        # Another count that somebody checked contradicts this one, so it is not verified.
        checked = any(timbers[names[name]].ring_count != "automatic" for name in apart)
        if checked and timbers[lead].ring_count == "verified":
            witness = changed(timbers[lead].widths, "reviewed", witness.members)
        names = {name: index for name, index in names.items() if name not in apart}
        combined = combine_radii({name: timbers[i].widths for name, i in names.items()}, first)
        if len(names) < 2:
            return witness
    # The timbers with the last ring of the average decide how far its count can be trusted.
    ends = {names[first]: 0} | {names[item.second]: item.offset for item in combined.comparisons}
    latest = [index for index in sorted(ends) if ends[index] == max(ends.values())]
    checked = [timbers[i].ring_count for i in latest if timbers[i].ring_count != "automatic"]
    if "verified" in checked or len(checked) > 1:
        count = "verified"
    else:
        count = "reviewed" if checked or len(latest) > 1 else "automatic"
    members = witness.members
    if lead not in latest:
        # The average ends with the last ring of another timber.
        to_lead = {-years: chance for years, chance in witness.members[latest[0]].items()}
        members = {index: _added(to_lead, chance) for index, chance in members.items()}
        members[latest[0]] = {0: 1.0}
    average = changed(combined.widths, count, members)
    return average if average.fit > witness.fit else witness


def _added(first: dict[int, float], second: dict[int, float]) -> dict[int, float]:
    """Chance of the sum of two distances."""
    total: dict[int, float] = {}
    for one, chance in first.items():
        for other, likely in second.items():
            total[one + other] = total.get(one + other, 0.0) + chance * likely
    return {years: chance for years, chance in total.items() if chance > RARE}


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


def _place_member(witness: np.ndarray, distances: dict[int, float], evidence: np.ndarray) -> np.ndarray:
    """Posterior of a timber from that of its witness.

    ``distances`` are the chances of the years from the last ring of the witness to that of the
    timber. For each year of the witness, the timber's own ``evidence`` chooses between them. It says
    nothing about the year of the witness, because it is already part of that.
    """
    offsets, chance = np.array(list(distances)), np.array(list(distances.values()))
    years = np.arange(len(witness)) + offsets[:, None]
    inside = (years >= 0) & (years < len(witness))
    weight = np.where(inside, np.log(chance)[:, None] + evidence[np.where(inside, years, 0)], -np.inf)
    known = inside.any(axis=0)
    share = np.exp(weight[:, known] - logsumexp(weight[:, known], axis=0)) * min(chance.sum(), 1.0)
    posterior = np.zeros(len(witness))
    np.add.at(posterior, years[:, known][inside[:, known]], (share * witness[known])[inside[:, known]])
    return posterior


def _timber_result(placements, marginal, distances, item, timber, codes, model, place) -> SeriesDating:
    """The result for one timber, whose last ring lies at one of ``distances`` from that of its witness."""
    witness, undatable, others = marginal
    _, mean, covariance = placements.state(others)
    detail = placements.detail(mean, covariance, item)
    evidence = logsumexp(detail.reshape(-1, detail.shape[-1]), axis=0)
    posterior = _place_member(witness, distances, evidence)
    undatable += float(witness.sum() - posterior.sum())
    chosen = tuple(codes[i] for i in item.species)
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
    detail = detail[..., result.outer_ring_year - FIRST_YEAR]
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


def _matches(alone: _Placements, results: list[SeriesDating]) -> list[TimberMatch]:
    """All pairs of timbers whose relative dates are likely. The most certain ones come first.

    Two sources can tell the years between two timbers: the timbers themselves, and their calendar
    dates. The one that is more certain counts.
    """
    matches = []
    for first, second in combinations(range(len(results)), 2):
        pair = alone.compare(first, second)
        sources = [pair.chance, _years_between(results[first].posterior, results[second].posterior)]
        best = max(sources, key=lambda chances: max(chances.values(), default=0.0))
        if not best:
            continue
        offset = max(sorted(best), key=best.get)
        near = range(offset - PLACEMENT_YEARS, offset + PLACEMENT_YEARS + 1)
        placement = max(sum(chances.get(years, 0.0) for years in near) for chances in sources)
        agreement = _agreement(alone.timbers[first].signal, alone.timbers[second].signal, offset)
        if placement >= LIKELY and agreement is not None:
            matches.append(
                TimberMatch(
                    results[first].name,
                    results[second].name,
                    offset,
                    min(best[offset], 1.0),
                    min(placement, 1.0),
                    *agreement,
                    pair.one_tree,
                )
            )
    return sorted(
        matches,
        key=lambda match: (
            match.probability < CONFIDENT,
            match.placement_probability < CONFIDENT,
            -match.probability,
            match.first,
            match.second,
        ),
    )


def _years_between(first: np.ndarray, second: np.ndarray) -> dict[int, float]:
    """Chance of each number of years between two timbers, from their calendar dates."""
    chance = np.correlate(second, first, mode="full")
    return {int(i) - len(first) + 1: float(chance[i]) for i in np.flatnonzero(chance > RARE)}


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
