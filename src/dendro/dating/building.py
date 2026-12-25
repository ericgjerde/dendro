"""Date several timbers of one building together.

Timbers of one house usually grew near each other and were felled within a few
years. Once one timber has a date, its rings sharpen the predicted signal of the
place, and that helps to date the next one. A short timber that is undatable on
its own can often be dated this way.

The search places timbers one after another and keeps the best partial solutions
(a beam search). Each timber may also stay unplaced, so a stray board does not
force a wrong solution on the others. A group that matches well within itself
may also come from a place that the references do not describe. It then gets
relative dates only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .alignment import RESPONSE, RING_COUNT, Gaps, best_path, check_gaps, logsumexp
from .bank import FIRST_YEAR, ReferenceBank, default_bank
from .model import NetworkModel
from .series import standardize_widths
from .single import (
    PRIOR_UNDATABLE,
    SeriesDating,
    add_evidence,
    add_warnings,
    count_evidence,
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
BEAM = 24
SEEDS = 12
# Placements this far below the best one (in log units) are not extended.
HOPELESS = 12.0
BRANCHES = 3
GROUPS = 4
MARGINAL = 16
MAX_SPECIES = 6
# A dated partner counts as support from this t value. Chance reaches it about once in 100.
SUPPORT_T = 2.5
# Two cores of one tree correlate this well in 1 of 7 cases, two trees of one site in 1 of 400.
SAME_TREE_R = 0.80
SAME_TREE_RINGS = 50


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


Key = tuple[tuple[int, int], ...]  # (timber, position of its last ring), sorted


class _Placements:
    """Evidence for partial placements. Each one is computed once."""

    def __init__(self, timbers: list[_Prepared], prior, mean, covariance, allowed):
        self.timbers = timbers
        self.prior = prior  # covariance between species where no reference exists
        self.allowed = allowed
        self._states = {(): (0.0, mean, covariance)}
        self._views: dict[tuple[Key, int], tuple] = {}
        self._paths: dict[Key, np.ndarray] = {}  # ring years of the last timber of each placement

    def view(self, key: Key, timber: int):
        """Evidence per year for one more timber, given the timbers already placed."""
        if (key, timber) not in self._views:
            _, mean, covariance = self.state(key)
            detail = self.detail(mean, covariance, timber)
            flat = detail.reshape(-1, detail.shape[-1])
            total = logsumexp(flat, axis=0)
            share = np.exp(detail - total)
            response = np.einsum("chry,r->y", share, RESPONSE**2)
            self._views[key, timber] = total, flat.argmax(axis=0).astype(np.uint16), response
        return self._views[key, timber]

    def detail(self, mean, covariance, timber: int) -> np.ndarray:
        """Evidence per ring-count class, species, response and year."""
        item = self.timbers[timber]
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
        learned = _learn(
            mean, covariance, position, np.sqrt(response[last] * SHARED_STAND), item.signal, path
        )
        self._states[key] = (score, *learned)
        self._paths[key] = path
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

    def shift_groups(self, visited: dict[Key, float]) -> dict[Key, float]:
        """Try the best groups at every calendar position, and at none.

        Timbers can match each other well and the references badly. The search
        then sees only a few of the possible dates. This adds the best of the
        others. For each group it returns the log odds of the dates that were
        not visited, or of no date at all, against the date of the group.
        """
        count, stay = len(self.timbers), np.log(PRIOR_UNDATABLE)
        nowhere_prior = np.log(np.count_nonzero(self.allowed)) + np.log(PRIOR_FOREIGN / (1 - PRIOR_FOREIGN))
        seen, left_open = set(), {}
        for key in sorted(visited, key=lambda key: (-visited[key], key)):
            relative = tuple((timber, last - key[0][1]) for timber, last in key)
            if len(key) < 2 or relative in seen:
                continue
            seen.add(relative)
            shifts, evidence, nowhere = self._group_evidence(key)
            here = float(evidence[shifts == 0][0])
            unseen = np.ones(len(shifts), dtype=bool)
            for choice in np.argsort(-evidence, kind="stable")[:SEEDS]:
                moved = tuple((timber, last + int(shifts[choice])) for timber, last in key)
                visited[moved] = self.state(moved)[0] + (count - len(key)) * stay
            for choice, shift in enumerate(shifts):
                unseen[choice] = tuple((timber, last + int(shift)) for timber, last in key) not in visited
            left_open[key] = float(logsumexp(np.append(evidence[unseen], nowhere + nowhere_prior))) - here
            if len(seen) == GROUPS:
                break
        return left_open

    def _group_evidence(self, key: Key):
        """Agreement of a group with the references for every shift that stays inside the search.

        The group moves as a whole, with the missing and extra rings that its
        placement assumes. The last value is for a place without references.
        """
        _, mean, covariance = self._states[()]
        years = mean.shape[1]
        lasts = np.array([last for _, last in key])
        searched = np.flatnonzero(self.allowed)
        shifts = np.arange(searched[0] - lasts.min(), searched[-1] - lasts.max() + 1)
        information: dict[int, dict[int, list[float]]] = {}
        for index, (timber, last) in enumerate(key):
            item = self.timbers[timber]
            _, best, response = self.view(key[:index], timber)
            species = np.unravel_index(
                int(best[last]), (len(item.classes), len(item.species), len(RESPONSE))
            )[1]
            load = np.sqrt(response[last] * SHARED_STAND)
            path = self._paths[key[: index + 1]]
            for ring in np.flatnonzero(np.isfinite(item.signal)):
                slot = information.setdefault(int(path[ring]), {})
                total = slot.setdefault(int(item.species[species]), [0.0, 0.0])
                total[0] += load**2 / (1 - load**2)
                total[1] += load * item.signal[ring] / (1 - load**2)
        evidence, nowhere = np.zeros(len(shifts)), 0.0
        for year, slot in information.items():
            species = np.array(sorted(slot))
            precision = np.array([slot[s][0] for s in species])
            observed = np.array([slot[s][1] for s in species]) / precision
            target = year + shifts
            inside = (target >= 0) & (target < years)
            spread = np.moveaxis(covariance[np.ix_(species, species)], 2, 0) + np.diag(1 / precision)
            residual = observed - mean[species].T
            fit = -0.5 * (
                np.einsum("ti,ti->t", residual, np.linalg.solve(spread, residual[..., None])[..., 0])
                + np.linalg.slogdet(spread)[1]
            )
            blank = np.diag(1 / precision) + self.prior[np.ix_(species, species)]
            outside = -0.5 * (observed @ np.linalg.solve(blank, observed) + np.linalg.slogdet(blank)[1])
            evidence += np.where(inside, fit[np.clip(target, 0, years - 1)], outside)
            nowhere += float(outside)
        return shifts, evidence, nowhere

    def marginal(self, visited: dict[Key, float], left_open: dict[Key, float], timber: int):
        """Posterior over all calendar years for one timber, over all placements of the others."""
        others: dict[Key, float] = {}
        for key, weight in visited.items():
            rest = tuple(place for place in key if place[0] != timber)
            others[rest] = max(others.get(rest, -np.inf), weight)
        ranked = sorted(others, key=lambda key: (-others[key], key))[:MARGINAL]
        stay = np.log(PRIOR_UNDATABLE)

        def curve(rest: Key) -> tuple[float, np.ndarray]:
            weight = self.state(rest)[0] + (len(self.timbers) - 1 - len(rest)) * stay
            prior = with_outside(self.year_prior(rest), self.allowed) + np.log1p(-PRIOR_UNDATABLE)
            return weight, weight + self.view(rest, timber)[0] + prior

        weights, curves = zip(*(curve(rest) for rest in ranked), strict=True)
        joint = np.array(curves)
        # No date: this timber matches nothing, or its group has another date or none.
        no_date = [weight + stay for weight in weights]
        for key, odds in left_open.items():
            last = dict(key).get(timber)
            if last is not None:
                rest = tuple(place for place in key if place[0] != timber)
                no_date.append(float(curve(rest)[1][last]) + odds)
        undated = float(logsumexp(np.array(no_date)))
        total = np.logaddexp(float(logsumexp(joint)), undated)
        posterior = np.exp(logsumexp(joint, axis=0) - total)
        top = int(np.where(self.allowed, posterior, 0.0).argmax())
        return posterior, float(np.exp(undated - total)), ranked[int(joint[:, top].argmax())]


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
    names = [timber.name for timber in timbers]
    if len(set(names)) != len(names):
        raise ValueError("Every timber needs its own name.")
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
    usable = list(signals)
    prepared = []
    for index in usable:
        chosen, weights = choices[index]
        prepared.append(
            _Prepared(
                signals[index],
                check_gaps(timbers[index].gaps, len(signals[index])),
                RING_COUNT[timbers[index].ring_count],
                np.array([codes.index(code) for code in chosen]),
                weights,
            )
        )

    # Strong timbers come first, so weak ones are judged with all the help there is.
    mean, covariance = model.predict_group(codes, *place)
    prior = model.group_prior(codes)
    alone = _Placements(prepared, prior, mean, covariance, allowed)
    strength = [float(alone.view((), i)[0][allowed].max()) for i in range(len(prepared))]
    order = sorted(range(len(prepared)), key=lambda i: (-strength[i], names[usable[i]]))
    placements = _Placements([prepared[i] for i in order], prior, mean, covariance, allowed)
    placements._views = {((), order.index(i)): view for ((), i), view in alone._views.items()}

    visited = placements.search()
    left_open = placements.shift_groups(visited)
    results: dict[int, SeriesDating] = {}
    for rank, position in enumerate(order):
        index = usable[position]
        results[index] = _timber_result(
            placements, visited, left_open, rank, timbers[index], codes, model, place
        )
    for index, problem in problems.items():
        results[index] = _unusable(timbers[index], problem, allowed, place, bank)
    building = BuildingDating([results[index] for index in range(len(timbers))])
    building.matches = _matches(
        placements, visited, left_open, [names[usable[position]] for position in order]
    )
    _add_support(building)
    _add_same_trees(building)
    return building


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


def _timber_result(placements, visited, left_open, rank, timber, codes, model, place) -> SeriesDating:
    posterior, undatable, others = placements.marginal(visited, left_open, rank)
    item = placements.timbers[rank]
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
    curve, _ = posterior_from(placements.view((), rank)[0], placements.allowed)
    curve = np.where(placements.allowed, curve, 0.0)
    result.alone = (int(curve.argmax()) + FIRST_YEAR, float(curve.max()))
    if result.outer_ring_year is None:
        return result
    last = result.outer_ring_year - FIRST_YEAR
    _, mean, covariance = placements.state(others)
    detail = placements.detail(mean, covariance, rank)[..., last]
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


def _matches(placements, visited, left_open, names) -> list[TimberMatch]:
    """Relative dates between timbers. They hold even when the calendar date is open."""
    # A group keeps its relative dates at every calendar position and at none.
    keys = [*visited, *left_open]
    weights = np.array([*visited.values(), *(visited[key] + odds for key, odds in left_open.items())])
    weights = np.exp(weights - float(logsumexp(weights)))
    offsets: dict[tuple[int, int], dict[int, float]] = {}
    for key, weight in zip(keys, weights, strict=True):
        for index, (first, last) in enumerate(key):
            for second, other in key[index + 1 :]:
                pair = offsets.setdefault((first, second), {})
                pair[other - last] = pair.get(other - last, 0.0) + float(weight)
    matches = []
    for first, second in combinations(range(len(placements.timbers)), 2):
        pair = offsets.get((first, second), {})
        # Wood from elsewhere can match each other and no reference, so compare such pairs directly.
        unsure = 1 - sum(pair.values())
        if unsure > 0.01:
            for offset, probability in _compare_directly(placements, first, second).items():
                pair[offset] = pair.get(offset, 0.0) + unsure * probability
        offset = max(sorted(pair), key=pair.get, default=0)
        if pair.get(offset, 0.0) < 0.5:
            continue
        agreement = _agreement(placements.timbers[first].signal, placements.timbers[second].signal, offset)
        if agreement is not None:
            matches.append(
                TimberMatch(names[first], names[second], offset, min(pair[offset], 1.0), *agreement)
            )
    return sorted(matches, key=lambda match: (-match.probability, match.first, match.second))


def _compare_directly(placements, first: int, second: int) -> dict[int, float]:
    """Chance of each offset between two timbers, without any reference."""
    a, b = placements.timbers[first], placements.timbers[second]
    years = len(a.signal) + 2 * len(b.signal)
    mean = np.zeros((len(placements.prior), years))
    covariance = np.repeat(placements.prior[:, :, None], years, axis=2)
    pair = _Placements([a, b], placements.prior, mean, covariance, np.ones(years, dtype=bool))
    last = len(a.signal) + len(b.signal) - 1
    key = ((0, last),)
    evidence = pair.view(key, 1)[0] + pair.year_prior(key) + np.log1p(-PRIOR_UNDATABLE)
    chance = np.exp(evidence - np.logaddexp(float(logsumexp(evidence)), np.log(PRIOR_UNDATABLE)))
    return {int(position) - last: float(chance[position]) for position in np.flatnonzero(chance > 0.01)}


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
    placed = {timber.name for timber in building.timbers if timber.status in ("recommended", "placed")}
    for timber in building.timbers:
        partners = [
            match.second if match.first == timber.name else match.first
            for match in building.matches
            if timber.name in (match.first, match.second) and match.t >= SUPPORT_T
        ]
        timber.supported_by = [name for name in partners if name in placed]


def _add_same_trees(building: BuildingDating) -> None:
    """Name timbers that may come from one tree. They are not independent evidence."""
    for match in building.matches:
        if match.correlation >= SAME_TREE_R and match.overlap >= SAME_TREE_RINGS:
            building.warnings.append(
                f"{match.first} and {match.second} match so closely (r = {match.correlation:.2f}) that they may "
                f"come from one tree. In that case they support the date only once."
            )
