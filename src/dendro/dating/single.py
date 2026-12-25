"""Date one ring-width series against the reference network."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .alignment import (
    RESPONSE,
    RESPONSE_WEIGHT,
    RING_COUNT,
    Gaps,
    check_gaps,
    log_evidence,
    logsumexp,
    trace_alignment,
)
from .bank import FIRST_YEAR, LAST_YEAR, ReferenceBank, default_bank, distance_km
from .model import NetworkModel, wood_group
from .series import standardize_widths
from .species import species_codes, species_name

ENGINE = "network-1"
CONFIDENT = 0.99
LIKELY = 0.50
PLACEMENT_YEARS = 2
# Prior chance that nothing in the bank can date the sample.
PRIOR_UNDATABLE = 0.5
# Prior chance that the true year lies outside the years the user asked for.
PRIOR_OUTSIDE = 0.02
# Without an earliest year from the user, the search starts here.
USUAL_START = 1400
# Number of species and place combinations that get the full calculation.
DETAILED_TARGETS = 24
ORIENTATIONS = ("pith_to_bark", "bark_to_pith", "auto")
WOOD_GROUPS = ("conifer", "ring-porous", "diffuse-porous")
SHORT_SERIES = 50
FAR_KM = 300.0
POOR_BLOCK = -4.0


@dataclass(frozen=True, slots=True)
class RingCheck:
    """Rings to look at again on the wood. Ring 1 is the oldest measured ring."""

    from_ring: int
    to_ring: int
    kind: str  # "missing", "extra" or "count"
    probability: float
    years: tuple[int, int]
    count: int = 1  # how many rings are probably missing or extra


@dataclass(frozen=True, slots=True)
class ReferenceEvidence:
    """How one reference agrees with the sample at the reported date."""

    reference: str
    name: str
    species: str
    distance_km: float | None
    correlation: float
    t: float
    overlap: int
    first_year: int
    last_year: int
    weight: float
    confirmed: bool


@dataclass(slots=True)
class SeriesDating:
    """Calibrated result for one series. ``status`` states what can be claimed."""

    name: str
    rings: int
    status: str
    outer_ring_year: int | None
    probability: float
    placement_probability: float
    undatable_probability: float
    # Best year outside the searched years, and the chance that the true year is outside.
    outside: tuple[int, float] | None
    year_range: tuple[int, int] | None
    years: np.ndarray
    posterior: np.ndarray
    ring_count: str
    orientation: str
    species: tuple[str, ...]
    location: tuple[float, float] | None
    search: tuple[int, int]
    log_evidence: float
    likely_species: list[tuple[str, float]] = field(default_factory=list)
    ring_years: np.ndarray | None = None
    # The sample's year-to-year signal and the one the references predict, per ring.
    signal: np.ndarray | None = None
    expected: np.ndarray | None = None
    rings_to_check: list[RingCheck] = field(default_factory=list)
    local_support: list[dict] = field(default_factory=list)
    evidence: list[ReferenceEvidence] = field(default_factory=list)
    supported_by: list[str] = field(default_factory=list)
    # Best year and probability without the help of other timbers.
    alone: tuple[int, float] | None = None
    warnings: list[str] = field(default_factory=list)
    bark_edge: bool | None = None
    bank_version: str = ""
    bank_fingerprint: str = ""

    @property
    def alternatives(self) -> list[tuple[int, float]]:
        """Up to five likely positions that differ by more than the placement tolerance."""
        remaining = self.posterior.copy()
        found = []
        while len(found) < 5 and remaining.max() > 1e-4:
            top = int(remaining.argmax())
            found.append((int(self.years[top]), float(self.posterior[top])))
            remaining[max(0, top - PLACEMENT_YEARS) : top + PLACEMENT_YEARS + 1] = 0.0
        return found


def classify(probability: float, placement: float) -> str:
    if probability >= CONFIDENT:
        return "recommended"
    if placement >= CONFIDENT:
        return "placed"
    return "candidate" if placement >= LIKELY else "undated"


def resolve_species(species: str | Sequence[str] | None, bank: ReferenceBank) -> tuple[list[str], np.ndarray]:
    """Turn names, codes, a wood group or nothing into species hypotheses with weights."""
    names = [species] if isinstance(species, str) else list(species or [])
    codes: list[str] = []
    counts = {str(code): int((bank.species == code).sum()) for code in set(bank.species)}
    for name in names or WOOD_GROUPS:
        group = name.strip().lower()
        if group in WOOD_GROUPS:
            codes += sorted(c for c in counts if counts[c] >= 2 and wood_group(c) == group)
        else:
            codes += species_codes(name, counts)
    codes = list(dict.fromkeys(codes))
    weights = np.sqrt([max(counts.get(code, 0), 1) for code in codes])
    return codes, weights / weights.sum()


def resolve_places(location: tuple[float, float] | None, bank: ReferenceBank):
    """The stated place, or a coarse grid over the region when it is unknown."""
    if location is not None:
        latitude, longitude = (float(value) for value in location)
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError(
                "Give the location as latitude and longitude in degrees, for example 43.08, -72.43."
            )
        return [(latitude, longitude)], np.ones(1)
    cells, counts = np.unique(
        np.round(np.c_[bank.latitude / 3, bank.longitude / 4]) * [3, 4], axis=0, return_counts=True
    )
    return [tuple(cell) for cell in cells], counts / counts.sum()


def resolve_search(year_range: tuple[int | None, int | None] | None) -> np.ndarray:
    """The calendar years that the last ring can have. By default they run from 1400 to today."""
    first, last = year_range or (None, None)
    low, high = FIRST_YEAR if first is None else int(first), LAST_YEAR if last is None else int(last)
    if low > high and None not in (first, last):
        raise ValueError("The earliest year must not be after the latest year.")
    calendar = np.arange(FIRST_YEAR, LAST_YEAR + 1)
    allowed = (calendar >= low) & (calendar <= high)
    if not allowed.any():
        raise ValueError(f"The search must include years between {FIRST_YEAR} and {LAST_YEAR}.")
    for given, usual in ((first, calendar >= USUAL_START), (last, calendar <= max(2026, date.today().year))):
        if given is None and (allowed & usual).any():
            allowed &= usual
    return allowed


def drop_empty_ends(widths: np.ndarray, gaps: Gaps | None) -> tuple[np.ndarray, dict, list[str]]:
    """Cut values of 0 off both ends. Returns the widths, the gaps between them and a note for the user.

    Nobody can see a ring without width at the edge of the wood. A 0 there usually fills up a file,
    and as a ring it would move the date.
    """
    widths = np.asarray(widths, dtype=float)
    gaps = check_gaps(gaps, len(widths))
    rings = np.flatnonzero(widths != 0) if widths.ndim == 1 else np.zeros(0, dtype=int)
    if not rings.size or rings[-1] - rings[0] + 1 == len(widths):
        return widths, gaps, []
    first, stop = int(rings[0]), int(rings[-1]) + 1
    note = "The series starts or ends with a width of 0. Such values were left out, because they cannot be rings."
    kept = {ring - first: lost for ring, lost in gaps.items() if first < ring < stop}
    return widths[first:stop], kept, [note]


def count_evidence(signal, mean, explained, classes, gaps=None) -> np.ndarray:
    """Evidence per ring-count class, target, response and year, with the class and response priors."""
    detail = log_evidence(
        signal, mean, explained, [(missed, extra) for _, missed, extra in classes], gaps=gaps
    )
    weights = np.log([weight for weight, _, _ in classes])
    return detail + weights[:, None, None, None] + np.log(RESPONSE_WEIGHT)[None, None, :, None]


def search_evidence(signal, prediction, weights, classes, gaps=None):
    """Evidence for many species and places. Unlikely ones get a cheaper estimate.

    Returns the detailed evidence of the kept targets, their positions, and the
    evidence per year summed over all targets.
    """
    kept = np.arange(len(weights))
    others = np.full((1, prediction.mean.shape[1]), -np.inf)
    if len(weights) > 2 * DETAILED_TARGETS:
        _, missed, extra = classes[-1]
        rates, typical = [(missed, extra)], np.array([0.6])
        quick = log_evidence(
            signal, prediction.mean, prediction.explained, rates, gaps=gaps, response=typical
        )[0, :, 0]
        quick = quick + np.log(weights)[:, None]
        order = np.argsort(-quick.max(axis=1), kind="stable")
        kept, others = np.sort(order[:DETAILED_TARGETS]), quick[order[DETAILED_TARGETS:]]
    detail = count_evidence(signal, prediction.mean[kept], prediction.explained[kept], classes, gaps)
    detail += np.log(weights[kept])[None, :, None, None]
    total = np.logaddexp(logsumexp(detail.reshape(-1, detail.shape[-1]), axis=0), logsumexp(others, axis=0))
    return detail, kept, total


def with_outside(prior: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Reserve a little of a log prior for the years that were not searched.

    A sample that clearly belongs outside must not be forced into the search.
    """
    outside = np.count_nonzero(~allowed)
    if not outside:
        return prior
    return np.where(allowed, prior + np.log1p(-PRIOR_OUTSIDE), np.log(PRIOR_OUTSIDE / outside))


def posterior_from(evidence: np.ndarray, allowed: np.ndarray):
    """Posterior over all calendar years, and the chance that nothing matches.

    ``evidence`` can have several rows that are equally likely beforehand.
    """
    prior = with_outside(np.full(len(allowed), -np.log(np.count_nonzero(allowed))), allowed)
    joint = evidence + prior + np.log1p(-PRIOR_UNDATABLE) - np.log(np.size(evidence) / len(allowed))
    total = np.logaddexp(logsumexp(joint), np.log(PRIOR_UNDATABLE))
    return np.exp(joint - total), float(np.exp(np.log(PRIOR_UNDATABLE) - total))


def date_series(
    widths: np.ndarray,
    *,
    bank: ReferenceBank | None = None,
    model: NetworkModel | None = None,
    species: str | Sequence[str] | None = None,
    location: tuple[float, float] | None = None,
    year_range: tuple[int | None, int | None] | None = None,
    ring_count: str = "reviewed",
    orientation: str = "pith_to_bark",
    gaps: Gaps | None = None,
    bark_edge: bool | None = None,
    name: str = "sample",
) -> SeriesDating:
    """Estimate the calendar year of the outermost measured ring.

    ``ring_count`` states how far the count can be trusted: ``"verified"`` when
    two radii of the sample agree or an expert has crossdated them,
    ``"reviewed"`` after one careful measurement, ``"automatic"`` for detector
    output that nobody has checked. ``gaps`` maps a ring position to the least
    and most rings that may be lost just before it.
    """
    if ring_count not in RING_COUNT:
        raise ValueError(f"ring_count must be one of {', '.join(RING_COUNT)}.")
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation must be one of {', '.join(ORIENTATIONS)}.")
    model = model or NetworkModel(bank or default_bank())
    bank = model.bank
    widths, gaps, notes = drop_empty_ends(widths, gaps)
    codes, code_weight = resolve_species(species, bank)
    places, place_weight = resolve_places(location, bank)
    allowed = resolve_search(year_range)
    targets = [(code, lat, lon) for code in codes for lat, lon in places]
    target_weight = np.outer(code_weight, place_weight).ravel()
    prediction = model.predict(targets, neighbors=60 if len(targets) == 1 else 150)
    classes = RING_COUNT[ring_count]

    directions = ("pith_to_bark", "bark_to_pith") if orientation == "auto" else (orientation,)
    runs = {}
    for direction in directions:
        forwards = direction == "pith_to_bark"
        signal = standardize_widths(widths if forwards else widths[::-1])
        turned = gaps if forwards else {len(widths) - ring: lost for ring, lost in gaps.items()}
        runs[direction] = (
            signal,
            turned,
            *search_evidence(signal, prediction, target_weight, classes, turned),
        )
    joint, undatable = posterior_from(np.stack([run[4] for run in runs.values()]), allowed)
    chosen = directions[int(np.where(allowed, joint, 0.0).max(axis=1).argmax())]
    signal, turned, detail, kept, total = runs[chosen]
    posterior = joint[directions.index(chosen)]
    result = summarize(
        name=name,
        rings=len(widths),
        posterior=posterior,
        undatable=undatable,
        allowed=allowed,
        ring_count=ring_count,
        orientation=chosen,
        species=tuple(codes),
        location=location,
        log_evidence=float(total.max()),
        bark_edge=bark_edge,
        bank=bank,
    )
    result.warnings += notes
    add_warnings(result, bank)
    if orientation == "auto" and chosen == "bark_to_pith" and result.status != "undated":
        result.warnings.append("The series fits when read from bark to pith. Check the order of the rings.")
    if result.outer_ring_year is None:
        return result
    last = result.outer_ring_year - FIRST_YEAR
    at_year = detail[..., last]
    _, best, response = np.unravel_index(int(at_year.argmax()), at_year.shape)
    target = int(kept[best])
    if len(codes) > 1:
        share = np.bincount(kept // len(places), np.exp(at_year - at_year.max()).sum(axis=(0, 2)), len(codes))
        order = np.argsort(-share, kind="stable")[:5]
        result.likely_species = [(codes[i], float(share[i] / share.sum())) for i in order]
    explain_alignment(
        result,
        signal,
        prediction.mean[target],
        prediction.explained[target],
        logsumexp(at_year.reshape(len(classes), -1), axis=1),
        classes,
        float(RESPONSE[response]),
        turned,
    )
    add_evidence(result, model, targets[target], signal)
    return result


def summarize(
    *,
    name,
    rings,
    posterior,
    undatable,
    allowed,
    ring_count,
    orientation,
    species,
    location,
    log_evidence,
    bark_edge,
    bank,
) -> SeriesDating:
    """Build the result and its status from a posterior over all calendar years."""
    calendar = np.arange(FIRST_YEAR, LAST_YEAR + 1)
    elsewhere = np.where(allowed, 0.0, posterior)
    outside = (int(calendar[elsewhere.argmax()]), float(elsewhere.sum())) if elsewhere.any() else None
    posterior = np.where(allowed, posterior, 0.0)
    top = int(posterior.argmax())
    low, high = max(0, top - PLACEMENT_YEARS), top + PLACEMENT_YEARS + 1
    probability, placement = float(posterior[top]), float(posterior[low:high].sum())
    searched = calendar[allowed]
    return SeriesDating(
        name=name,
        rings=rings,
        status=classify(probability, placement),
        outer_ring_year=int(calendar[top]) if placement >= 0.02 else None,
        probability=min(probability, 1.0),
        placement_probability=min(placement, 1.0),
        undatable_probability=undatable,
        outside=outside,
        year_range=_credible_range(posterior, calendar),
        years=calendar,
        posterior=posterior,
        ring_count=ring_count,
        orientation=orientation,
        species=species,
        location=location,
        search=(int(searched[0]), int(searched[-1])),
        log_evidence=log_evidence,
        bark_edge=bark_edge,
        bank_version=bank.version,
        bank_fingerprint=bank.fingerprint,
    )


def add_warnings(result: SeriesDating, bank: ReferenceBank) -> None:
    """Add what a person should know about the sample and the references."""
    if result.outside is not None and result.outside[1] >= LIKELY:
        result.warnings.append(
            f"The rings fit {result.outside[0]} much better than any year between {result.search[0]} and "
            f"{result.search[1]}. Widen the search."
        )
    if result.rings < SHORT_SERIES:
        result.warnings.append(
            f"The sample has only {result.rings} rings. Most samples this short cannot be dated alone."
        )
    known = set(bank.species)
    for code in result.species if len(result.species) <= 3 else ():
        if code not in known:
            result.warnings.append(
                f"The bank has no reference for {species_name(code)} ({code}). "
                f"The search uses related {wood_group(code)} species."
            )
    if result.location is not None:
        groups = {wood_group(code) for code in result.species}
        same = np.array([wood_group(code) in groups for code in bank.species])
        if same.any():
            nearest = float(distance_km(bank.latitude[same], bank.longitude[same], *result.location).min())
            if nearest > FAR_KM:
                result.warnings.append(
                    f"The nearest suitable reference is {nearest:.0f} km away. Expect weak evidence."
                )


def _credible_range(
    posterior: np.ndarray, calendar: np.ndarray, share: float = 0.95
) -> tuple[int, int] | None:
    """Shortest run of years that holds ``share`` of the total probability."""
    if posterior.sum() < share:
        return None
    cumulative = np.concatenate([[0.0], np.cumsum(posterior)])
    ends = np.searchsorted(cumulative, cumulative[:-1] + share - 1e-12)
    valid = ends < len(cumulative)
    starts = np.flatnonzero(valid)
    best = starts[np.argmin(ends[starts] - starts)]
    return int(calendar[best]), int(calendar[ends[best] - 1])


def explain_alignment(result, signal, mean, explained, class_evidence, classes, response, gaps) -> None:
    """Add ring years, likely counting errors and support along the sample."""
    last = result.outer_ring_year - FIRST_YEAR
    share = np.exp(class_evidence - logsumexp(class_evidence))
    missed, lost, extra = np.zeros((3, len(signal)))
    traces = []
    for weight, (_, miss, dup) in zip(share, classes, strict=True):
        trace = trace_alignment(
            signal, mean, explained, last, response=response, missed=miss, extra=dup, gaps=gaps
        )
        traces.append(trace)
        missed += weight * trace.missed
        lost += weight * trace.lost
        extra += weight * trace.extra
    best = traces[int(share.argmax())]
    result.ring_years = best.years + FIRST_YEAR
    result.signal = signal
    known = (best.years >= 0) & (best.years < len(mean))
    result.expected = np.where(known, mean[np.where(known, best.years, 0)], np.nan)
    result.rings_to_check = _ring_checks(missed, lost, extra, result)
    for start in range(0, len(signal), 20):
        stop = min(start + 20, len(signal))
        if stop - start < 8 and result.local_support:
            break
        result.local_support.append(
            {
                "from_ring": start + 1,
                "to_ring": stop,
                "first_year": int(result.ring_years[start]),
                "support": round(float(best.support[start:stop].sum()), 2),
            }
        )
    if result.status in ("recommended", "placed"):
        for block in result.local_support:
            if block["support"] < POOR_BLOCK:
                result.warnings.append(
                    f"Rings {block['from_ring']}–{block['to_ring']} fit badly at this date. Check their boundaries."
                )
        last_measured = int(np.flatnonzero(np.isfinite(signal))[-1])
        if last_measured < len(signal) - 1:
            result.warnings.append(
                f"Ring {last_measured + 1} is the last one with a width. It grew in "
                f"{result.ring_years[last_measured]}. No reference can check the count of the rings after it."
            )


def _ring_checks(missed, lost, extra, result: SeriesDating) -> list[RingCheck]:
    """Group error probabilities into short zones that a person can look at."""
    checks = []
    final = len(missed) - 1
    for kind, chance, number in (("missing", missed, lost), ("extra", extra, extra)):
        remaining = chance.copy()
        for _ in range(5):
            window = np.convolve(remaining, np.ones(15), mode="same") if len(remaining) >= 15 else remaining
            centre = int(window.argmax())
            low, high = max(0, centre - 12), min(len(chance), centre + 13)
            mass = float(remaining[low:high].sum())
            if mass < 0.3:
                break
            cumulative = np.cumsum(remaining[low:high]) / mass
            # A missing ring lies between two measured ones, so name both of them.
            first = max(low + int(np.searchsorted(cumulative, 0.05)) - (kind == "missing"), 0)
            last = min(low + int(np.searchsorted(cumulative, 0.95)), final)
            count = max(1, round(float(number[low:high].sum()) / max(mass, 1.0)))
            years = (int(result.ring_years[first]), int(result.ring_years[last]))
            checks.append(RingCheck(first + 1, last + 1, kind, min(mass, 1.0), years, count))
            remaining[low:high] = 0.0
    if result.status == "placed":
        tail = max(0, final - 19)
        doubt = 1 - result.probability / max(result.placement_probability, 1e-9)
        years = (int(result.ring_years[tail]), int(result.ring_years[-1]))
        checks.append(RingCheck(tail + 1, final + 1, "count", doubt, years))
    return checks


def add_evidence(result: SeriesDating, model: NetworkModel, target, signal) -> None:
    """List the references behind a date, and warn if nothing confirms their own dates."""
    if result.status == "undated":
        return
    result.evidence = reference_evidence(model, target, signal, result.ring_years, result.location)
    total = sum(item.weight for item in result.evidence)
    doubtful = sum(item.weight for item in result.evidence if not item.confirmed)
    if result.status in ("recommended", "placed") and doubtful > 0.5 * total:
        result.warnings.append(
            "Most of the evidence comes from references whose own dates no other site confirms."
        )


def reference_evidence(
    model, target, signal, ring_years, location, limit: int = 12
) -> list[ReferenceEvidence]:
    """Compare the dated sample with the references that carried the most weight."""
    bank = model.bank
    position = ring_years - FIRST_YEAR
    usable = np.isfinite(signal) & (position >= 0) & (position < bank.index.shape[1])
    # A year can hold two rings when one of them is a likely false ring.
    _, unique = np.unique(position[usable], return_index=True)
    rings = np.flatnonzero(usable)[unique]
    share = model.influence(target, position[rings])
    rows = []
    for site_row in np.argsort(-share, kind="stable")[: 3 * limit]:
        site = bank.sites[site_row]
        both = bank.present[site_row, position[rings]]
        count = int(both.sum())
        if share[site_row] <= 0 or count < 20:
            continue
        a, b = signal[rings][both], bank.index[site_row, position[rings]][both].astype(float)
        if a.std() == 0 or b.std() == 0:
            continue
        r = float(np.clip(np.corrcoef(a, b)[0, 1], -0.9999, 0.9999))
        km = None if location is None else float(distance_km(site.latitude, site.longitude, *location))
        rows.append(
            ReferenceEvidence(
                site.site_id,
                site.name,
                site.species,
                km,
                r,
                float(r * np.sqrt((count - 2) / (1 - r * r))),
                count,
                site.first_year,
                site.last_year,
                float(share[site_row]),
                site.confirmed,
            )
        )
    return rows[:limit]
