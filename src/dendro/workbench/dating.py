"""Adapter between the workbench and the dating engine in ``dendro.dating``.

The engine counts the rings of the common series of a sample. The pages and the
report count the rings of a path. Every ring number leaves this module in the
numbers of a path, together with the name of that path.
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from typing import Any

from ..dating import (
    NetworkModel,
    ReferenceBank,
    SeriesDating,
    Timber,
    date_building,
    date_series,
    default_bank,
)
from ..dating.bank import DEFAULT_BANK
from ..dating.report import building_to_dict, next_step, to_dict
from ..dating.report import percent as engine_percent
from ..dating.single import LIKELY, resolve_species
from ..dating.species import GROUPS, NAMES, species_name
from .compare import Combination
from .errors import NoReferences, WorkbenchError, sentence

WOOD_TYPES = {
    "conifer": "Softwood: hemlock, pine, spruce, fir or cedar",
    "ring-porous": "Hardwood with rows of large pores: oak, chestnut, ash or hickory",
    "diffuse-porous": "Hardwood with small, even pores: maple, birch or beech",
}
_POOR_FIT = re.compile(r"Rings (\d+)–(\d+) fit badly at this date\. Check their boundaries\.")
_LAST_WIDTH = re.compile(r"Ring (\d+) is the last one with a width\.(.*)")


@dataclass(frozen=True, slots=True)
class DatingRequest:
    """One sample and what the user knows about it."""

    name: str
    rings: Combination
    species: str | None  # A NOAA code, a key of GROUPS or of WOOD_TYPES, or None when it is not known.
    ring_count: str  # "verified", "reviewed" or "automatic".
    bark_edge: bool

    @property
    def timber(self) -> Timber:
        return Timber(
            self.name,
            self.rings.widths,
            species=self.species,
            ring_count=self.ring_count,
            bark_edge=self.bark_edge,
        )


class DatingEngine:
    """The references and their model. They load once, at the first use, and stay in memory."""

    def __init__(self, bank_file: Path | None = None):
        self.bank_file = bank_file  # None is the bank that comes with the program.
        self._lock = threading.Lock()
        self._model: NetworkModel | None = None

    @property
    def model(self) -> NetworkModel:
        with self._lock:
            if self._model is None:
                self._model = self._load()
            return self._model

    def _load(self) -> NetworkModel:
        if (
            self.bank_file is None
            and not (resources.files("dendro.dating") / "data" / DEFAULT_BANK).is_file()
        ):
            raise NoReferences(
                "This copy of the program comes without reference trees. Start the workbench with --bank "
                "and the file of a reference bank."
            )
        try:
            return NetworkModel(ReferenceBank.load(self.bank_file) if self.bank_file else default_bank())
        except Exception as exc:  # A damaged file can fail in many ways.
            raise NoReferences(
                f"{self.bank_file or 'The built-in reference bank'} is not a readable reference bank."
            ) from exc

    def describe(self) -> dict[str, Any]:
        """What the references cover, and the kinds of wood to choose from.

        ``problem`` says why there are none. ``file`` is None for the bank of the program.
        """
        try:
            bank = self.model.bank
        except NoReferences as exc:
            return {"problem": str(exc), "count": 0, "wood": _wood_choices(None)}
        return {
            "problem": "",
            "file": str(self.bank_file) if self.bank_file else None,
            "version": bank.version,
            "count": len(bank.sites),
            "first_year": min(site.first_year for site in bank.sites),
            "last_year": max(site.last_year for site in bank.sites),
            "wood": _wood_choices(bank),
        }

    def check_wood(self, value: str | None) -> str | None:
        """Accept a kind of wood that has references, or None."""
        if not value:
            return None
        try:
            codes, _ = resolve_species(value, self.model.bank)
        except ValueError as exc:
            raise WorkbenchError(sentence(exc)) from exc
        if not codes:
            raise WorkbenchError(f"There are no references for this kind of wood: {wood_name(value)}.")
        return value

    def date(
        self,
        request: DatingRequest,
        place: tuple[float, float] | None,
        years: tuple[int, int],
        progress: Callable[[str], None] = lambda message: None,
    ) -> dict[str, Any]:
        """Date one sample. The result is the record of the engine with the ring numbers of a path."""
        model = self.model
        progress(f"Comparing {len(request.rings.widths)} rings with {len(model.bank)} reference sites")
        timber = request.timber
        try:
            found = date_series(
                timber.widths,
                model=model,
                species=timber.species,
                location=place,
                year_range=years,
                ring_count=timber.ring_count,
                bark_edge=timber.bark_edge,
                name=timber.name,
            )
        except ValueError as exc:
            raise WorkbenchError(sentence(exc)) from exc
        return _record(found, request.rings)

    def date_together(
        self,
        requests: Sequence[DatingRequest],
        place: tuple[float, float],
        years: tuple[int, int],
        progress: Callable[[str], None] = lambda message: None,
    ) -> dict[str, Any]:
        """Date the timbers of one building with their common signal.

        ``timbers`` holds one result for each request, in the same order.
        ``matches`` holds the years between the last rings of two timbers.
        """
        model = self.model
        progress(
            f"Comparing {len(requests)} timbers with each other and with {len(model.bank)} reference sites"
        )
        try:
            found = date_building(
                [request.timber for request in requests], location=place, year_range=years, model=model
            )
        except ValueError as exc:
            raise WorkbenchError(sentence(exc)) from exc
        timbers = [
            _record(item, request.rings) for item, request in zip(found.timbers, requests, strict=True)
        ]
        return {**building_to_dict(found), "timbers": timbers}


def wood_name(value: str | None) -> str:
    """A kind of wood in words: one species, a group of species or a type of wood."""
    if not value:
        return "Not known"
    if value in WOOD_TYPES:
        return WOOD_TYPES[value]
    name = value if value in GROUPS else species_name(value)
    return (
        f"{name[:1].upper()}{name[1:]}{', any species' if value in GROUPS and 'group' not in value else ''}"
    )


def _wood_choices(bank: ReferenceBank | None) -> list[dict[str, Any]]:
    """What the user can choose, with the number of reference sites. A choice without any is left out.

    Without a bank, every kind of wood is there and the numbers are None.
    """
    sites = Counter(site.species for site in bank.sites) if bank else Counter(NAMES)
    lists = {
        # The archive has codes for wood that nobody identified. The other lists cover them.
        "The species is known": [code for code in sites if "unknown species" not in species_name(code)],
        "One of several species": [
            name for name, codes in GROUPS.items() if sum(code in sites for code in codes) > 1
        ],
        "Only the type of wood is known": list(WOOD_TYPES),
    }

    def count(value: str) -> int | None:
        return sum(sites[code] for code in resolve_species(value, bank)[0]) if bank else None

    groups = []
    for title, values in lists.items():
        choices = [{"value": value, "name": wood_name(value), "count": count(value)} for value in values]
        choices = sorted((item for item in choices if item["count"] != 0), key=lambda item: item["name"])
        if choices:
            groups.append({"title": title, "choices": choices})
    return groups


def _record(found: SeriesDating, rings: Combination) -> dict[str, Any]:
    record = to_dict(found)
    years = record["curve"]["years"] if record["curve"] else []
    record.update(
        summary=page_words(record["summary"]),
        next_step=_next_step(found, rings),
        rings_to_check=[
            {**check, **rings.place(check["from_ring"], check["to_ring"])}
            for check in record["rings_to_check"]
        ],
        local_support=[
            {
                **rings.place(block["from_ring"], block["to_ring"]),
                "years": [years[block["from_ring"] - 1], years[block["to_ring"] - 1]],
                "support": block["support"],
            }
            for block in record["local_support"]
        ],
        warnings=[_warning(text, rings) for text in record["warnings"]],
    )
    del record["felling"]  # ``meaning.py`` says what the outer edge means, with more detail.
    return record


def _next_step(found: SeriesDating, rings: Combination) -> str | None:
    """The advice of the engine. An unchecked ring count comes first: it almost never gives an exact year."""
    outside = found.outside is not None and found.outside[1] >= LIKELY
    unsure = found.ring_count == "automatic" and found.status != "recommended"
    if unsure and not outside and not rings.problem:
        return "Check the marks first, then date again."
    # The advice names rings, so it gets the numbers of the reference path.
    older, last = rings.older_rings, len(rings.reference.series.rings)
    zones = [
        replace(zone, from_ring=max(zone.from_ring - older, 1), to_ring=min(zone.to_ring - older, last))
        for zone in found.rings_to_check
        if zone.to_ring > older and zone.from_ring <= older + last
    ]
    return page_words(next_step(replace(found, rings_to_check=zones)), several=len(rings.used) > 1)


def _warning(text: str, rings: Combination) -> str:
    if zone := _POOR_FIT.fullmatch(text):
        return f"{rings.words(int(zone[1]), int(zone[2]))} fit badly at this date. Check their marks."
    if last := _LAST_WIDTH.fullmatch(text):
        return f"{rings.words(int(last[1]))} is the last one with a width.{last[2]}"
    return page_words(text)


def percent(value: float | None) -> str:
    """A probability in the words of the engine, which never rounds up to certainty."""
    return "not known" if value is None else page_words(engine_percent(value))


def page_words(text: str | None, several: bool = False) -> str | None:
    """Put a sentence of the engine in the words of the pages.

    It says "radius" where they say "path". Its advice does not know when there
    are two paths already, and the pages find out by themselves whether the ring
    count is verified.
    """
    if text is None:
        return None
    text = text.replace(" with a verified ring count", "")
    if several:
        text = text.replace("a second radius", "another path").replace("both radii", "all paths")
    text = text.replace("a second radius", "a second path").replace("both radii", "both paths")
    return re.sub(r"(?<=\d) %", "%", text)
