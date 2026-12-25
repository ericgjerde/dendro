"""Names of tree species, so that nobody has to know the codes of the archive."""

from __future__ import annotations

from collections.abc import Collection
from difflib import get_close_matches

from ..reference.metadata import SPECIES_CODES

# The name in the NOAA archive comes first. Other names in use follow.
NAMES = {
    "ABBA": ("balsam fir", "fir"),
    "ACRU": ("red maple", "soft maple"),
    "ACSA": ("silver maple",),
    "ACSH": ("sugar maple", "hard maple", "rock maple"),
    "BEAL": ("yellow birch",),
    "BELE": ("sweet birch", "black birch"),
    "BEPA": ("paper birch", "white birch"),
    "CADN": ("American chestnut", "chestnut"),  # CADE is incense cedar
    "CHTH": ("Atlantic white cedar",),
    "CYGL": ("pignut hickory",),
    "CYOV": ("shagbark hickory",),
    "FAGR": ("American beech", "beech"),
    "FRAM": ("white ash",),
    "FRNI": ("black ash",),
    "JGNI": ("black walnut", "walnut"),
    "JUVI": ("eastern red cedar", "red cedar"),
    "LADE": ("European larch",),
    "LAGM": ("Dahurian larch",),
    "LALA": ("tamarack", "larch", "hackmatack"),
    "LITU": ("tuliptree", "tulip poplar", "yellow poplar"),
    "MEGL": ("dawn redwood",),
    "PCAB": ("Norway spruce",),
    "PCGL": ("white spruce",),
    "PCMA": ("black spruce",),
    "PCRU": ("red spruce",),
    "PIBN": ("jack pine",),
    "PIEC": ("shortleaf pine",),
    "PIPA": ("longleaf pine",),
    "PIPU": ("Table Mountain pine",),
    "PIRE": ("red pine", "Norway pine"),
    "PIRI": ("pitch pine",),
    "PISP": ("pine of unknown species",),
    "PIST": ("eastern white pine", "white pine"),
    "PITA": ("loblolly pine",),
    "PIVI": ("Virginia pine",),
    "PLOC": ("American sycamore", "sycamore", "buttonwood"),
    "PPBA": ("balsam poplar",),
    "PPGR": ("bigtooth aspen", "aspen"),
    "QUAL": ("white oak",),
    "QULY": ("overcup oak",),
    "QUMA": ("bur oak", "burr oak"),
    "QUPA": ("pin oak",),
    "QUPR": ("chestnut oak",),
    "QURU": ("red oak", "northern red oak"),
    "QUSP": ("oak of unknown species",),
    "QUST": ("post oak",),
    "QUVE": ("black oak",),
    "TADI": ("baldcypress", "bald cypress"),
    "THOC": ("northern white cedar", "arborvitae"),
    "TSCA": ("eastern hemlock", "hemlock"),
    "TSCR": ("Carolina hemlock",),
}
# Names that stand for several species.
GROUPS = {
    "ash": ("FRAM", "FRNI"),
    "birch": ("BEAL", "BELE", "BEPA"),
    "hard pine": ("PIEC", "PIPA", "PIPU", "PIRE", "PIRI", "PITA"),
    "hickory": ("CYGL", "CYOV"),
    "maple": ("ACRU", "ACSA", "ACSH"),
    "oak": ("QUAL", "QUMA", "QUPA", "QUPR", "QURU", "QUSP", "QUST", "QUVE"),
    "pine": ("PIBN", "PIEC", "PIPA", "PIPU", "PIRE", "PIRI", "PISP", "PIST", "PITA"),
    "red oak group": ("QUPA", "QURU", "QUVE"),
    "spruce": ("PCGL", "PCMA", "PCRU"),
    "white cedar": ("CHTH", "THOC"),
    "white oak group": ("QUAL", "QUMA", "QUPR", "QUST"),
}


def _key(name: str) -> str:
    return " ".join(name.lower().replace("-", " ").split())


_CODES = {_key(name): (code,) for code, names in NAMES.items() for name in names} | GROUPS


def species_codes(name: str, referenced: Collection[str] = ()) -> tuple[str, ...]:
    """Codes for a code, a name or a group of species.

    A group is reduced to the species in ``referenced``. A single species may
    have no references of its own; related species then stand in for it.
    """
    code = name.strip().upper()
    if code in SPECIES_CODES or code in referenced:
        return (code,)
    codes = _CODES.get(_key(name))
    if codes is None:
        close = get_close_matches(_key(name), _CODES, n=1)
        hint = f" Did you mean {close[0]}?" if close else ""
        raise ValueError(
            f"Unknown species {name.strip()!r}.{hint} Use a name such as hemlock or red oak, a code such as TSCA, "
            "or conifer, ring-porous or diffuse-porous."
        )
    return tuple(code for code in codes if code in referenced) or codes


def species_name(code: str) -> str:
    """The English name, or the code itself when no name is known."""
    return NAMES.get(code, (code,))[0]
