"""Download the annotated images that ``validate_imaging.py`` measures against.

    python scripts/fetch_imaging_data.py DIR
    python scripts/fetch_imaging_data.py DIR --sources urudendro1,spruce

``docs/validation/imaging-v1/sources.json`` lists the sources, licences, sizes and
checksums. Archives up to about 2 GB are downloaded, checked and unpacked. From the
larger ones only the needed files are read with HTTP range requests, and every file
is checked against the CRC-32 in the archive index. Core images are stored after
4 x 4 averaging, because the originals are far finer than any flatbed scan.

Files that exist already are kept, so a stopped run can continue. The images stay
in DIR; do not commit them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import stat
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .validate_imaging import COUNTED_CORES
else:
    from validate_imaging import COUNTED_CORES

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / "docs/validation/imaging-v1/sources.json").read_text())
AGENT = {"User-Agent": "dendro-client"}
REDUCTION = 4
MIN_TILES = 10  # Spruce cores with fewer tiles are too short to be useful.
MAX_UNPACKED_BYTES = 60 * 10**9


# --------------------------------------------------------------------------- plain downloads


def _record(source: str) -> str:
    return SOURCES[source]["url"].rsplit("/", 1)[1]


def _zenodo(record: str, name: str) -> str:
    return f"https://zenodo.org/api/records/{record}/files/{name.replace(' ', '%20')}/content"


def _digest(path: Path, kind: str) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, kind).hexdigest()


def download(url: str, target: Path, entry: dict) -> Path:
    """Fetch one file and compare its size and checksum with ``entry`` from sources.json."""
    if target.is_file() and target.stat().st_size == entry["bytes"]:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as reply, part.open("wb") as out:
        while block := reply.read(1 << 20):
            out.write(block)
    if part.stat().st_size != entry["bytes"]:
        raise RuntimeError(f"{target.name}: got {part.stat().st_size} bytes, expected {entry['bytes']}")
    for kind in ("md5", "sha256"):
        if kind in entry and _digest(part, kind) != entry[kind]:
            raise RuntimeError(f"{target.name}: {kind} does not match")
    return part.replace(target)


def _inside(folder: Path, name: str) -> Path:
    """Refuse archive names that point outside the destination."""
    root = folder.resolve()
    target = (root / name).resolve()
    if not target.is_relative_to(root):
        raise RuntimeError(f"archive entry leaves the destination: {name}")
    return target


def unpack(archive: Path, folder: Path) -> None:
    """Extract a zip file into a new folder. Links and paths that leave the folder are refused."""
    if folder.is_dir() and any(folder.iterdir()):
        return
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        entries = [
            e for e in source.infolist()
            if not e.filename.startswith("__MACOSX") and not Path(e.filename).name.startswith("._")
        ]
        if sum(e.file_size for e in entries) > MAX_UNPACKED_BYTES:
            raise RuntimeError(f"{archive.name} is larger than expected")
        for entry in entries:
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise RuntimeError(f"archive entry is a link: {entry.filename}")
            _inside(folder, entry.filename)
        for entry in entries:
            source.extract(entry, folder)


# --------------------------------------------------------------------------- single files from large archives


@dataclass
class Entry:
    name: str
    method: int
    crc: int
    packed: int
    size: int
    part: int
    offset: int


class RemoteArchive:
    """Read single files of a zip archive on a server. The archive may be split into parts."""

    def __init__(self, record: str, files: list[dict]):
        self.parts = [(_zenodo(record, f["file"]), f["bytes"]) for f in files]

    def _range(self, url: str, start: int, count: int) -> bytes:
        for attempt in range(6):
            try:
                request = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={start}-{start + count - 1}"})
                with urllib.request.urlopen(request, timeout=120) as reply:
                    data = reply.read() if reply.status == 206 else b""
                if len(data) == count:
                    return data
                problem: Exception = RuntimeError(f"incomplete reply from {url}")
            except OSError as error:  # includes HTTP errors such as 429, too many requests
                problem = error
            time.sleep(3 * 2**attempt)
        raise problem

    def _read(self, part: int, offset: int, count: int) -> bytes:
        while offset >= self.parts[part][1]:
            offset -= self.parts[part][1]
            part += 1
        data = b""
        while count:
            url, size = self.parts[part]
            take = min(count, size - offset)
            data += self._range(url, offset, take)
            count -= take
            part, offset = part + 1, 0
        return data

    def entries(self) -> list[Entry]:
        last = len(self.parts) - 1
        size = self.parts[last][1]
        tail = self._read(last, size - min(size, 66000), min(size, 66000))
        at = tail.rfind(b"PK\x05\x06")
        _, part, _, _, length, offset, _ = struct.unpack("<HHHHIIH", tail[at + 4 : at + 22])
        at = tail.rfind(b"PK\x06\x07")
        if at >= 0:  # zip64
            where, start, _ = struct.unpack("<IQI", tail[at + 4 : at + 20])
            fields = struct.unpack("<QHHIIQQQQ", self._read(where, start, 56)[4:56])
            part, length, offset = fields[4], fields[7], fields[8]
        table = self._read(part, offset, length)
        found, at = [], 0
        while table[at : at + 4] == b"PK\x01\x02":
            head = struct.unpack("<HHHHHHIIIHHHHHII", table[at + 4 : at + 46])
            method, crc, packed, size, names, extras, comments, where, start = (
                head[3], head[6], head[7], head[8], head[9], head[10], head[11], head[12], head[15]
            )
            name = table[at + 46 : at + 46 + names].decode("utf-8", "replace")
            extra, k = table[at + 46 + names : at + 46 + names + extras], 0
            while k + 4 <= len(extra):
                kind, count = struct.unpack("<HH", extra[k : k + 4])
                body, k = extra[k + 4 : k + 4 + count], k + 4 + count
                if kind == 1:  # 64-bit values, only for the fields that overflow
                    wide = iter([int.from_bytes(body[j : j + 8], "little") for j in range(0, len(body) - 7, 8)])
                    size = next(wide) if size == 0xFFFFFFFF else size
                    packed = next(wide) if packed == 0xFFFFFFFF else packed
                    start = next(wide) if start == 0xFFFFFFFF else start
                    where = int.from_bytes(body[-4:], "little") if where == 0xFFFF else where
            if not name.endswith("/") and not name.startswith("__MACOSX"):
                found.append(Entry(name, method, crc, packed, size, where, start))
            at += 46 + names + extras + comments
        return found

    def read(self, entry: Entry) -> bytes:
        head = self._read(entry.part, entry.offset, 30)
        if head[:4] != b"PK\x03\x04":
            raise RuntimeError(f"no file header at the place of {entry.name}")
        start = entry.offset + 30 + sum(struct.unpack("<HH", head[26:30]))
        step = 32 << 20
        packed = b"".join(
            self._read(entry.part, start + k, min(step, entry.packed - k)) for k in range(0, entry.packed, step)
        )
        data = packed if entry.method == 0 else zlib.decompressobj(-15).decompress(packed)
        if len(data) != entry.size or zlib.crc32(data) != entry.crc:
            raise RuntimeError(f"{entry.name}: checksum does not match the archive index")
        return data


def _each(jobs: Iterable, work, threads: int = 2) -> None:
    """Few threads: the server limits the number of requests per minute."""
    jobs = list(jobs)
    with ThreadPoolExecutor(threads) as pool:
        for number, _ in enumerate(pool.map(work, jobs), 1):
            if number % 50 == 0 or number == len(jobs):
                print(f"  {number} of {len(jobs)}", flush=True)


def _store(archive: RemoteArchive, entry: Entry, target: Path) -> None:
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(archive.read(entry))
        part.replace(target)


def _store_reduced(archive: RemoteArchive, entry: Entry, target: Path) -> None:
    """Average blocks of 4 x 4 pixels and store the result as PNG."""
    if target.is_file():
        return
    image = cv2.imdecode(np.frombuffer(archive.read(entry), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"could not decode {entry.name}")
    height, width = image.shape[:2]
    small = cv2.resize(image, (round(width / REDUCTION), round(height / REDUCTION)), interpolation=cv2.INTER_AREA)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.stem + ".part.png")
    if not cv2.imwrite(str(part), small):
        raise RuntimeError(f"could not write {part}")
    note = {"entry": entry.name, "crc": entry.crc, "native_shape": [height, width]}
    target.with_name(target.name + ".json").write_text(json.dumps(note))
    part.replace(target)


# --------------------------------------------------------------------------- sources


def _files(source: str) -> dict[str, dict]:
    return {f["file"]: f for f in SOURCES[source]["files"]}


def urudendro1(data: Path) -> None:
    for name, entry in _files("urudendro1").items():
        download(_zenodo(_record("urudendro1"), name), data / "uru1_zip" / name, entry)
    unpack(data / "uru1_zip/images.zip", data / "uru1_images")
    unpack(data / "uru1_zip/ring_annotations.zip", data / "uru1_ann")


def _one_archive(source: str, folder: str, url: str | None = None):
    def fetch(data: Path) -> None:
        ((name, entry),) = _files(source).items()
        archive = download(url or _zenodo(_record(source), name), data / f"{folder}_zip" / name, entry)
        unpack(archive, data / folder)

    return fetch


def spruce(data: Path) -> None:
    archive = RemoteArchive(_record("spruce"), SOURCES["spruce"]["files"])
    entries = {e.name: e for e in archive.entries()}
    cores = defaultdict(list)
    for part in ("train", "val"):
        name = f"TrainValDatasets/{part}/via_region_data_transformed.json"
        table = _inside(data / "polacek_tiles", name)
        _store(archive, entries[name], table)
        for key, value in json.loads(table.read_text()).items():
            if match := re.match(r"^(\d+)_(.+)\.tif$", value["filename"]):
                folder = f"TrainValDatasets/{part}"
                entry = entries.get(f"{folder}/{key}") or entries.get(f"{folder}/{value['filename']}")
                cores[re.sub(r"[^A-Za-z0-9_.-]", "_", match[2])].append((int(match[1]), entry))
    tiles = [
        (entry, data / "polacek_small" / core / f"{offset:07d}.png")
        for core, found in cores.items() if len(found) >= MIN_TILES
        for offset, entry in found if entry
    ]
    _each(tiles, lambda job: _store_reduced(archive, *job))


def whole_cores(data: Path) -> None:
    files = _files("whole-cores")
    name = "EvaluationRealWorldData.zip"
    record = _record("whole-cores")
    unpack(download(_zenodo(record, name), data / "polacek_eval_zip" / name, files[name]), data / "polacek_eval")
    with (data / "polacek_eval/EvaluationRealWorldData/HumanVsCNNMeasurements.csv").open(newline="") as handle:
        measured = {row[0].strip().strip('"') for row in csv.reader(handle) if row}
    for name, entry in files.items():
        if not name.startswith("RealWorld"):
            continue
        print(f"  {name}")
        archive = RemoteArchive(record, [entry])
        jobs = []
        for item in archive.entries():
            core = re.match(r".*/([0-9]+[a-z])_", item.name)
            if core and core[1] in COUNTED_CORES:
                jobs.append((item, data / "polacek_other" / f"{core[1]}.png"))
            elif core and core[1] in measured:
                jobs.append((item, data / "polacek_whole" / f"{core[1]}.png"))
        _each(jobs, lambda job, archive=archive: _store_reduced(archive, *job))


def sylvestris(data: Path) -> None:
    archive = RemoteArchive(_record("sylvestris"), SOURCES["sylvestris"]["files"])
    wanted = re.compile(r"dataset/primary_dataset/1024pxData/dataset_not_normalized/[^/]+/(images|masks)/[^/]+\.png$")
    entries = [e for e in archive.entries() if wanted.match(e.name)]
    _each(entries, lambda e: _store(archive, e, _inside(data / "disturbed", e.name)))


FETCH = {
    "urudendro1": urudendro1,
    "urudendro2": _one_archive("urudendro2", "urudendro2"),
    "hardwood": _one_archive(
        "hardwood", "hardwood", "https://github.com/wufanyou/growth-ring-detection/raw/main/data.zip"
    ),
    "spruce": spruce,
    "whole-cores": whole_cores,
    "urudendro4": _one_archive("urudendro4", "uru4"),
    "gleditsia": _one_archive("gleditsia", "uru3a"),
    "sylvestris": sylvestris,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, metavar="DIR")
    parser.add_argument("--sources", default=",".join(FETCH), help="Comma-separated subset of: " + ", ".join(FETCH))
    args = parser.parse_args(argv)
    for source in args.sources.split(","):
        print(f"{source}: {SOURCES[source]['title']} ({SOURCES[source]['licence']})", flush=True)
        FETCH[source](args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
