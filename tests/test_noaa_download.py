"""Downloads from a local server that has the folders and the faults of NOAA's server."""

import json
import os
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from click.testing import CliRunner

from dendro.cli.main import cli
from dendro.reference.downloader import (
    ALL_STATES,
    DownloadReport,
    _in_parallel,
    download_chronologies,
    list_available_files,
)
from dendro.reference.noaa import fetch, find_sites

USA, CANADA = "/measurements/northamerica/usa/", "/measurements/northamerica/canada/"
ERROR_PAGE = b"\n<!DOCTYPE html>\n<html><body>The site is under maintenance.</body></html>"


def rwl(start: int = 1900) -> bytes:
    lines = [f"A01     {year}" + "".join(f"{80 + 37 * y % 60:6d}" for y in range(year, year + 10))
             for year in range(start, start + 60, 10)]
    return "\n".join([*lines, f"A01     {start + 60}   999\n"]).encode()


def template(place="Nancy Brook", location="New Hampshire", species="PCRU", title_species="") -> bytes:
    return (
        f"# Fritts - {place} - {title_species or species} - ITRDB X\n"
        f"#   Site_Name: {place}\n#   Location: {location}\n#   Tree_Species_Code: {species}\n"
    ).encode()


class Server(ThreadingHTTPServer):
    """
    ``files`` maps a path to the content of a file or to a list of answers, one for
    each request. An answer is a content or (status code, headers, content).
    """

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.files: dict[str, bytes | list] = {}
        self.listed: dict[str, tuple[str, int]] = {}  # Date and size, if they differ from the file
        self.requests: list[str] = []
        self.agents: set[str] = set()

    def add_site(self, folder: str, code: str, data: bytes | None = None, sidecar: bytes | None = None):
        self.files[f"{folder}{code}.rwl"] = data or rwl()
        self.files[f"{folder}{code}-rwl-noaa.txt"] = sidecar or template()

    def folder(self, path: str) -> bytes:
        rows = []
        for name, content in self.files.items():
            if name.startswith(path):
                date, size = self.listed.get(name, ("2026-06-22 15:59", None))
                size = len(content if isinstance(content, bytes) else content[-1]) if size is None else size
                name = name.removeprefix(path)
                rows.append(f'<tr><td><a href="{name}">{name}</a></td>\n<td align="right">{date}</td>\n'
                            f'<td align="right">{size}</td>\n<td>&nbsp;</td></tr>')
        return "\n".join(['<table><tr><th><a href="?C=N;O=D">Name</a></th></tr>', *rows, "</table>"]).encode()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        server, path = self.server, urlsplit(self.path).path
        server.requests.append(self.path)
        server.agents.add(self.headers["User-Agent"])
        answer = server.files.get(path) or (server.folder(path) if path.endswith("/") else (404, {}, b""))
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        status, headers, content = answer if isinstance(answer, tuple) else (200, {}, answer)
        self.send_response(status)
        for name, value in ({"Content-Length": str(len(content))} | headers).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args):
        pass


@pytest.fixture
def noaa(monkeypatch):
    server = Server()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    address = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr("dendro.reference.noaa._FILES_URL", address)
    monkeypatch.setattr("dendro.reference.noaa._SEARCH_URL", f"{address}/search.json")
    server.url = address
    server.waits = []
    monkeypatch.setattr("dendro.reference.noaa.time.sleep", server.waits.append)
    yield server
    server.shutdown()
    thread.join()
    server.server_close()


def download(tmp_path, **options) -> DownloadReport:
    return download_chronologies(tmp_path, file_types=["rwl"], progress=False, **options)


def names(paths) -> list[str]:
    return [path.name for path in paths]


def test_canada_and_unusual_site_codes(noaa, tmp_path):
    for code in ("me", "me050", "me050e", "or098ew", "ca530", "can722bl", "nc10orig", "me050-noaa"):
        noaa.add_site(USA, code)
    for code in ("cana", "cana042", "can716", "can722bl", "cana610.plota"):
        noaa.add_site(CANADA, code, sidecar=template(location="Quebec"))

    def codes(*states):
        return [(item.site_code, item.state) for item in list_available_files(list(states))]

    assert codes("me") == [("ME", "ME"), ("ME050", "ME"), ("ME050E", "ME")]
    assert codes("ca", "or") == [("CA530", "CA"), ("OR098EW", "OR")]
    canada = [("CAN716", "CANADA"), ("CAN722BL", "CANADA"), ("CANA", "CANADA"), ("CANA042", "CANADA")]
    assert codes("canada") == canada
    assert codes("canada", "ca") == [("CA530", "CA"), *canada]

    assert not download(tmp_path, states=["ca", "canada"]).failed
    assert (tmp_path / "ca" / "ca530.rwl").is_file()
    assert (tmp_path / "canada" / "cana042.rwl").is_file()
    assert (tmp_path / "canada" / "cana042-rwl-noaa.txt").is_file()
    assert noaa.agents == {"dendro-client"}


def test_state_codes(noaa):
    assert len(ALL_STATES) == 52 and {"nh", "ak", "dc", "canada"} <= set(ALL_STATES) and "qc" not in ALL_STATES
    with pytest.raises(ValueError, match="Unknown state codes: qc, xx"):
        list_available_files(["nh", "QC", "xx"])
    assert noaa.requests == []


def test_folder_page_without_files_is_an_error(noaa):
    noaa.files[USA] = ERROR_PAGE
    with pytest.raises(ValueError, match="Found no RWL files at"):
        list_available_files(["nh"])


def test_title_species_counts_for_the_filter(noaa):
    noaa.add_site(USA, "nh001", sidecar=template(title_species="PIRUE"))
    noaa.add_site(USA, "nh002", sidecar=template(title_species="TSCA"))
    noaa.add_site(USA, "nh003", sidecar=template(species="PIST"))
    assert [item.site_code for item in list_available_files(["nh"], ["pcru"])] == ["NH001", "NH002"]
    assert [item.site_code for item in list_available_files(["nh"], ["TSCA"])] == ["NH002"]


def test_busy_server_gets_new_attempts(noaa):
    busy = (503, {}, b"")
    noaa.files["/a"] = [busy, (429, {"Retry-After": "9"}, b""), (503, {"Retry-After": "3600"}, b""), b"data"]
    assert fetch(noaa.url + "/a") == b"data"
    assert noaa.waits == [1, 9, 60]

    noaa.files["/b"] = busy
    with pytest.raises(requests.HTTPError, match="503"):
        fetch(noaa.url + "/b", waits=(1, 4))
    assert noaa.requests.count("/b") == 3

    with pytest.raises(requests.HTTPError, match="404"):
        fetch(noaa.url + "/c")
    assert noaa.requests.count("/c") == 1


def test_lost_connection_gets_new_attempts(noaa, tmp_path):
    cut = (200, {"Content-Length": str(len(rwl()))}, rwl()[:100])
    noaa.add_site(USA, "nh001")
    noaa.add_site(USA, "nh002")
    noaa.files[f"{USA}nh001.rwl"] = [cut, cut, rwl()]
    noaa.listed[f"{USA}nh002.rwl"] = ("2026-06-22 15:59", len(rwl()))
    noaa.files[f"{USA}nh002.rwl"] = cut

    report = download(tmp_path, states=["nh"])
    assert (tmp_path / "nh" / "nh001.rwl").read_bytes() == rwl()
    assert [failure.filename for failure in report.failed] == ["nh002.rwl"]
    assert sorted(names((tmp_path / "nh").iterdir())) == ["nh001-rwl-noaa.txt", "nh001.rwl", "nh002-rwl-noaa.txt"]


@pytest.mark.parametrize(("content", "problem"), [
    (ERROR_PAGE, "is a web page"),
    (b"\xef\xbb\xbf<html></html>", "is a web page"),
    (b" \r\n", "is empty"),
    (rwl()[:-20], "bytes instead of"),
])
def test_wrong_content_is_not_saved(noaa, tmp_path, content, problem):
    noaa.add_site(USA, "nh001")
    noaa.files[f"{USA}nh001.rwl"] = noaa.files[f"{USA}nh001-rwl-noaa.txt"] = content
    for name in ("nh001.rwl", "nh001-rwl-noaa.txt"):
        noaa.listed[USA + name] = ("2026-06-22 15:59", len(rwl()))
    folder = tmp_path / "nh"
    folder.mkdir()
    (folder / "nh001.rwl").write_bytes(rwl(1700))

    report = download(tmp_path, states=["nh"], overwrite=True)
    assert [failure.filename for failure in report.failed] == ["nh001-rwl-noaa.txt", "nh001.rwl"]
    assert all(problem in failure.error and noaa.url in failure.error for failure in report.failed)
    assert names(folder.iterdir()) == ["nh001.rwl"] and (folder / "nh001.rwl").read_bytes() == rwl(1700)


def test_new_run_gets_only_missing_files(noaa, tmp_path):
    for number in range(1, 9):
        noaa.add_site(USA, f"nh00{number}")
    noaa.files[f"{USA}nh005.rwl"] = [(404, {}, b""), rwl()]
    first = download(tmp_path, states=["nh"])
    assert [failure.filename for failure in first.failed] == ["nh005.rwl"]
    assert names(first) == [f"nh00{n}{end}" for n in range(1, 9) for end in (".rwl", "-rwl-noaa.txt")
                            if (n, end) != (5, ".rwl")]

    noaa.requests.clear()
    second = download(tmp_path, states=["nh"])
    assert names(second) == ["nh005.rwl"] and len(second.cached) == 15 and not second.failed
    assert noaa.requests == [USA, f"{USA}nh005.rwl"]
    assert second.outdated == []

    umask = os.umask(0)
    os.umask(umask)
    assert {path.stat().st_mode & 0o777 for path in (tmp_path / "nh").iterdir()} == {0o666 & ~umask}


def test_cached_file_that_noaa_changed_is_reported(noaa, tmp_path, capsys):
    for code in ("nh001", "nh002", "nh003"):
        noaa.add_site(USA, code)
    download(tmp_path, states=["nh"])
    noaa.files[f"{USA}nh001.rwl"] = rwl() + b"A02     1950   100   100   999\n"
    changed = datetime(2026, 6, 22, 15, 58, tzinfo=UTC).timestamp()
    os.utime(tmp_path / "nh" / "nh002.rwl", (changed, changed))
    os.utime(tmp_path / "nh" / "nh003.rwl", (changed + 60, changed + 60))

    report = download(tmp_path, states=["nh"])
    assert names(report.outdated) == ["nh001.rwl", "nh002.rwl"]
    assert len(report.cached) == 6 and not report and not report.failed
    assert "Kept the cached nh001.rwl. It differs from NOAA's current file" in capsys.readouterr().out
    assert (tmp_path / "nh" / "nh001.rwl").read_bytes() == rwl()

    assert not download(tmp_path, states=["nh"], overwrite=True).outdated
    assert (tmp_path / "nh" / "nh001.rwl").read_bytes() == noaa.files[f"{USA}nh001.rwl"]


def test_failed_write_leaves_no_file(noaa, tmp_path, monkeypatch):
    def full_disk(source, destination):
        raise OSError("No space left on device")

    noaa.add_site(USA, "nh001")
    monkeypatch.setattr("dendro.reference.downloader.os.replace", full_disk)
    report = download(tmp_path, states=["nh"])
    assert [failure.error for failure in report.failed] == ["No space left on device"] * 2
    assert list((tmp_path / "nh").iterdir()) == []


def test_interruption_stops_the_remaining_work(monkeypatch):
    done = []

    def work(item):
        time.sleep(0.005)
        done.append(item)

    def interrupted(results, **_):
        next(results)
        raise KeyboardInterrupt

    monkeypatch.setattr("dendro.reference.downloader.tqdm", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _in_parallel(work, range(400), 2, None)
    assert len(done) < 100


def study(title: str, latitude: float, longitude: float, *files: str, species: str = "TSCA", reach: float = 0) -> dict:
    return {"studyName": title, "site": [{
        "geo": {"properties": {
            "southernmostLatitude": str(latitude - reach), "northernmostLatitude": str(latitude + reach),
            "westernmostLongitude": str(longitude - reach), "easternmostLongitude": str(longitude + reach),
        }},
        "paleoData": [{
            "species": [{"speciesCode": species}],
            "dataFile": [{"fileUrl": f"https://www.example.invalid/pub/treering/{name}"} for name in files],
        }],
    }]}


def test_search_by_place(noaa):
    """At 43.5 degrees, one degree is 111 km to the north and 81 km to the east."""
    here = "measurements/northamerica/usa"
    noaa.files["/search.json"] = [
        json.dumps({"study": studies, "page": [{"prev": None, "next": more}]}).encode()
        for studies, more in (
            ([
                study("Cook - Near - TSCA - ITRDB NH001", 43.5, -71.0, f"{here}/nh001.rwl", f"{here}/nh001-rwl-noaa.txt",
                      "chronologies/northamerica/usa/nh001r.crn"),
                study("Cook - In the box, not in the circle - TSCA", 44.3, -70.0, f"{here}/me001.rwl"),
                study("Cook - North - TSCA", 44.3, -71.0, f"{here}/nh002.rwl"),
            ], "https://www.example.invalid/next"),
            ([
                study("Cook - Data has another species - TSCA", 43.0, -71.0, f"{here}/nh003.rwl", species="PIST"),
                study("Cook - Pine - PIST", 43.0, -71.0, f"{here}/nh004.rwl", species="PIST"),
                study("Cook - Region - TSCA", 46, -71.0, "measurements/northamerica/canada/CANA042.RWL", reach=2),
                study("Cook - Drought atlas - TSCA", 43.5, -71.0, "reconstructions/northamerica/pdsi.txt",
                      "measurements/europe/brit001.rwl"),
            ], None),
        )
    ]
    pages = list(noaa.files["/search.json"])
    hemlock = {"nh001", "nh001r", "nh002", "nh003", "cana042"}
    assert find_sites(43.5, -71.0, 100, ["tsca"]) == hemlock

    first, second = (parse_qs(urlsplit(request).query) for request in noaa.requests)
    assert (first["dataPublisher"], first["dataTypeId"], first["skip"], second["skip"]) == (["NOAA"], ["18"], ["0"], ["3"])
    bounds = [float(first[name][0]) for name in ("minLat", "maxLat", "minLon", "maxLon")]
    assert bounds == pytest.approx([42.60, 44.40, -72.24, -69.76], abs=0.01)

    noaa.files["/search.json"] = pages
    assert find_sites(43.5, -71.0, 100) == hemlock | {"nh004"}
    noaa.files["/search.json"] = (204, {}, b"")
    assert find_sites(43.5, -71.0, 100) == set()


@pytest.mark.parametrize("content", [ERROR_PAGE, b"[]", b'{"error": "x"}', b'{"study": [{"studyName": "x"}]}'])
def test_unknown_answer_of_the_search_is_an_error(noaa, content):
    noaa.files["/search.json"] = content
    with pytest.raises(ValueError, match="unknown form"):
        find_sites(43.5, -71.0, 100)


def test_download_command_by_place(noaa, tmp_path):
    noaa.files["/search.json"] = json.dumps({"study": [
        study("Fritts - Nancy Brook - PCRU", 44.1, -71.4, "measurements/northamerica/usa/nh001.rwl", species="PCRU"),
        study("Cook - Mont Megantic - PCRU", 45.4, -71.2, "measurements/northamerica/canada/cana042.rwl", species="PCRU"),
    ]}).encode()
    noaa.add_site(USA, "nh001")
    noaa.add_site(USA, "nh002")
    noaa.add_site(CANADA, "cana042", sidecar=template("Mont Megantic", location="Quebec"))
    noaa.add_site(CANADA, "cana043")

    def run(*options):
        return CliRunner().invoke(cli, ["download", "--file-types", "rwl", "--output", str(tmp_path), *options])

    result = run("--near", "44.0", "-71.5", "--radius", "200", "--species", "pcru", "--workers", "2")
    assert result.exit_code == 0, result.output
    assert "Searching for sites within 200 km of 44, -71.5" in result.output
    assert "New 4, cached 0, failed 0, skipped by index 0" in result.output
    assert "States: NH, QC" in result.output
    assert sorted(names(tmp_path.rglob("*.rwl"))) == ["cana042.rwl", "nh001.rwl"]

    result = run("--near", "44.0", "-71.5", "--states", "nh")
    assert result.exit_code == 0 and "within 100 km" in result.output and "cached 2," in result.output

    noaa.files[f"{USA}nh001.rwl"] = rwl(1800)
    noaa.listed[f"{USA}nh001.rwl"] = ("2026-06-22 15:59", 5)
    result = run("--near", "44.0", "-71.5")
    assert result.exit_code == 0 and "Kept 1 cached files that differ from NOAA's current files" in result.output

    noaa.files["/search.json"] = (204, {}, b"")
    result = run("--near", "10", "10")
    assert result.exit_code == 1 and "No artifacts matched" in result.output


@pytest.mark.parametrize(("options", "message"), [
    (["--radius", "50"], "--radius needs --near"),
    (["--near", "95", "-71"], "95.0 is not in the range"),
    (["--near", "43", "-71", "--radius", "0"], "0.0 is not in the range"),
    (["--workers", "20"], "20 is not in the range"),
])
def test_download_command_rejects_wrong_options(options, message):
    result = CliRunner().invoke(cli, ["download", *options])
    assert result.exit_code == 2 and message in result.output


def test_download_command_defaults(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("dendro.cli.main.download_chronologies", lambda **options: calls.append(options) or DownloadReport())
    CliRunner().invoke(cli, ["download", "--output", str(tmp_path)])
    assert calls == [{
        "output_dir": tmp_path, "states": None, "species": None, "file_types": ["rwl", "crn"],
        "overwrite": False, "near": None, "workers": 4,
    }]


def test_default_is_the_northeast(noaa):
    for code in ("ct001", "ma001", "me001", "nh001", "ny001", "ri001", "vt001", "nj001"):
        noaa.add_site(USA, code)
    assert [item.state for item in list_available_files()] == ["CT", "MA", "ME", "NH", "NY", "RI", "VT"]
    assert not any(request.startswith(CANADA) for request in noaa.requests)
