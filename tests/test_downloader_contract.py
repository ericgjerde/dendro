from pathlib import Path
from types import SimpleNamespace

import requests

from dendro.reference.downloader import (
    ChronologyFile,
    DownloadReport,
    download_chronologies,
    download_file,
    list_available_files,
)

MEASUREMENTS_HTML = """
<html>
  <body>
    <a href="nh001.rwl">nh001.rwl</a>
    <a href="nh001-rwl-noaa.txt">nh001-rwl-noaa.txt</a>
    <a href="nh001-noaa.rwl">nh001-noaa.rwl</a>
  </body>
</html>
"""

CHRONOLOGIES_HTML = """
<html>
  <body>
    <a href="nh001.crn">nh001.crn</a>
    <a href="nh001-crn-noaa.txt">nh001-crn-noaa.txt</a>
    <a href="nh001-noaa.crn">nh001-noaa.crn</a>
  </body>
</html>
"""

SIDECAR_TEXT = """
# Fritts - Nancy Brook - PCRU - ITRDB NH001
# NOAA_Landing_Page: https://example.invalid/study/3274
"""


def test_list_available_files_discovers_rwl_and_crn(monkeypatch):
    def fake_get(url, timeout=60):
        if url.endswith("/measurements/northamerica/usa/"):
            return SimpleNamespace(text=MEASUREMENTS_HTML, status_code=200, raise_for_status=lambda: None)
        if url.endswith("/chronologies/northamerica/usa/"):
            return SimpleNamespace(text=CHRONOLOGIES_HTML, status_code=200, raise_for_status=lambda: None)
        if url.endswith("nh001-rwl-noaa.txt") or url.endswith("nh001-crn-noaa.txt"):
            return SimpleNamespace(text=SIDECAR_TEXT, status_code=200, raise_for_status=lambda: None)
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr("dendro.reference.downloader.requests.get", fake_get)

    rwl_files = list_available_files(states=["nh"], species=["PCRU"], file_type="rwl")
    crn_files = list_available_files(states=["nh"], species=["PCRU"], file_type="crn")

    assert len(rwl_files) == 1
    assert rwl_files[0].filename == "nh001.rwl"
    assert rwl_files[0].sidecar_filename == "nh001-rwl-noaa.txt"
    assert rwl_files[0].species == "PCRU"

    assert len(crn_files) == 1
    assert crn_files[0].filename == "nh001.crn"
    assert crn_files[0].sidecar_filename == "nh001-crn-noaa.txt"
    assert crn_files[0].species == "PCRU"


def test_listing_sidecar_is_reused_for_download(monkeypatch, tmp_path: Path):
    calls: list[str] = []

    def fake_get(url, timeout=60):
        calls.append(url)
        if url.endswith("/measurements/northamerica/usa/"):
            return SimpleNamespace(text=MEASUREMENTS_HTML, raise_for_status=lambda: None)
        if url.endswith("nh001-rwl-noaa.txt"):
            return SimpleNamespace(
                text=SIDECAR_TEXT,
                content=SIDECAR_TEXT.encode(),
                raise_for_status=lambda: None,
            )
        if url.endswith("nh001.rwl"):
            return SimpleNamespace(content=b"rwl-data", raise_for_status=lambda: None)
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr("dendro.reference.downloader.requests.get", fake_get)
    item = list_available_files(states=["nh"], file_type="rwl")[0]
    result = download_file(item, tmp_path)

    assert len(result) == 2
    assert result.cached == []
    assert result.failed == []
    assert result.requested == 2
    assert calls.count(item.sidecar_url) == 1
    assert (tmp_path / "nh" / item.sidecar_filename).read_bytes() == SIDECAR_TEXT.encode()
    assert (tmp_path / "nh" / item.filename).read_bytes() == b"rwl-data"


def test_download_report_separates_cached_and_failed_and_preserves_destination(monkeypatch, tmp_path: Path):
    state_dir = tmp_path / "nh"
    state_dir.mkdir()
    main_path = state_dir / "nh001.rwl"
    sidecar_path = state_dir / "nh001-rwl-noaa.txt"
    main_path.write_bytes(b"old chronology")
    sidecar_path.write_bytes(b"cached sidecar")
    item = ChronologyFile(
        filename="nh001.rwl",
        url="https://example.invalid/nh001.rwl",
        state="NH",
        site_code="NH001",
        file_type="rwl",
        sidecar_filename="nh001-rwl-noaa.txt",
        sidecar_url="https://example.invalid/nh001-rwl-noaa.txt",
    )

    def fail_get(url, timeout=60):
        raise requests.ConnectionError("network unavailable")

    monkeypatch.setattr("dendro.reference.downloader.requests.get", fail_get)
    cached = download_file(item, tmp_path)
    failed = download_file(item, tmp_path, overwrite=True)

    assert len(cached) == 0
    assert len(cached.cached) == 2
    assert cached.failed == []
    assert cached.requested == 2
    assert len(failed) == 0
    assert len(failed.failed) == 2
    assert failed.requested == 2
    assert main_path.read_bytes() == b"old chronology"
    assert sidecar_path.read_bytes() == b"cached sidecar"
    assert list(state_dir.glob("*.tmp")) == []


def test_failed_sidecar_blocks_unverified_species_and_is_reported_once(monkeypatch, tmp_path: Path):
    calls: list[str] = []

    def fake_get(url, timeout=60):
        calls.append(url)
        if url.endswith("/measurements/northamerica/usa/"):
            return SimpleNamespace(text=MEASUREMENTS_HTML, raise_for_status=lambda: None)
        if url.endswith("nh001-rwl-noaa.txt"):
            raise requests.HTTPError("sidecar unavailable")
        if url.endswith("nh001.rwl"):
            return SimpleNamespace(content=b"rwl-data", raise_for_status=lambda: None)
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr("dendro.reference.downloader.requests.get", fake_get)
    files = list_available_files(states=["nh"], species=["TSCA"], file_type="rwl")
    assert len(files) == 1
    assert files[0].sidecar_failure == "sidecar unavailable"

    report = download_file(files[0], tmp_path)
    assert len(report) == 0
    assert report.requested == 1
    assert not (tmp_path / "nh" / "nh001.rwl").exists()
    assert files[0].url not in calls
    assert len(report.failed) == 1
    assert report.failed[0].filename == "nh001-rwl-noaa.txt"
    assert "sidecar unavailable" in report.failed[0].error
    assert calls.count(files[0].sidecar_url) == 1


def test_file_type_validation_and_duplicate_download_filters(monkeypatch, tmp_path: Path):
    import pytest

    with pytest.raises(ValueError, match="Unsupported chronology file type"):
        list_available_files(states=["nh"], file_type="csv")

    calls: list[str] = []
    artifact = ChronologyFile(
        filename="nh001.rwl",
        url="https://example.invalid/nh001.rwl",
        state="NH",
        site_code="NH001",
        file_type="rwl",
    )

    def one_file(*, states, species, file_type, local_directory):
        calls.append(file_type)
        return [artifact]

    monkeypatch.setattr("dendro.reference.downloader.list_available_files", one_file)
    monkeypatch.setattr(
        "dendro.reference.downloader.download_file",
        lambda *_args, **_kwargs: DownloadReport([tmp_path / "nh001.rwl"]),
    )
    report = download_chronologies(
        tmp_path,
        states=["nh", "NH"],
        species=["TSCA", "tsca"],
        file_types=["rwl", "RWL"],
        progress=False,
    )

    assert calls == ["rwl"]
    assert len(report) == 1
    assert report.requested == 1
