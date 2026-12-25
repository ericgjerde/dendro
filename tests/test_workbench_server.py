"""The workbench server: who may call it, what it stores, and the complete run from scan to report."""

from __future__ import annotations

import errno
import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import pytest
from PIL import Image

from dendro.imaging.session import atomic_write_bytes, file_sha256, path_length_px
from dendro.reference.measurements import load_measurement_values
from dendro.workbench import dating
from dendro.workbench.cli import RUN_FILE, _running_address
from dendro.workbench.dating import DatingEngine
from dendro.workbench.project import DEFAULT_PLACE, DEFAULT_YEARS, Project, safe_file_name
from dendro.workbench.server import Workbench, WorkbenchServer

from .dating_world import PLACE, World
from .workbench_samples import pattern, positions_of
from .workbench_scan import ROOT, make_scan, write_scan


class Client:
    """A browser window that knows the token."""

    def __init__(self, server: WorkbenchServer):
        self.server = server
        self.workbench = server.workbench
        self.folder = server.workbench.project.folder

    def send(self, method: str, path: str, body=None, headers=None, *, host=None, token=True):
        """Send one request and return status, headers and body."""
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        values = {"Host": host or f"127.0.0.1:{self.server.server_port}"}
        if token:
            values["X-Dendro-Token"] = self.server.token
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
            values["Content-Type"] = "application/json"
        connection.request(method, path, body=body, headers={**values, **(headers or {})})
        reply = connection.getresponse()
        data = reply.read()
        connection.close()
        return reply.status, dict(reply.getheaders()), data

    def call(self, method: str, path: str, body=None, *, status: int = 200, **values):
        found, _, data = self.send(method, path, body, **values)
        payload = json.loads(data)
        assert found == status, payload
        return payload if status < 400 else payload["error"]

    def upload(self, path: Path) -> dict:
        return self.call("POST", f"/api/scans?name={quote(path.name)}", path.read_bytes())

    def finish(self, job: str) -> dict:
        for _ in range(600):
            state = self.call("GET", f"/api/jobs/{job}")
            if state["state"] not in ("waiting", "running"):
                return state
            time.sleep(0.05)
        raise AssertionError("the job did not end")


def start(folder: Path, engine: DatingEngine | None = None) -> Client:
    """Serve a project. Without an engine there are no references."""
    engine = engine or DatingEngine(folder / "no-bank.npz")
    client = Client(WorkbenchServer(Workbench(Project(folder), engine)))
    client.thread = threading.Thread(target=client.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    client.thread.start()
    return client


@pytest.fixture
def client(tmp_path):
    client = start(tmp_path / "house")
    yield client
    client.server.shutdown()
    client.server.server_close()


@pytest.fixture(scope="module")
def small_scan(tmp_path_factory) -> Path:
    scan = make_scan(np.linspace(1.2, 2.2, 14), dpi=300, height=260, color=False)
    return write_scan(tmp_path_factory.mktemp("scans") / "beam.tif", scan)


@pytest.fixture
def sample(client, small_scan):
    scan = client.upload(small_scan)
    return client.call("POST", "/api/samples", {"scan_id": scan["id"], "name": "North sill"})


# --------------------------------------------------------------------------
# Access


def test_the_server_listens_on_this_computer_only(client):
    assert client.server.server_address[0] == "127.0.0.1"
    assert client.server.token in client.server.url and "#token=" in client.server.url
    assert len(client.server.token) >= 40


@pytest.mark.parametrize("path", ["/api/project", "/api/status", "/api/samples/x", "/api/anything"])
def test_a_call_without_the_right_token_is_refused(client, path):
    assert client.call("GET", path, status=401, token=False)["code"] == "token"
    assert client.call("GET", path, status=401, headers={"X-Dendro-Token": "wrong"})["code"] == "token"
    assert client.call("GET", path, status=401, headers={"X-Dendro-Token": "\xe9\xe9"})["code"] == "token"


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1", "127.0.0.1:1", "localhost.evil.example:80", ""])
def test_a_wrong_host_is_refused_even_with_the_token(client, host):
    status, _, data = client.send("GET", "/api/project", headers={"Host": host})
    assert status == 403 and json.loads(data)["error"]["code"] == "wrong_host"


def test_localhost_is_accepted(client):
    client.call("GET", "/api/status", host=f"localhost:{client.server.server_port}")


@pytest.mark.parametrize(
    "headers",
    [{"Origin": "http://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}],
)
def test_other_web_pages_are_refused(client, headers):
    assert client.call("GET", "/api/project", status=403, headers=headers)["code"] == "wrong_origin"


def test_the_own_page_is_accepted(client):
    own = f"http://127.0.0.1:{client.server.server_port}"
    client.call("GET", "/api/project", headers={"Origin": own, "Sec-Fetch-Site": "same-origin"})


@pytest.mark.parametrize(
    "path",
    [
        "/static/../server.py",
        "/static/..%2fserver.py",
        "/static/%2e%2e/server.py",
        "/../../../../etc/passwd",
        "//etc/passwd",
        "/static//etc/passwd",
        "/static/",
        "/project.json",
        "/view/project.json",
        "/download/../project.json",
        f"/view/{'a' * 32}",
    ],
)
def test_no_address_reaches_other_files(client, path):
    status, _, data = client.send("GET", path)
    assert status == 404 and b"root:" not in data


@pytest.mark.parametrize(
    "path",
    [
        "/api/samples/..%2f..%2fproject",
        "/api/samples/../project",
        "/api/samples/%2e%2e",
        "/api/scans/..%2f..%2fproject.json/thumbnail",
        "/api/scans/0000000000000000",
        "/api/scans/0000000000000000/tile/0/0/0",
        "/api/samples/unknown/versions",
    ],
)
def test_unknown_names_and_path_tricks_are_not_found(client, path):
    assert client.call("GET", path, status=404)["code"] == "not_found"


def test_a_project_entry_cannot_point_outside_the_folder(client, sample, tmp_path):
    outside = tmp_path / "secret.tif"
    shutil.copy(client.folder / "scans" / "beam.tif", outside)
    client.workbench.project._data["scans"][0]["path"] = "../secret.tif"
    error = client.call("GET", f"/api/scans/{sample['scan']['id']}", status=409)
    assert error["code"] == "scan_unavailable" and "outside the project folder" in error["message"]


# --------------------------------------------------------------------------
# Bad requests


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"{", "not valid JSON"),
        (b"", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (b"[1]", "JSON object"),
        (b'{"name": NaN}', "not valid JSON"),
        (b"[" * 100_000, "not valid JSON"),
    ],
)
def test_malformed_json_is_explained(client, body, message):
    error = client.call("POST", "/api/samples", body, status=400, headers={"Content-Type": "application/json"})
    assert message in error["message"]


def test_the_content_type_must_be_json(client):
    """A form on another page can send text, but not this content type."""
    error = client.call("POST", "/api/samples", b"{}", status=415, headers={"Content-Type": "text/plain"})
    assert error["code"] == "media_type"


def test_wrong_methods_lengths_and_values_are_refused(client, sample):
    assert client.call("PUT", "/api/status", status=405)["code"] == "method"
    chunked = {"Transfer-Encoding": "chunked"}
    assert client.send("POST", "/api/samples", b"0\r\n\r\n", chunked)[0] == 411
    assert client.send("POST", "/api/samples", None, {"Content-Length": "abc"})[0] == 400
    scan = f"/api/scans/{sample['scan']['id']}"
    for body in ({}, {"points": [[0, 0]]}, {"points": [[0, 0], ["a", 1]]}, {"points": "x"}):
        client.call("POST", f"{scan}/profile", body, status=400)
    client.call("GET", f"{scan}/strip/0/0/0?points=1,2", status=400)
    client.call("GET", f"{scan}/strip/0/0/0?points=nan,2;5,5", status=400)
    settings = {"points": [[10, 10], [200, 10]], "dpi": 300, "sensitivity": 0.5}
    error = client.call(
        "POST", f"{scan}/detect", {**settings, "min_ring_width_mm": 5, "max_ring_width_mm": 1}, status=400
    )
    assert "below the largest" in error["message"]


def test_a_connection_survives_a_refused_request(client):
    connection = http.client.HTTPConnection("127.0.0.1", client.server.server_port, timeout=10)
    headers = {"X-Dendro-Token": client.server.token, "Content-Type": "application/json"}
    connection.request("POST", "/api/samples", b"{", headers)
    assert connection.getresponse().read()
    connection.request("GET", "/api/status", headers=headers)
    assert connection.getresponse().status == 200
    connection.close()


# --------------------------------------------------------------------------
# Scans


def test_upload_keeps_the_bytes_and_reads_the_resolution(client, small_scan):
    scan = client.upload(small_scan)
    stored = client.folder / scan["path"]
    assert stored.read_bytes() == small_scan.read_bytes()
    assert (scan["dpi_x"], scan["bits"], scan["linked"]) == (300, 16, False)
    assert client.upload(small_scan)["id"] == scan["id"]
    assert len(list((client.folder / "scans").iterdir())) == 1


def test_a_different_scan_with_the_same_name_does_not_replace_the_first(client, small_scan, tmp_path):
    first = client.upload(small_scan)
    other = tmp_path / small_scan.name
    cv2.imwrite(str(other), np.full((50, 60), 9, np.uint8))
    second = client.upload(other)
    assert first["path"] == "scans/beam.tif" and second["path"] == "scans/beam (2).tif"
    assert (client.folder / first["path"]).read_bytes() == small_scan.read_bytes()


@pytest.mark.parametrize(
    ("name", "body", "message"),
    [
        ("notes.txt", b"text", "not a scan"),
        ("scan.tif", b"this is not an image", "not an image"),
        ("scan.tif", b"", "scan.tif is empty"),
    ],
)
def test_uploads_that_are_no_scan_leave_nothing_behind(client, name, body, message):
    error = client.call("POST", f"/api/scans?name={name}", body, status=400)
    assert message in error["message"]
    assert list((client.folder / "scans").iterdir()) == []


def test_the_browser_learns_why_an_upload_failed(client, tmp_path, monkeypatch):
    # The reply must wait for the rest of the file. Otherwise the browser only sees a broken connection.
    class FullDisk:
        def update(self, block):
            raise OSError(errno.ENOSPC, "No space left on device")

    def upload(status):
        return client.call("POST", "/api/scans?name=beam.tif", bytes(20_000_000), status=status)["message"]

    with monkeypatch.context() as patch:
        patch.setattr(hashlib, "sha256", FullDisk)
        assert upload(500) == "The computer could not finish this step: No space left on device."
    assert not list((client.folder / "scans").iterdir())
    client.folder.rename(tmp_path / "unplugged")
    assert "Connect its disk" in upload(503)


def test_an_interrupted_upload_leaves_nothing_behind(client, small_scan):
    data = small_scan.read_bytes()
    with socket.create_connection(("127.0.0.1", client.server.server_port), timeout=10) as connection:
        head = (
            f"POST /api/scans?name=beam.tif HTTP/1.1\r\nHost: 127.0.0.1:{client.server.server_port}\r\n"
            f"X-Dendro-Token: {client.server.token}\r\nContent-Length: {len(data)}\r\n\r\n"
        )
        connection.sendall(head.encode() + data[: len(data) // 2])
        connection.shutdown(socket.SHUT_WR)
        reply = b"".join(iter(lambda: connection.recv(65536), b""))  # Head and body can arrive separately.
    assert b"stopped early" in reply
    assert list((client.folder / "scans").iterdir()) == []


def test_the_next_start_removes_an_upload_that_the_end_of_the_program_cut_off(client, small_scan):
    scans = client.folder / "scans"
    kept = [scans / "beam.tif", scans / ".hidden.tif", scans / "upload-1.tif"]
    for path in (*kept, scans / ".upload-8e55715a63c61801.tif"):
        path.write_bytes(small_scan.read_bytes())
    Project(client.folder)
    assert sorted(scans.iterdir()) == sorted(kept)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("../../etc/passwd.tif", "passwd.tif"),
        ("C:\\Users\\me\\sill.tif", "sill.tif"),
        ("a\x00b\n.tif", "ab.tif"),
        (".tif", "tif"),
        ("", "scan"),
        ("x" * 300 + ".tif", "x" * 100 + ".tif"),
    ],
)
def test_uploaded_names_become_plain_file_names(name, expected):
    assert safe_file_name(name) == expected


def test_a_linked_scan_stays_where_it_is_and_is_never_changed(client, small_scan):
    before = (small_scan.read_bytes(), small_scan.stat().st_mtime_ns)
    scan = client.call("POST", "/api/scans/link", {"path": str(small_scan)})
    assert scan["linked"] and scan["path"] == str(small_scan)
    client.call("GET", f"/api/scans/{scan['id']}")
    assert (small_scan.read_bytes(), small_scan.stat().st_mtime_ns) == before
    assert list((client.folder / "scans").iterdir()) == []


@pytest.mark.parametrize("path", ["", "beam.tif", "../beam.tif", "/etc/passwd", "/missing/scan.tif"])
def test_only_a_full_path_to_an_image_can_be_linked(client, path):
    status, _, _ = client.send("POST", "/api/scans/link", {"path": path})
    assert status in (400, 404)
    assert client.call("GET", "/api/project")["scans"] == []


def test_images_placed_in_the_folder_are_offered(client, small_scan, tmp_path):
    shutil.copy(small_scan, client.folder / "scans" / "by-hand.tif")
    os.symlink(small_scan, client.folder / "scans" / "elsewhere.tif")
    listed = client.call("GET", "/api/project")["unlisted"]
    assert [item["path"] for item in listed] == ["scans/by-hand.tif"]
    for path in ("../secret.tif", "/etc/passwd", "scans/elsewhere.tif", "scans/missing.tif"):
        client.call("POST", "/api/scans/unlisted", {"path": path}, status=404)
    assert client.call("POST", "/api/scans/unlisted", {"path": "scans/by-hand.tif"})["linked"] is False


def test_a_scan_without_a_sample_can_be_taken_out(client, small_scan):
    """A photo of the house that somebody dropped by mistake. Nothing is deleted."""
    contents = small_scan.read_bytes()
    for name in ("scans/removed/beam.tif", "scans/removed/beam (2).tif"):
        scan = client.upload(small_scan)
        assert client.call("POST", f"/api/scans/{scan['id']}/remove") == {"removed": scan["id"], "file": name}
        assert (client.folder / name).read_bytes() == contents
        project = client.call("GET", "/api/project")
        assert project["scans"] == project["unlisted"] == []
        client.call("GET", f"/api/scans/{scan['id']}", status=404)
    client.call("POST", f"/api/scans/{scan['id']}/remove", status=404)

    # A linked file stays where it is, and a file that is already gone does not block the list.
    linked = client.call("POST", "/api/scans/link", {"path": str(small_scan)})
    assert client.call("POST", f"/api/scans/{linked['id']}/remove")["file"] == ""
    assert small_scan.read_bytes() == contents
    scan = client.upload(small_scan)
    (client.folder / scan["path"]).unlink()
    assert client.call("POST", f"/api/scans/{scan['id']}/remove")["file"] == ""
    assert Project(client.folder).scans() == []


def test_the_scan_of_a_sample_stays(client, sample):
    scan = sample["scan"]["id"]
    error = client.call("POST", f"/api/scans/{scan}/remove", status=400)
    assert "The sample North sill uses this scan" in error["message"]
    # Nobody knows which scan a damaged sample needs.
    for path in (client.folder / "sessions").rglob("*.json"):
        path.write_text("{")
    error = client.call("POST", f"/api/scans/{scan}/remove", status=400)
    assert "The scan stays" in error["message"]
    assert (client.folder / "scans" / "beam.tif").exists()


def test_a_moved_scan_is_found_again_by_its_contents(client, small_scan, tmp_path):
    first = tmp_path / "drive" / "beam.tif"
    first.parent.mkdir()
    shutil.copy(small_scan, first)
    scan = client.call("POST", "/api/scans/link", {"path": str(first)})
    moved = tmp_path / "moved.tif"
    first.rename(moved)

    error = client.call("GET", f"/api/scans/{scan['id']}", status=409)
    assert error["code"] == "scan_unavailable" and str(first) in error["message"]
    wrong = tmp_path / "wrong.tif"
    cv2.imwrite(str(wrong), np.zeros((30, 30), np.uint8))
    location = f"/api/scans/{scan['id']}/location"
    assert "different" in client.call("POST", location, {"path": str(wrong)}, status=409)["message"]
    assert client.call("POST", location, {"path": str(moved)})["id"] == scan["id"]
    client.call("GET", f"/api/scans/{scan['id']}")


def test_a_scan_with_new_contents_is_not_shown_under_old_marks(client, sample):
    path = client.folder / "scans" / "beam.tif"
    cv2.imwrite(str(path), np.zeros((260, 400), np.uint8))
    error = client.call("GET", f"/api/scans/{sample['scan']['id']}", status=409)
    assert "not the scan that was measured" in error["message"]


def test_tiles_strips_and_thumbnails_are_pictures(client, sample):
    scan = f"/api/scans/{sample['scan']['id']}"
    info = client.call("GET", scan)
    assert info["levels"] >= 1
    assert info["detection"] == {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10}
    for path in (f"{scan}/tile/0/0/0", f"{scan}/strip/0/0/0?points=5,100;200,100", f"{scan}/thumbnail"):
        status, headers, data = client.send("GET", path)
        assert status == 200 and headers["Content-Type"].startswith("image/")
        assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) is not None
        assert headers["X-Content-Type-Options"] == "nosniff"
    client.call("GET", f"{scan}/tile/0/99/0", status=404)


def test_the_scale_is_not_taken_from_a_file_with_two_resolutions(client, tmp_path):
    # Along a path from top to bottom, every width would be wrong by a factor of 2.
    def scale(across, down):
        path = tmp_path / f"{across}-{down}.tif"
        Image.fromarray(np.full((60, 90), across % 251, np.uint8)).save(path, dpi=(across, down))
        scan = client.upload(path)
        assert (scan["dpi_x"], scan["dpi_y"]) == (across, down)
        return client.call("POST", "/api/samples", {"scan_id": scan["id"], "name": "Sill"})["session"]["scale"]

    unknown = {"dpi": None, "source": "unknown", "confirmed": False, "metadata_dpi": None, "calibration": None}
    assert scale(600, 300) == scale(300, 600) == unknown
    assert scale(1200, 1199)["dpi"] == 1200


@pytest.mark.parametrize("bits", [8, 16])
def test_a_scan_that_another_program_has_turned_can_be_measured(client, tmp_path, bits):
    # Such a program leaves the pixels of a TIFF file as they are and sets a mark in its header.
    pixels = np.random.default_rng(1).integers(0, 256, (40, 90), np.uint8)
    turns = {
        1: lambda image: image,
        2: np.fliplr,
        3: lambda image: np.rot90(image, 2),
        4: np.flipud,
        5: np.transpose,
        6: lambda image: np.rot90(image, -1),
        7: lambda image: np.rot90(image, 2).T,
        8: np.rot90,
    }
    for mark, turned in turns.items():
        path = tmp_path / f"turned-{mark}.tif"
        stored = pixels if bits == 8 else pixels.astype(np.uint16) * 257
        Image.fromarray(stored).save(path, tiffinfo={274: mark}, dpi=(600, 600))
        upright = turned(pixels)
        height, width = upright.shape

        scan = client.upload(path)
        opened = client.call("GET", f"/api/scans/{scan['id']}")

        assert (scan["width"], scan["height"]) == (opened["width"], opened["height"]) == (width, height)
        _, _, tile = client.send("GET", f"/api/scans/{scan['id']}/tile/0/0/0")
        shown = cv2.imdecode(np.frombuffer(tile, np.uint8), cv2.IMREAD_UNCHANGED)
        assert shown.shape == upright.shape
        assert np.corrcoef(shown.ravel(), upright.ravel())[0, 1] > 0.99


# --------------------------------------------------------------------------
# Samples: saving, two windows, history and recovery


def with_marks(session: dict, positions) -> dict:
    height = session["scan"]["height"]
    path = {
        "id": "a",
        "name": "A",
        "points": [[5, height // 2], [session["scan"]["width"] - 5, height // 2]],
        "boundaries": [{"position_px": value} for value in positions],
    }
    log = [*session["log"], {"at": "2026-12-24T00:00:00Z", "action": f"{len(positions)} marks"}]
    return {**session, "paths": [path], "log": log}


def save(client: Client, session: dict, base: int, **values):
    address = f"/api/samples/{session['sample']['id']}"
    return client.call("PUT", address, {"base_revision": base, "session": session}, **values)


def test_a_change_is_on_disk_when_the_reply_arrives(client, sample):
    session = with_marks(sample["session"], [10, 30, 55])
    reply = save(client, session, 1)
    assert reply["revision"] == 2 and reply["binding"] == "verified"
    assert reply["description"]["paths"]["a"]["series"][0]["rings"] == 2
    stored = json.loads((client.folder / "sessions" / "north-sill.session.json").read_text())
    assert stored["revision"] == 2 and stored["schema_version"] == 3
    assert [mark["position_px"] for mark in stored["paths"][0]["boundaries"]] == [10, 30, 55]
    assert stored["scan"]["sha256"] == sample["scan"]["sha256"]
    assert stored["software"].startswith("dendro ")


def test_two_windows_cannot_overwrite_each_other(client, sample):
    save(client, with_marks(sample["session"], [10, 30]), 1)
    error = save(client, with_marks(sample["session"], [99, 120]), 1, status=409)
    assert error["code"] == "conflict"
    current = client.call("GET", "/api/samples/north-sill")["session"]
    assert [mark["position_px"] for mark in current["paths"][0]["boundaries"]] == [10, 30]
    save(client, with_marks(current, [99, 120]), current["revision"])


def test_parallel_saves_accept_exactly_one(client, sample):
    statuses = []

    def work(position):
        body = {"base_revision": 1, "session": with_marks(sample["session"], [position, 200])}
        statuses.append(client.send("PUT", "/api/samples/north-sill", body)[0])

    threads = [threading.Thread(target=work, args=(value,)) for value in range(10, 18)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(statuses) == [200] + [409] * 7


def test_a_second_window_is_noticed_and_forgotten_when_it_closes(client, sample):
    address = "/api/samples/north-sill/presence"
    assert client.call("POST", address, {"window": "one"})["others"] == 0
    assert client.call("POST", address, {"window": "two"})["others"] == 1
    assert client.call("POST", address, {"window": "one"})["others"] == 1
    assert client.call("POST", address, {"window": "two", "leaving": True})["others"] == 1
    assert client.call("POST", address, {"window": "one"})["others"] == 0


def test_invalid_or_foreign_measurements_are_not_saved(client, sample):
    session = sample["session"]
    for bad in ([30, 10], [10, 10], [-5, 10], [10, 99_999]):
        assert "not saved" in save(client, with_marks(session, bad), 1, status=400)["message"]
    foreign = {**session, "scan": {**session["scan"], "sha256": "b" * 64}}
    assert save(client, foreign, 1, status=409)["code"] == "scan_unavailable"
    client.call("PUT", "/api/samples/north-sill", {"session": session}, status=400)
    client.call("PUT", "/api/samples/north-sill", {"session": session, "base_revision": True}, status=400)
    assert client.call("GET", "/api/samples/north-sill")["session"]["revision"] == 1


def test_a_client_cannot_claim_that_a_scan_was_verified(client, small_scan):
    scan = client.upload(small_scan)
    old = {"schema_version": 1, "image_path": "beam.tif", "dpi": 300, "path_points": [[200, 100], [20, 100]]}
    old |= {"image_shape": [scan["height"], scan["width"]], "ring_boundaries_px": [10, 40, 80], "is_finalized": True}
    sample = client.call("POST", "/api/samples", {"scan_id": scan["id"], "name": "Old", "session": old})
    session = sample["session"]
    assert session["scan"]["binding"] == "unverified" and session["paths"][0]["reviewed"]
    assert any("older session" in point["text"] for point in sample["description"]["open_points"])

    session["scan"]["binding"] = "verified"
    assert save(client, session, 1)["binding"] == "unverified"
    session["scan"]["binding"] = "confirmed"
    assert save(client, session, 2)["binding"] == "confirmed"


def test_a_session_of_another_scan_is_refused(client, small_scan):
    scan = client.upload(small_scan)
    old = {"schema_version": 2, "image_path": "x.tif", "dpi": 300, "image_shape": [scan["height"], scan["width"]]}
    old |= {"path_points": [[200, 100], [20, 100]], "ring_boundaries_px": [10, 40], "image_sha256": "c" * 64}
    body = {"scan_id": scan["id"], "name": "Other", "session": old}
    assert "different scan" in client.call("POST", "/api/samples", body, status=409)["message"]
    old |= {"image_sha256": "", "image_shape": [500, 500]}
    client.call("POST", "/api/samples", body, status=409)
    client.call("POST", "/api/samples", {**body, "session": {"schema_version": "x"}}, status=400)
    message = client.call("POST", "/api/samples", {**body, "session": {"name": "a list"}}, status=400)["message"]
    assert message == "This session cannot be used. This file does not hold a Dendro session."
    assert client.call("GET", "/api/project")["samples"] == []


def test_an_older_session_that_names_another_file_needs_the_word_of_the_user(client, small_scan):
    scan = client.upload(small_scan)
    old = {"schema_version": 1, "image_path": "/old/rafter.tif", "dpi": 300}
    old |= {"image_shape": [scan["height"], scan["width"]], "path_points": [[200, 100], [20, 100]]}
    old["ring_boundaries_px"] = [10, 40, 80]
    body = {"scan_id": scan["id"], "name": "Rafter", "session": old}
    for answer in ({}, {"same_scan": False}, {"same_scan": "yes"}):
        error = client.call("POST", "/api/samples", {**body, **answer}, status=409)
        assert error["code"] == "other_scan_name" and "made from rafter.tif, not from beam.tif" in error["message"]
    assert client.call("GET", "/api/project")["samples"] == []

    session = client.call("POST", "/api/samples", {**body, "same_scan": True})["session"]
    assert session["scan"]["binding"] == "unverified" and session["scan"]["file_name"] == "beam.tif"

    # The user cannot answer for a scan of another size.
    old["image_shape"] = [scan["height"], scan["width"] + 1]
    error = client.call("POST", "/api/samples", {**body, "same_scan": True}, status=409)
    assert error["code"] == "scan_unavailable"


def test_earlier_versions_can_be_restored(client, sample):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    save(client, with_marks(sample["session"], [70, 80]), 2)
    versions = client.call("GET", "/api/samples/north-sill/versions")["versions"]
    assert [(item["revision"], item["marks"]) for item in versions] == [(3, 2), (2, 3), (1, 0)]

    restored = client.call("POST", "/api/samples/north-sill/restore", {"version": versions[1]["version"]})
    assert restored["session"]["revision"] == 4
    assert len(restored["session"]["paths"][0]["boundaries"]) == 3
    assert "Restored" in restored["session"]["log"][-1]["action"]
    for version in ("../../project", "999999-20260101T000000000Z", ""):
        client.call("POST", "/api/samples/north-sill/restore", {"version": version}, status=404)


def test_work_goes_on_from_an_older_file_that_the_user_put_back(client, sample):
    path = client.folder / "sessions" / "north-sill.session.json"
    history = client.folder / "sessions" / "history" / "north-sill"

    def versions():
        return client.call("GET", "/api/samples/north-sill/versions")["versions"]

    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    backup = path.read_bytes()
    for revision in range(2, 50):
        save(client, with_marks(sample["session"], [10, 30, 55, 60 + revision]), revision)
    path.write_bytes(backup)

    # The page shows the first entry as the present version.
    assert [(item["revision"], item["marks"]) for item in versions()[:2]] == [(2, 3), (50, 4)]
    session = client.call("GET", "/api/samples/north-sill")["session"]
    assert (session["revision"], len(session["paths"][0]["boundaries"])) == (2, 3)
    save(client, with_marks(session, [11, 33]), 2)
    save(client, with_marks(session, [12, 34]), 51)
    assert [(item["revision"], item["marks"]) for item in versions()[:3]] == [(52, 2), (51, 2), (50, 4)]

    path.write_bytes(b"{")
    recovered = client.call("GET", "/api/samples/north-sill")["session"]
    assert [mark["position_px"] for mark in recovered["paths"][0]["boundaries"]] == [12, 34]

    # A version that is only in this file stays in the list when the user goes back to another one.
    by_hand = json.loads(path.read_bytes())
    by_hand["sample"]["notes"] = "Changed in a text editor"
    path.write_text(json.dumps(by_hand))
    client.call("POST", "/api/samples/north-sill/restore", {"version": versions()[1]["version"]})
    assert any("Changed in a text editor" in item.read_text() for item in history.iterdir())


def test_a_damaged_session_is_recovered_from_the_history(client, sample):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    path = client.folder / "sessions" / "north-sill.session.json"
    path.write_bytes(path.read_bytes()[:200])

    reply = client.call("GET", "/api/samples/north-sill")
    assert len(reply["session"]["paths"][0]["boundaries"]) == 3
    assert "was damaged" in reply["notice"]
    assert client.call("GET", "/api/samples/north-sill")["notice"] == ""
    assert len(list((client.folder / "sessions" / "history" / "north-sill").glob("damaged-*.json"))) == 1


def test_the_project_page_tells_about_a_recovered_sample(client, sample):
    """This page opens first and loads every sample, so the recovery happens there."""
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    path = client.folder / "sessions" / "north-sill.session.json"
    path.write_bytes(path.read_bytes()[:200])
    for _ in range(2):
        (notice,) = client.call("GET", "/api/project")["notices"]
        assert notice.startswith("The saved file of North sill was damaged. The version saved ")


def test_a_damaged_sample_waits_for_its_recovery_when_the_disk_is_full(client, sample, monkeypatch):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    path = client.folder / "sessions" / "north-sill.session.json"
    path.write_bytes(damaged := path.read_bytes()[:200])

    def full(*values, **options):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("dendro.imaging.session.atomic_write_bytes", full)
        (listed,) = client.call("GET", "/api/project")["samples"]
        assert "cannot be recovered now: No space left on device" in listed["problem"]
    assert path.read_bytes() == damaged
    assert len(client.call("GET", "/api/samples/north-sill")["session"]["paths"][0]["boundaries"]) == 3


def test_a_crash_during_a_save_keeps_the_last_complete_version(client, sample, monkeypatch):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)

    def power_cut(source, target):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("dendro.imaging.session.os.replace", power_cut)
        error = save(client, with_marks(sample["session"], [70, 80]), 2, status=500)
    assert "No space left on device" in error["message"]
    reopened = start(client.folder)
    session = reopened.call("GET", "/api/samples/north-sill")["session"]
    reopened.server.shutdown()
    assert session["revision"] == 2 and len(session["paths"][0]["boundaries"]) == 3
    assert not list((client.folder / "sessions").glob(".dendro-*"))


def test_a_change_counts_as_saved_when_only_its_copy_in_the_history_fails(client, sample, monkeypatch):
    """With an error, the page would save again and take its own revision for that of another window."""
    write = atomic_write_bytes

    def full(path, data, **options):
        if "history" in Path(path).parts:
            raise OSError(28, "No space left on device")
        write(path, data, **options)

    monkeypatch.setattr("dendro.imaging.session.atomic_write_bytes", full)
    assert save(client, with_marks(sample["session"], [10, 30, 55]), 1)["revision"] == 2
    assert save(client, with_marks(sample["session"], [10, 30]), 2)["revision"] == 3
    (notice,) = client.call("GET", "/api/project")["notices"]
    assert notice == (
        "The changes of North sill are saved, but the list of earlier versions is not complete: "
        "No space left on device."
    )


def test_a_change_waits_while_the_project_folder_is_out_of_reach(client, sample, tmp_path):
    """The page tries again after an answer of 500 or more. After any other error it asks for an undo."""
    session = with_marks(sample["session"], [10, 30, 55])
    client.folder.rename(tmp_path / "unplugged")
    error = save(client, session, 1, status=503)
    assert error["code"] == "project_unavailable" and "Connect its disk" in error["message"]
    client.call("GET", "/api/project", status=503)
    assert not client.folder.exists()
    (tmp_path / "unplugged").rename(client.folder)
    assert save(client, session, 1)["revision"] == 2


def test_a_new_run_opens_the_project_as_it_was(client, sample, tmp_path):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    client.call("PUT", "/api/project", {"name": "Old house", "place": {"name": "Walpole"}, "years": {"from": 1700, "to": 1800}})
    copy = tmp_path / "backup"
    shutil.copytree(client.folder, copy)
    other = start(copy)
    project = other.call("GET", "/api/project")
    assert project["name"] == "Old house" and project["years"] == {"from": 1700, "to": 1800}
    assert [(item["name"], item["rings"], item["scan_available"]) for item in project["samples"]] == [("North sill", 2, True)]
    other.call("GET", f"/api/scans/{sample['scan']['id']}")
    other.server.shutdown()


def test_a_damaged_project_file_does_not_lose_samples(client, sample, tmp_path):
    (client.folder / "project.json").write_text("{broken")
    other = start(client.folder)
    project = other.call("GET", "/api/project")
    other.server.shutdown()
    assert [item["name"] for item in project["samples"]] == ["North sill"]
    assert project["samples"][0]["scan_available"]
    assert "could not be read" in project["notices"][0]
    assert len(list(client.folder.glob("project.damaged-*.json"))) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"years": None}, "The possible years in project.json could not be used."),
        ({"years": {"from": "1600", "to": 1900}}, "The possible years in project.json could not be used."),
        ({"place": {"name": "Barn", "latitude": 43.1}}, "The place in project.json could not be used."),
        ({"place": None}, "The place in project.json could not be used."),
        ({"name": 5}, "The project name in project.json could not be used."),
    ],
)
def test_settings_that_were_changed_by_hand_are_checked(client, sample, change, message):
    file = client.folder / "project.json"
    settings = {"name": "Barn", "place": {"name": "Keene", "latitude": 42.9, "longitude": -72.3}, "years": {"from": 1700, "to": 1800}}
    file.write_text(json.dumps({**json.loads(file.read_bytes()), **settings, **change}))
    project = Project(client.folder)
    usual = {"name": "house", "place": DEFAULT_PLACE, "years": DEFAULT_YEARS}
    assert project.settings == {key: usual[key] if key in change else value for key, value in settings.items()}
    (notice,) = project.notices
    assert notice.startswith(message)
    assert len(project.scans()) == 1


def test_a_folder_with_a_very_long_name_can_be_a_project(tmp_path):
    folder = tmp_path / ("Old house " * 20)
    for _ in range(2):
        project = Project(folder)
        assert project.notices == [] and project.settings["name"] == ("Old house " * 12).strip()


@pytest.mark.parametrize("key", ["file_name", "path", "sha256", "dpi_x"])
def test_a_scan_that_cannot_be_read_from_the_project_file_is_named(client, sample, key):
    file = client.folder / "project.json"
    data = json.loads(file.read_bytes())
    del data["scans"][0][key]
    file.write_text(json.dumps(data))
    project = Project(client.folder)
    assert project.notices == ["One scan in project.json could not be read. Add the same files again."]
    assert [item["path"] for item in project.unlisted_images()] == ["scans/beam.tif"]
    assert project.add_unlisted("scans/beam.tif")["id"] == sample["scan"]["id"]


def test_one_damaged_sample_does_not_hide_the_others(client, sample):
    other = client.call("POST", "/api/samples", {"scan_id": sample["scan"]["id"], "name": "Post"})
    folder = client.folder / "sessions"
    (folder / "post.session.json").write_text("{")
    for path in (folder / "history" / "post").iterdir():
        path.write_text("{")
    listed = {item["id"]: item for item in client.call("GET", "/api/project")["samples"]}
    assert other["session"]["sample"]["id"] == "post"
    assert "cannot be opened" in listed["post"]["problem"] and listed["north-sill"]["name"] == "North sill"


def test_history_is_thinned_and_keeps_old_days(client, sample, monkeypatch):
    project = client.workbench.project
    history = client.folder / "sessions" / "history" / "north-sill"
    for path in history.iterdir():
        path.unlink()
    for day in (1, 2):
        for hour in range(5):
            (history / f"{day * 10 + hour:06d}-202601{day:02d}T{hour:02d}0000000Z.json").write_text("{}")
    for index in range(60):
        (history / f"{index + 100:06d}-20260301T10{index:02d}00000Z.json").write_text("{}")
    project._thin(history)
    left = sorted(path.stem[7:15] for path in history.iterdir())
    assert left == ["20260101", "20260102"] + ["20260301"] * 41


def test_a_removed_sample_is_kept_on_disk(client, sample):
    save(client, with_marks(sample["session"], [10, 30]), 1)
    client.call("POST", "/api/samples/north-sill/remove", {})
    assert client.call("GET", "/api/project")["samples"] == []
    client.call("GET", "/api/samples/north-sill", status=404)
    kept = client.folder / "sessions" / "removed" / "north-sill"
    assert (kept / "north-sill.session.json").exists() and len(list((kept / "north-sill").iterdir())) == 2
    again = client.call("POST", "/api/samples", {"scan_id": sample["scan"]["id"], "name": "North sill"})
    assert again["session"]["sample"]["id"] == "north-sill-2"


def test_a_sample_that_was_put_back_can_be_taken_out_again(client, sample):
    save(client, with_marks(sample["session"], [10, 30]), 1)
    client.call("POST", "/api/samples/north-sill/remove", {})
    folder = client.folder / "sessions"
    file = "north-sill.session.json"
    (folder / "removed" / "north-sill" / file).rename(folder / file)
    save(client, with_marks(sample["session"], [10, 30, 55]), 2)
    client.call("POST", "/api/samples/north-sill/remove", {})
    assert client.call("GET", "/api/project")["samples"] == []
    (kept,) = (folder / "removed").glob(f"*/{file}")
    assert len(json.loads(kept.read_bytes())["paths"][0]["boundaries"]) == 3
    assert len(list((folder / "removed" / "north-sill" / "north-sill").iterdir())) == 2


def test_a_new_sample_gets_nothing_from_one_that_was_deleted_by_hand(client, sample):
    save(client, with_marks(sample["session"], [10, 30]), 1)
    folder = client.folder / "sessions"
    (folder / "post.dating.json").write_text("{}")
    (folder / "north-sill.session.json").unlink()
    body = {"scan_id": sample["scan"]["id"], "name": "North sill"}
    assert client.call("POST", "/api/samples", body)["session"]["sample"]["id"] == "north-sill-2"
    assert len(client.call("GET", "/api/samples/north-sill-2/versions")["versions"]) == 1
    assert client.call("POST", "/api/samples", {**body, "name": "Post"})["session"]["sample"]["id"] == "post-2"


def test_a_version_of_another_scan_is_refused(client, sample):
    """The user can copy a session file or a history folder from another project."""
    save(client, with_marks(sample["session"], [10, 30]), 1)
    path = client.folder / "sessions" / "north-sill.session.json"
    other = json.loads(path.read_bytes())
    other["scan"] |= {"sha256": "b" * 64, "file_name": "other.tif"}
    path.write_text(json.dumps(other))
    versions = client.call("GET", "/api/samples/north-sill/versions")["versions"]
    address = "/api/samples/north-sill/restore"
    assert "different scan" in client.call("POST", address, {"version": versions[1]["version"]}, status=409)["message"]
    assert client.call("GET", "/api/samples/north-sill")["session"]["scan"]["file_name"] == "other.tif"


def test_a_session_from_a_newer_program_is_left_alone(client, sample):
    path = client.folder / "sessions" / "north-sill.session.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "schema_version": 9}))
    before = path.read_bytes()
    assert "newer version of Dendro" in client.call("GET", "/api/samples/north-sill", status=400)["message"]
    assert path.read_bytes() == before


def test_project_settings_are_checked(client):
    good = {"name": "House", "place": {"name": "", "latitude": 43.1, "longitude": -72.4}, "years": {"from": 1700, "to": 1800}}
    assert client.call("PUT", "/api/project", good)["place"]["latitude"] == 43.1
    for bad in (
        {**good, "name": " "},
        {**good, "years": {"from": 1800, "to": 1700}},
        {**good, "years": {"from": 1700.5, "to": 1800}},
        {**good, "place": {"name": "", "latitude": 143, "longitude": 0}},
        {**good, "place": {"name": "", "latitude": 43, "longitude": None}},
        {},
    ):
        client.call("PUT", "/api/project", bad, status=400)
    assert client.call("GET", "/api/project")["years"] == {"from": 1700, "to": 1800}


# --------------------------------------------------------------------------
# Dating and files


@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> DatingEngine:
    """Ten synthetic sites around the house."""
    file = tmp_path_factory.mktemp("bank") / "test.npz"
    World(seed=1).bank.save(file)
    return DatingEngine(file)


@pytest.fixture
def house(tmp_path, engine):
    """A project with references. Its place and years fit them."""
    client = start(tmp_path / "house", engine)
    place = {"name": "", "latitude": PLACE[0], "longitude": PLACE[1]}
    client.call("PUT", "/api/project", {"name": "House", "place": place, "years": {"from": 1650, "to": 1900}})
    yield client
    client.server.shutdown()
    client.server.server_close()


@pytest.fixture(scope="module")
def blank_scan(tmp_path_factory) -> Path:
    """A long gray scan. Tests that need only marks do not need wood."""
    path = tmp_path_factory.mktemp("blank") / "blank.tif"
    tags = [cv2.IMWRITE_TIFF_RESUNIT, 2, cv2.IMWRITE_TIFF_XDPI, 254, cv2.IMWRITE_TIFF_YDPI, 254]
    assert cv2.imwrite(str(path), np.full((300, 3000), 30_000, dtype=np.uint16), tags)
    return path


def path_on(points, positions, *, path_id="a", **values) -> dict:
    """A path that a person has checked."""
    return {
        "id": path_id,
        "name": path_id.upper(),
        "points": points,
        "direction_confirmed": True,
        "reviewed": True,
        "last_rings_checked": True,
        "boundaries": [value if isinstance(value, dict) else {"position_px": float(value)} for value in positions],
        "edge": {"outer_edge": "bark", "last_ring_complete": "yes", "pith": "no"},
        **values,
    }


def measure(client: Client, scan: Path, name: str, *rows, wood="TSCA", **values) -> str:
    """Add a sample with one path for each row of ring widths in mm. Return its identifier."""
    entry = client.upload(scan)
    session = client.call("POST", "/api/samples", {"scan_id": entry["id"], "name": name})["session"]
    session["sample"]["wood"] = wood
    session["scale"]["confirmed"] = True
    session["paths"] = [
        # Each path ends at its last mark, as after a look at the wood outside it.
        path_on([[0, 20 + 210 * index], [positions_of(row)[-1], 20 + 210 * index]], positions_of(row), path_id="ab"[index], **values)
        for index, row in enumerate(rows)
    ]
    save(client, session, 1)
    return session["sample"]["id"]


def date_request(**values) -> dict:
    return {
        "without": [],
        "species": "TSCA",
        "latitude": PLACE[0],
        "longitude": PLACE[1],
        "year_from": 1650,
        "year_to": 1900,
        "ring_count": None,
        **values,
    }


def date(client: Client, sample_id: str, **values) -> dict:
    job = client.finish(client.call("POST", f"/api/samples/{sample_id}/date", date_request(**values))["job"])
    assert job["state"] == "done", job
    return client.call("GET", f"/api/samples/{sample_id}")["description"]["dating"]


def test_scan_to_report_gives_the_true_year(tmp_path, house):
    """The complete job: three scans, marks on two paths, one series, a date, the building and the report."""
    world = World(seed=1)
    truth = 0.6 * world.tree(1787, 130)
    scan = make_scan(truth, dpi=600, height=1000, color=False, crack_ring=60, pinched_ring=100)
    entry = house.upload(write_scan(tmp_path / "north-sill.tif", scan))
    session = house.call("POST", "/api/samples", {"scan_id": entry["id"], "name": "North sill"})["session"]
    assert session["scale"] == {
        "dpi": 600, "source": "metadata", "confirmed": False, "metadata_dpi": 600, "calibration": None,
    }  # fmt: skip

    # Detection gives a start. The user then corrects it, which here means the true positions.
    settings = {"sensitivity": 0.5, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10}
    body = {"points": scan.path_a.points, "dpi": 600, **settings}
    found = house.call("POST", f"/api/scans/{entry['id']}/detect", body)
    assert len(found["boundaries"]) > 0.6 * len(truth)
    crack = scan.path_a.crack_px
    marks = [value for value in scan.path_a.boundaries_px if not crack[0] - 1 < value < crack[1] + 1]
    hidden = len(scan.path_a.boundaries_px) - len(marks)
    gap = {"start_px": crack[0], "end_px": crack[1], "rings": 1 + hidden}
    # Ring 100 is absent on path B, so both of its marks lie at the same place.
    other = [float(value) for value in scan.path_b.boundaries_px]
    other[99:101] = [{"position_px": other[99], "absent": 1}]
    session["scale"]["confirmed"] = True
    session["sample"]["wood"] = "TSCA"
    session["paths"] = [
        path_on(scan.path_a.points, marks, gaps=[gap]),
        path_on(scan.path_b.points, other, path_id="b"),
    ]
    saved = save(house, session, 1)["description"]
    (series,) = saved["paths"]["a"]["series"]
    assert (series["rings"], series["missing"]) == (len(truth), 1 + hidden)
    assert (saved["paths"]["b"]["series"][0]["rings"], saved["paths"]["b"]["series"][0]["absent"]) == (len(truth), 1)
    assert [(pair["status"], pair["offset"]) for pair in saved["comparisons"]] == [("agree", 0)]
    assert (saved["combined"]["rings"], saved["combined"]["ring_count"]) == (len(truth), "verified")
    assert saved["open_points"] == []

    dated = date(house, "north-sill")
    assert (dated["label"], dated["year_text"]) == ("Dated", "1787")
    assert dated["result"]["probability"] > 0.99 and [item["name"] for item in dated["used"]] == ["A", "B"]
    assert dated["meaning"]["headline"] == "Cut between autumn 1787 and spring 1788"

    # Two more timbers: a shorter one from the same building, and one from somewhere else.
    post = 0.6 * world.tree(1785, 70)
    for name, widths in (("Post", post), ("Stray", pattern(60, seed=5))):
        wood = make_scan(widths, dpi=600, height=300, color=False)
        item = house.upload(write_scan(tmp_path / f"{name}.tif", wood))
        part = house.call("POST", "/api/samples", {"scan_id": item["id"], "name": name})["session"]
        part["scale"]["confirmed"] = True
        part["sample"]["wood"] = "TSCA"
        part["paths"] = [path_on(wood.path_a.points, wood.path_a.boundaries_px)]
        save(house, part, 1)
    assert house.finish(house.call("POST", "/api/building", {})["job"])["state"] == "done"
    building = house.call("GET", "/api/building")
    rows = {row["name"]: row for row in building["rows"]}
    assert {name: row["result"]["outer_ring_year"] for name, row in rows.items()} == {
        "North sill": 1787, "Post": 1785, "Stray": None,
    }  # fmt: skip
    assert rows["Post"]["supported_by"] == ["North sill"] and rows["Stray"]["supported_by"] == []
    (match,) = building["matches"]
    assert match["text"] == "North sill ends 2 years after Post, give or take two years."

    files = {}
    for kind in ("report", "csv", "tucson", "session"):
        for item in house.call("POST", "/api/samples/north-sill/export", {"kind": kind})["files"]:
            assert (house.folder / item["file"]).is_file()
            status, headers, data = house.send("GET", item["download"], token=False)
            assert status == 200 and "attachment" in headers["Content-Disposition"]
            files[Path(item["file"]).name] = (item, data.decode())
    assert set(files) == {
        "north-sill.html", "north-sill-a.csv", "north-sill-b.csv", "north-sill-average.csv",
        "north-sill.rwl", "north-sill.session.json",
    }  # fmt: skip
    status, headers, page = house.send("GET", files["north-sill.html"][0]["view"], token=False)
    assert status == 200 and "script-src" not in headers["Content-Security-Policy"]
    assert headers["Content-Security-Policy"].startswith("default-src 'none'")
    text = page.decode()
    for part in (
        "Cut between autumn 1787 and spring 1788",
        "average of paths A and B, 130 rings in all",
        "Dated together with 2 other timbers of the building. Post supports this date.",
        "Other timbers of the building",
    ):
        assert part in text, part
    assert "<script" not in text

    assert files["north-sill-a.csv"][1].splitlines()[-1].startswith(f"{len(truth)},1787,")
    assert files["north-sill-average.csv"][1].splitlines()[-1].startswith(f"{len(truth)},1787,")
    widths = load_measurement_values(house.folder / files["north-sill-a.csv"][0]["file"])
    known = np.isfinite(widths)
    np.testing.assert_allclose(widths[known], truth[known], atol=0.05)
    samples = {item["name"]: item["dating"] for item in house.call("GET", "/api/project")["samples"]}
    assert samples["North sill"]["headline"] == "Cut between autumn 1787 and spring 1788"
    assert (samples["Stray"]["status"], samples["Stray"]["label"]) == ("undated", "No date")


def test_the_ring_under_the_bark_counts_for_the_cutting_year(tmp_path, house):
    """The detector finds edges between two rings, so the outer edge of the last ring has no mark at first."""
    scan = make_scan(0.6 * World(seed=1).tree(1787, 130), dpi=600, height=400, color=False)
    entry = house.upload(write_scan(tmp_path / "sill.tif", scan))
    session = house.call("POST", "/api/samples", {"scan_id": entry["id"], "name": "Sill"})["session"]
    detection = house.call("GET", f"/api/scans/{entry['id']}")["detection"]
    line = scan.path_a.points  # It ends where the wood ends.
    found = house.call("POST", f"/api/scans/{entry['id']}/detect", {"points": line, "dpi": 600, **detection})
    marks = [{**mark, "source": "detected"} for mark in found["boundaries"]]
    session["scale"]["confirmed"] = True
    revision = session["revision"]

    def result(*more, **edge):
        nonlocal revision
        path = path_on(line, [*marks, *more])
        path["edge"] |= edge
        saved = save(house, {**session, "paths": [path]}, revision)
        revision = saved["revision"]
        last_ring = [point["text"] for point in saved["description"]["open_points"] if point.get("last_ring")]
        dated = date(house, "sill", ring_count="verified")
        rings = dated["settings"]["rings"]
        return rings, last_ring, dated["result"]["outer_ring_year"], dated["meaning"]["headline"]

    rings, (warning,), year, headline = result()
    # The bark is recorded, but the year of cutting would be wrong by one. So the page does not name it yet.
    assert (rings, year, headline) == (129, 1786, "Not cut before 1786")
    assert "the date will be one year too early" in warning
    # The step Outer edge adds a mark at the end of the path.
    edge = {"position_px": path_length_px(line)}
    assert result(edge) == (130, [], 1787, "Cut between autumn 1787 and spring 1788")
    # A ring that was still growing is too narrow to compare, but its year counts.
    assert result(edge, last_ring_complete="no") == (129, [], 1786, "Cut during the growing season of 1787")


def test_an_absent_ring_near_the_bark_keeps_every_year_right(house, blank_scan):
    """The last ring of 1787 was still growing. The ring of 1786 left no wood on this path."""
    tree = 0.6 * World(seed=1).tree(1787, 130)
    marks = [{"position_px": value} for value in positions_of(np.delete(tree, -2))]
    marks[-2]["absent"] = 1
    edge = {"outer_edge": "bark", "last_ring_complete": "no"}
    name = measure(house, blank_scan, "Sill", np.delete(tree, -2), boundaries=marks, edge=edge)
    dated = date(house, name, ring_count="verified")

    assert (dated["year_text"], dated["meaning"]["headline"]) == ("1785", "Cut during the growing season of 1787")
    files = house.call("POST", f"/api/samples/{name}/export", {"kind": "csv"})["files"]
    rows = (house.folder / files[0]["file"]).read_text().splitlines()
    assert rows[1].startswith("1,1658,") and rows[-1].startswith("128,1785,")


def test_dating_requests_are_checked(house, blank_scan):
    measure(house, blank_scan, "Sill", pattern(40))
    address = "/api/samples/sill/date"
    for bad in (
        {"without": "a"},
        {"without": ["a"]},
        {"ring_count": "sure"},
        {"species": "../x"},
        {"species": "diffuse-porous"},  # No reference is maple, birch or beech.
        {"year_from": 1900, "year_to": 1650},
        {"year_from": None},
        {"latitude": 99},
        {"longitude": None},
    ):
        assert house.call("POST", address, date_request(**bad), status=400)["code"] == "invalid", bad


def test_the_place_the_wood_and_the_ring_count_are_kept_with_the_result(house, blank_scan):
    tree = 0.6 * World(seed=1).tree(1787, 130)
    measure(house, blank_scan, "Sill", tree, wood="")
    dated = date(house, "sill", species="conifer", latitude=None, longitude=None, ring_count="verified")
    assert dated["settings"] == {
        "rings": 130, "species": "conifer", "location": None, "year_from": 1650, "year_to": 1900,
        "ring_count": "verified", "by_hand": True, "without": [],
    }  # fmt: skip
    assert dated["result"]["outer_ring_year"] == 1787 and dated["likely_wood"][0]["name"] == "Eastern hemlock"


def test_without_references_a_sample_can_be_measured_but_not_dated(client, blank_scan):
    measure(client, blank_scan, "Sill", pattern(40))
    measure(client, blank_scan, "Post", pattern(40, seed=2))
    described = client.call("GET", "/api/references")
    assert described["count"] == 0 and "no-bank.npz is not a readable reference bank" in described["problem"]
    client.call("PUT", "/api/project", {"name": "House", "place": {"name": "", "latitude": 43, "longitude": -72}, "years": {"from": 1650, "to": 1900}})
    for address in ("/api/samples/sill/date", "/api/building"):
        error = client.call("POST", address, date_request(), status=409)
        assert error["code"] == "no_references" and error["message"] == described["problem"]


def test_references_are_described(house, engine):
    described = house.call("GET", "/api/references")
    bank = engine.model.bank
    assert (described["count"], described["version"], described["problem"]) == (len(bank.sites), bank.version, "")
    assert described["first_year"] == min(site.first_year for site in bank.sites)
    assert described["file"] == str(engine.bank_file)
    hemlocks = sum(site.species == "TSCA" for site in bank.sites)
    assert {"value": "TSCA", "name": "Eastern hemlock", "count": hemlocks} in described["wood"][0]["choices"]


def test_a_date_with_another_layout_does_not_close_the_project(house, blank_scan):
    measure(house, blank_scan, "Sill", 0.6 * World(seed=1).tree(1787, 130))
    assert date(house, "sill")["result"]["outer_ring_year"] == 1787
    path = house.folder / "sessions" / "sill.dating.json"
    good = json.loads(path.read_bytes())
    without_checks = {key: value for key, value in good["result"].items() if key != "rings_to_check"}
    for text in (
        json.dumps({**good, "result": without_checks}),
        json.dumps({**good, "used": None}),
        json.dumps({**good, "settings": []}),
        json.dumps({"used": []}),
        "{",
    ):
        path.write_text(text)
        (listed,) = house.call("GET", "/api/project")["samples"]
        assert listed["rings"] == 130 and listed["dating"] is None
        assert house.call("GET", "/api/samples/sill")["description"]["dating"] is None
    assert date(house, "sill")["result"]["outer_ring_year"] == 1787


def test_charts_are_drawn_for_a_dated_sample(house, blank_scan):
    tree = 0.6 * World(seed=1).tree(1787, 130)
    measure(house, blank_scan, "Sill", tree, tree[:-4])
    chart = "/api/samples/sill/chart"
    house.call("GET", f"{chart}/probability", status=404)
    date(house, "sill")
    for name in ("pair?first=a&second=b&shift=-4&width=1200", "shifts?first=a&second=b&shift=-4&middle=-4", "probability", "curve"):
        status, headers, data = house.send("GET", f"{chart}/{name}")
        assert status == 200 and data.startswith(b"<svg") and headers["Content-Type"] == "image/svg+xml", name
    house.call("GET", f"{chart}/pair?first=a&second=c", status=404)
    house.call("GET", f"{chart}/pair?first=a&second=b&width=x", status=400)
    house.call("GET", f"{chart}/unknown", status=404)


def test_the_user_can_leave_a_path_out_of_the_common_series(house, blank_scan):
    tree = 0.6 * World(seed=1).tree(1787, 130)
    measure(house, blank_scan, "Sill", tree, tree[:-4])
    both = house.call("GET", "/api/samples/sill/combined")
    one = house.call("GET", "/api/samples/sill/combined?without=a")
    assert [(item["key"], item["used"]) for item in both["series"]] == [("a", True), ("b", True)]
    assert [(item["key"], item["role"]) for item in one["series"]] == [("a", "off"), ("b", "reference")]
    assert (both["rings"], one["rings"]) == (130, 126)
    dated = date(house, "sill", without=["a"])
    assert dated["result"]["outer_ring_year"] == 1783 and dated["settings"]["without"] == ["a"]
    # The joint calculation respects this choice.
    measure(house, blank_scan, "Post", 0.6 * World(seed=1).tree(1785, 70))
    house.finish(house.call("POST", "/api/building", {})["job"])
    (sill,) = [row for row in house.call("GET", "/api/building")["rows"] if row["name"] == "Sill"]
    assert sill["settings"]["without"] == ["a"] and sill["result"]["outer_ring_year"] == 1783


def test_all_timbers_are_dated_together(house, blank_scan):
    world = World(seed=1)
    sill, post = 0.6 * world.tree(1787, 130), 0.6 * world.tree(1785, 70)
    measure(house, blank_scan, "Sill", sill)
    assert "at least two" in house.call("POST", "/api/building", {}, status=400)["message"]
    measure(house, blank_scan, "Post", post)
    measure(house, blank_scan, "Peg", pattern(12))
    empty = house.call("POST", "/api/samples", {"scan_id": house.upload(blank_scan)["id"], "name": "Door"})["session"]
    twin = measure(house, blank_scan, "Post", post)
    assert "2 samples have the name Post" in house.call("POST", "/api/building", {}, status=400)["message"]
    house.call("POST", f"/api/samples/{twin}/remove", {})
    assert house.call("GET", "/api/building")["at"] is None

    job = house.call("POST", "/api/building", {})["job"]
    assert house.finish(job)["state"] == "done"
    building = house.call("GET", "/api/building")
    assert building["job"] is None and building["warnings"] == []
    assert building["left_out"] == [{"name": "Door", "reason": "It has no measured rings."}]
    rows = {row["name"]: row for row in building["rows"]}
    assert [(name, row["year_text"][:4], row["replaced"]) for name, row in rows.items()] == [
        ("Peg", "No d", False), ("Post", "1785", False), ("Sill", "1787", False),
    ]  # fmt: skip
    assert "20 measured rings" in rows["Peg"]["result"]["warnings"][0]
    assert rows["Post"]["result"]["alone"]["year"] == 1785 and rows["Post"]["supported_by"] == ["Sill"]

    # Each sample keeps its part of the joint result.
    own = house.call("GET", "/api/samples/post")["description"]["dating"]
    assert own["at"] == rows["Post"]["at"] and own["company"]["matches"][0]["text"].startswith("Sill ")
    # A new name shows everywhere, and a date of one sample alone replaces its joint date.
    session = house.call("GET", "/api/samples/sill")["session"]
    session["sample"]["name"] = "North sill"
    save(house, session, session["revision"])
    date(house, "post")
    building = house.call("GET", "/api/building")
    rows = {row["name"]: row for row in building["rows"]}
    assert (rows["Post"]["replaced"], rows["North sill"]["replaced"]) == (True, False)
    assert rows["Post"]["supported_by"] == ["North sill"] and "North sill" in building["matches"][0]["text"]
    assert house.call("GET", "/api/samples/post")["description"]["dating"]["company"] is None
    # A sample that was taken out of the project leaves the table.
    house.call("POST", "/api/samples/sill/remove", {})
    building = house.call("GET", "/api/building")
    assert [row["name"] for row in building["rows"]] == ["Peg", "Post"] and building["matches"] == []
    assert empty["sample"]["id"] == "door"


def test_the_building_page_opens_when_a_file_behind_it_is_damaged(house, blank_scan):
    measure(house, blank_scan, "Sill", 0.6 * World(seed=1).tree(1787, 130))
    measure(house, blank_scan, "Post", 0.6 * World(seed=1).tree(1785, 70))
    house.finish(house.call("POST", "/api/building", {})["job"])
    folder = house.folder / "sessions"
    for path in (folder / "post.session.json", *(folder / "history" / "post").iterdir()):
        path.write_text("{")
    building = house.call("GET", "/api/building")
    assert [row["name"] for row in building["rows"]] == ["Sill"] and building["matches"] == []
    assert building["left_out"] == [{"name": "Post", "reason": "Its file cannot be read."}]

    (house.folder / "building-date.json").write_text("{")
    building = house.call("GET", "/api/building")
    assert building["at"] is None and building["problem"].startswith("The last result cannot be read.")


def test_a_result_of_another_version_is_not_shown_and_the_page_says_so(house, blank_scan):
    """A part of a joint result would hide the other timbers without a word."""
    measure(house, blank_scan, "Sill", 0.6 * World(seed=1).tree(1787, 130))
    measure(house, blank_scan, "Post", 0.6 * World(seed=1).tree(1785, 70))
    house.finish(house.call("POST", "/api/building", {})["job"])
    good = house.call("GET", "/api/building")
    assert good["problem"] == "" and len(good["rows"]) == 2
    assert house.call("GET", "/api/samples/sill")["description"]["dating_problem"] == ""

    joint, own = house.folder / "building-date.json", house.folder / "sessions" / "sill.dating.json"
    stored, dated = json.loads(joint.read_text()), json.loads(own.read_text())
    for match in (*stored["rows"][1]["together"]["matches"], *dated["together"]["matches"]):
        del match["status"]
    joint.write_text(json.dumps(stored))
    own.write_text(json.dumps(dated))
    building = house.call("GET", "/api/building")
    assert building["rows"] == [] and building["at"] is None
    assert building["problem"] == (
        "The last result cannot be read. Another version of the program may have written it. Date all timbers again."
    )
    sill = house.call("GET", "/api/samples/sill")["description"]
    assert sill["dating"] is None and sill["dating_problem"].endswith("Date the sample again.")


def test_timbers_of_one_tree_are_named_with_the_building_and_with_each_sample(house, blank_scan):
    tree = 0.6 * World(seed=1).tree(1787, 130)
    measure(house, blank_scan, "Sill", tree)
    measure(house, blank_scan, "Plate", tree * np.random.default_rng(3).normal(1, 0.05, len(tree)))
    house.finish(house.call("POST", "/api/building", {})["job"])
    (warning,) = house.call("GET", "/api/building")["warnings"]
    assert "probably come from one tree" in warning
    for name in ("sill", "plate"):
        dated = house.call("GET", f"/api/samples/{name}")["description"]["dating"]
        assert dated["company"]["warnings"] == [warning]


def test_the_building_needs_a_place_and_known_wood(house, blank_scan):
    measure(house, blank_scan, "Sill", pattern(40))
    measure(house, blank_scan, "Post", pattern(40, seed=2), wood="driftwood")
    error = house.call("POST", "/api/building", {}, status=400)["message"]
    assert error.startswith("Post: Unknown species")
    house.call("PUT", "/api/project", {"name": "House", "place": {"name": ""}, "years": {"from": 1650, "to": 1900}})
    assert "latitude and longitude of the building" in house.call("POST", "/api/building", {}, status=400)["message"]


def test_a_running_joint_calculation_is_found_again(house, blank_scan, monkeypatch):
    """The user can leave the building page during a long run and come back to it."""
    measure(house, blank_scan, "Sill", pattern(40))
    measure(house, blank_scan, "Post", pattern(40, seed=2))
    go_on, really = threading.Event(), dating.date_building

    def slow(*timbers, **options):
        go_on.wait(20)
        return really(*timbers, **options)

    monkeypatch.setattr(dating, "date_building", slow)
    job = house.call("POST", "/api/building", {})["job"]
    try:
        assert house.call("GET", "/api/building")["job"] == job
    finally:
        go_on.set()
    assert house.finish(job)["state"] == "done"
    assert house.call("GET", "/api/building")["job"] is None


def test_a_failed_calculation_is_reported_in_words(house, blank_scan, monkeypatch, capfd):
    measure(house, blank_scan, "Sill", pattern(40))

    def fail(*values, **options):
        raise RuntimeError("The memory is full")

    monkeypatch.setattr(dating, "date_series", fail)
    job = house.finish(house.call("POST", "/api/samples/sill/date", date_request())["job"])
    assert (job["state"], job["message"]) == ("failed", "The memory is full.")
    assert "RuntimeError" in capfd.readouterr().err  # The terminal shows where it failed.
    assert house.call("GET", "/api/jobs/unknown", status=404)


def test_an_export_replaces_the_files_that_no_longer_hold(house, blank_scan):
    """Old years next to new ring numbers would look valid. Files of other samples stay."""
    tree = 0.6 * World(seed=1).tree(1787, 130)
    name = measure(house, blank_scan, "Sill", tree, 1.1 * tree)
    assert measure(house, blank_scan, "Sill average", pattern(40)) == "sill-average"
    folder = house.folder / "measurements"

    def files(sample, kind):
        return {Path(item["file"]).name for item in house.call("POST", f"/api/samples/{sample}/export", {"kind": kind})["files"]}

    def kept():
        return {path.name for path in folder.iterdir()}

    others = files("sill-average", "csv") | files("sill-average", "tucson")
    assert others == {"sill-average-a.csv", "sill-average-ring-numbers.rwl"}
    assert files(name, "tucson") == {"sill-ring-numbers.rwl"}
    date(house, name)
    assert files(name, "tucson") == {"sill.rwl"} and kept() == {"sill.rwl", *others}
    assert files(name, "csv") == {"sill-a.csv", "sill-b.csv", "sill-average.csv"}

    # A correction takes the years back, and without path B there is no average.
    session = house.call("GET", f"/api/samples/{name}")["session"]
    session["paths"] = session["paths"][:1]
    del session["paths"][0]["boundaries"][60]
    save(house, session, session["revision"])
    assert files(name, "tucson") == {"sill-ring-numbers.rwl"} and files(name, "csv") == {"sill-a.csv"}
    assert kept() == {"sill-ring-numbers.rwl", "sill-a.csv", "sill-b.csv", *others}


def test_exports_without_rings_are_refused(client, sample):
    assert "no measured rings" in client.call(
        "POST", "/api/samples/north-sill/export", {"kind": "csv"}, status=400
    )["message"]
    client.call("POST", "/api/samples/north-sill/export", {"kind": "exe"}, status=400)


# --------------------------------------------------------------------------
# The command


# The server ends by itself after this time, so a test run that is killed cannot leave one behind.
SERVER_SECONDS = 120
COMMAND = f"""
import os, signal, threading
signal.signal(signal.SIGINT, signal.default_int_handler)  # A shell switches it off for background jobs.
limit = threading.Timer({SERVER_SECONDS}, os._exit, (3,))
limit.daemon = True
limit.start()
from dendro.cli.main import cli
cli()
"""


@pytest.fixture
def run_command(tmp_path):
    """Start ``dendro workbench`` and end every process when the test ends, whatever happens."""
    started: list[subprocess.Popen] = []

    def run(folder: Path, *options: str) -> subprocess.Popen:
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1", "BROWSER": "false"}
        process = subprocess.Popen(
            [sys.executable, "-c", COMMAND, "workbench", str(folder), "--no-browser", *options],
            cwd=tmp_path,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        started.append(process)
        return process

    try:
        yield run
    finally:
        for process in started:
            process.terminate()
        for process in started:
            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()


def free_port() -> int:
    with socket.socket() as found:
        found.bind(("127.0.0.1", 0))
        return found.getsockname()[1]


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX signals")
def test_the_command_serves_a_project_and_a_second_start_finds_it(tmp_path, run_command):
    port = free_port()
    process = run_command(tmp_path / "house", "--port", str(port))
    lines = [process.stdout.readline() for _ in range(3)]
    assert str(tmp_path / "house") in lines[0]
    address = lines[1].split()[-1]
    assert address.startswith(f"http://127.0.0.1:{port}/#token=")
    run_file = tmp_path / "house" / ".workbench-run.json"
    assert run_file.stat().st_mode & 0o077 == 0

    second = run_command(tmp_path / "house")
    taken = run_command(tmp_path / "other", "--port", str(port))
    (tmp_path / "other.npz").write_bytes(b"no bank")
    wrong = run_command(tmp_path / "third", "--bank", str(tmp_path / "other.npz"))
    assert address in second.communicate(timeout=60)[0]
    assert f"Port {port} cannot be used" in taken.communicate(timeout=60)[0]
    assert taken.returncode == 1
    assert "other.npz is not a readable reference bank" in wrong.communicate(timeout=60)[0]
    assert wrong.returncode == 1 and not (tmp_path / "third").exists()

    process.send_signal(signal.SIGINT)
    rest = process.communicate(timeout=60)[0]
    assert "has stopped" in rest and process.returncode == 0
    assert not run_file.exists()


def test_a_running_workbench_is_found_whatever_the_letter_case_of_its_folder(client, tmp_path):
    """Two servers on one folder would overwrite the list of scans of each other."""
    run = {"port": client.server.server_port, "token": client.server.token}
    (client.folder / RUN_FILE).write_text(json.dumps(run))
    assert _running_address(client.folder) == client.server.url
    other = client.folder.with_name(client.folder.name.upper())
    if not other.exists():
        pytest.skip("this disk takes capitals and small letters for different names")
    assert _running_address(other) == client.server.url


def test_a_copied_project_is_not_taken_for_the_running_one(client, tmp_path):
    run = {"port": client.server.server_port, "token": client.server.token}
    (client.folder / RUN_FILE).write_text(json.dumps(run))
    shutil.copytree(client.folder, tmp_path / "copy")
    assert _running_address(tmp_path / "copy") is None


def test_the_page_can_stop_the_server(client):
    assert client.call("POST", "/api/quit", {}) == {"stopping": True}
    client.thread.join(timeout=10)
    assert not client.thread.is_alive()


def test_uploaded_and_linked_scans_keep_their_fingerprint(client, small_scan):
    assert client.upload(small_scan)["sha256"] == file_sha256(small_scan)
