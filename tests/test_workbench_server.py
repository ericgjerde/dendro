"""The workbench server: who may call it, what it stores, and the complete run from scan to report."""

from __future__ import annotations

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

from dendro.imaging.session import file_sha256
from dendro.reference.chronology_index import MANIFEST_FILENAME, ChronologyIndex
from dendro.reference.measurements import load_measurement_values
from dendro.workbench import dating
from dendro.workbench.project import Project, safe_file_name
from dendro.workbench.server import Workbench, WorkbenchServer

from .workbench_scan import ROOT, make_scan, real_widths, write_scan

REFERENCES = ROOT / "data" / "reference" / MANIFEST_FILENAME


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


def start(folder: Path, references: Path) -> Client:
    client = Client(WorkbenchServer(Workbench(Project(folder), references)))
    client.thread = threading.Thread(target=client.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    client.thread.start()
    return client


@pytest.fixture
def client(tmp_path):
    client = start(tmp_path / "house", tmp_path / "no-references")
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
        ("scan.tif", b"", "empty"),
    ],
)
def test_uploads_that_are_no_scan_leave_nothing_behind(client, name, body, message):
    error = client.call("POST", f"/api/scans?name={name}", body, status=400)
    assert message in error["message"]
    assert list((client.folder / "scans").iterdir()) == []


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
    assert 0 < info["detection"]["sensitivity"] < 1
    for path in (f"{scan}/tile/0/0/0", f"{scan}/strip/0/0/0?points=5,100;200,100", f"{scan}/thumbnail"):
        status, headers, data = client.send("GET", path)
        assert status == 200 and headers["Content-Type"].startswith("image/")
        assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) is not None
        assert headers["X-Content-Type-Options"] == "nosniff"
    client.call("GET", f"{scan}/tile/0/99/0", status=404)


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


def test_a_damaged_session_is_recovered_from_the_history(client, sample):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    path = client.folder / "sessions" / "north-sill.session.json"
    path.write_bytes(path.read_bytes()[:200])

    reply = client.call("GET", "/api/samples/north-sill")
    assert len(reply["session"]["paths"][0]["boundaries"]) == 3
    assert "was damaged" in reply["notice"]
    assert client.call("GET", "/api/samples/north-sill")["notice"] == ""
    assert len(list((client.folder / "sessions" / "history" / "north-sill").glob("damaged-*.json"))) == 1


def test_a_crash_during_a_save_keeps_the_last_complete_version(client, sample, monkeypatch):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)

    def power_cut(source, target):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr("dendro.imaging.session.os.replace", power_cut)
        error = save(client, with_marks(sample["session"], [70, 80]), 2, status=500)
    assert "No space left on device" in error["message"]
    reopened = start(client.folder, client.folder)
    session = reopened.call("GET", "/api/samples/north-sill")["session"]
    reopened.server.shutdown()
    assert session["revision"] == 2 and len(session["paths"][0]["boundaries"]) == 3
    assert not list((client.folder / "sessions").glob(".dendro-*"))


def test_a_new_run_opens_the_project_as_it_was(client, sample, tmp_path):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    client.call("PUT", "/api/project", {"name": "Old house", "place": {"name": "Walpole"}, "years": {"from": 1700, "to": 1800}})
    copy = tmp_path / "backup"
    shutil.copytree(client.folder, copy)
    other = start(copy, tmp_path)
    project = other.call("GET", "/api/project")
    assert project["name"] == "Old house" and project["years"] == {"from": 1700, "to": 1800}
    assert [(item["name"], item["rings"], item["scan_available"]) for item in project["samples"]] == [("North sill", 2, True)]
    other.call("GET", f"/api/scans/{sample['scan']['id']}")
    other.server.shutdown()


def test_a_damaged_project_file_does_not_lose_samples(client, sample, tmp_path):
    (client.folder / "project.json").write_text("{broken")
    other = start(client.folder, tmp_path)
    project = other.call("GET", "/api/project")
    other.server.shutdown()
    assert [item["name"] for item in project["samples"]] == ["North sill"]
    assert project["samples"][0]["scan_available"]
    assert "could not be read" in project["notices"][0]
    assert len(list(client.folder.glob("project.damaged-*.json"))) == 1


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
def references(tmp_path_factory) -> Path:
    """The tracked references without the site that the test timber comes from."""
    whole = tmp_path_factory.mktemp("references")
    shutil.copy(REFERENCES, whole / MANIFEST_FILENAME)
    reduced = tmp_path_factory.mktemp("references-without-vt013")
    ChronologyIndex(whole).subset_excluding(site_ids=["VT013"]).save_manifest(reduced / MANIFEST_FILENAME)
    return reduced


def date_request(**values) -> dict:
    return {
        "series": "a",
        "species": "TSCA",
        "latitude": 43.08,
        "longitude": -72.43,
        "year_from": 1600,
        "year_to": 1900,
        "ring_count": "reviewed",
        **values,
    }


def test_scan_to_report_gives_the_true_year(tmp_path, references):
    """The complete job on a scan of a real timber whose last ring grew in 1787."""
    truth = real_widths(1787, first_year=1640)
    scan = make_scan(truth, dpi=1200, height=420, color=False, crack_ring=60)
    client = start(tmp_path / "house", references)
    entry = client.upload(write_scan(tmp_path / "north-sill.tif", scan))
    session = client.call("POST", "/api/samples", {"scan_id": entry["id"], "name": "North sill"})["session"]
    assert session["scale"] == {
        "dpi": 1200, "source": "metadata", "confirmed": False, "metadata_dpi": 1200, "calibration": None,
    }  # fmt: skip

    # Detection gives a start. The user then corrects it, which here means the true positions.
    settings = {"sensitivity": 0.8, "min_ring_width_mm": 0.1, "max_ring_width_mm": 10}
    body = {"points": scan.path_a.points, "dpi": 1200, **settings}
    found = client.call("POST", f"/api/scans/{entry['id']}/detect", body)
    assert len(found["boundaries"]) > 0.6 * len(truth)
    crack = scan.path_a.crack_px
    marks = [value for value in scan.path_a.boundaries_px if not crack[0] - 1 < value < crack[1] + 1]
    hidden = len(scan.path_a.boundaries_px) - len(marks)
    session["scale"]["confirmed"] = True
    session["sample"]["wood"] = "TSCA"
    session["paths"] = [
        {
            "id": "a",
            "name": "A",
            "points": scan.path_a.points,
            "direction_confirmed": True,
            "reviewed": True,
            "boundaries": [{"position_px": float(value), "checked": True} for value in marks],
            "gaps": [{"start_px": crack[0], "end_px": crack[1], "rings": 1 + hidden}],
            "edge": {"outer_edge": "bark", "last_ring_complete": "yes", "pith": "no"},
        }
    ]
    saved = save(client, session, 1)["description"]
    (series,) = saved["paths"]["a"]["series"]
    assert series["rings"] == len(truth) and series["missing"] == 1 + hidden
    assert saved["paths"]["a"]["ring_count"] == "reviewed"
    assert saved["open_points"] == []

    job = client.finish(client.call("POST", "/api/samples/north-sill/date", date_request())["job"])
    assert job["state"] == "done"
    dated = client.call("GET", "/api/samples/north-sill")["description"]["dating"]
    assert (dated["result"]["status"], dated["result"]["outer_ring_year"]) == ("recommended", 1787)
    assert dated["meaning"]["headline"] == "Cut between autumn 1787 and spring 1788"
    assert not dated["stale"]

    files = {}
    for kind in ("report", "csv", "tucson", "session"):
        (item,) = client.call("POST", "/api/samples/north-sill/export", {"kind": kind})["files"]
        assert (client.folder / item["file"]).is_file()
        status, headers, data = client.send("GET", item["download"], token=False)
        assert status == 200 and "attachment" in headers["Content-Disposition"]
        files[kind] = (item, data)
    status, headers, page = client.send("GET", files["report"][0]["view"], token=False)
    assert status == 200 and "script-src" not in headers["Content-Security-Policy"]
    assert headers["Content-Security-Policy"].startswith("default-src 'none'")
    text = page.decode()
    assert "Cut between autumn 1787 and spring 1788" in text and "<script" not in text

    csv_path = client.folder / files["csv"][0]["file"]
    assert csv_path.name == "north-sill-a.csv"
    assert csv_path.read_text().splitlines()[-1].startswith(f"{len(truth)},1787,")
    widths = load_measurement_values(csv_path)
    known = np.isfinite(widths)
    np.testing.assert_allclose(widths[known], truth[known], atol=0.05)
    assert files["tucson"][0]["file"] == "measurements/north-sill.rwl"
    project = client.call("GET", "/api/project")["samples"][0]
    assert project["dating"]["year"] == 1787 and project["dating"]["status"] == "recommended"
    client.server.shutdown()


def test_dating_requests_are_checked(client, sample):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)
    address = "/api/samples/north-sill/date"
    for bad in (
        {"series": "z"},
        {"ring_count": "sure"},
        {"species": "../x"},
        {"year_from": 1900, "year_to": 1600},
        {"latitude": 99},
        {"year_from": None},
    ):
        client.call("POST", address, date_request(**bad), status=400)


def test_missing_references_are_explained(client, sample):
    save(client, with_marks(sample["session"], list(range(10, 400, 6))), 1)
    assert client.call("GET", "/api/references")["count"] == 0
    job = client.finish(client.call("POST", "/api/samples/north-sill/date", date_request())["job"])
    assert job["state"] in ("done", "failed")
    dated = client.call("GET", "/api/samples/north-sill")["description"]["dating"]
    assert dated is None or dated["result"]["status"] == "undated"


def test_references_are_described(references, tmp_path):
    client = start(tmp_path / "house", references)
    described = client.call("GET", "/api/references")
    client.server.shutdown()
    assert described["count"] == 150
    assert {"code": "TSCA", "name": "Eastern hemlock"}.items() <= next(
        item for item in described["species"] if item["code"] == "TSCA"
    ).items()


def test_charts_are_drawn_for_a_dated_sample(client, sample, monkeypatch):
    marks = list(np.cumsum(np.random.default_rng(1).uniform(4, 12, 45)).round(2))
    session = with_marks(sample["session"], marks)
    second = {**session["paths"][0], "id": "b", "name": "B", "points": [[5, 100], [session["scan"]["width"] - 5, 100]]}
    session["paths"].append(second)
    save(client, session, 1)
    chart = "/api/samples/north-sill/chart"
    client.call("GET", f"{chart}/probability", status=404)

    result = {
        "status": "placed",
        "outer_ring_year": np.int64(1787),
        "posterior": [(1786, 0.2), (1787, 0.8)],
        "local_support": [{"from_ring": 1, "to_ring": 20, "first_year": 1744, "support": 2.0}],
        "sample": {"rings": 44},
    }
    monkeypatch.setattr(dating, "date_sample", lambda sample, folder, progress: result)
    assert client.finish(client.call("POST", "/api/samples/north-sill/date", date_request())["job"])["state"] == "done"
    for name in ("pair?a=a&b=b&shift=1&width=1200", "shifts?a=a&b=b", "probability", "support"):
        status, headers, data = client.send("GET", f"{chart}/{name}")
        assert status == 200 and data.startswith(b"<svg") and headers["Content-Type"] == "image/svg+xml", name
    client.call("GET", f"{chart}/pair?a=a&b=c", status=404)
    client.call("GET", f"{chart}/pair?a=a&b=b&width=x", status=400)
    client.call("GET", f"{chart}/unknown", status=404)


def test_building_dating_waits_for_the_engine_and_then_shows_one_row_per_timber(client, sample, monkeypatch):
    marks = list(range(10, 200, 5))
    save(client, with_marks(sample["session"], marks), 1)
    assert "at least two" in client.call("POST", "/api/building", {}, status=400)["message"]
    other = client.call("POST", "/api/samples", {"scan_id": sample["scan"]["id"], "name": "Post"})["session"]
    save(client, with_marks(other, marks), 1)

    assert client.finish(client.call("POST", "/api/building", {})["job"])["state"] == "unavailable"
    assert client.call("GET", "/api/building") == {"at": None, "rows": []}
    twin = client.call("POST", "/api/samples", {"scan_id": sample["scan"]["id"], "name": "Post"})["session"]
    save(client, with_marks(twin, marks), 1)
    assert "2 samples have the name Post" in client.call("POST", "/api/building", {}, status=400)["message"]
    client.call("POST", f"/api/samples/{twin['sample']['id']}/remove", {})

    def date_building(samples, reference_dir, progress):
        assert [item.name for item in samples] == ["North sill", "Post"]
        assert samples[0].location == (43.08, -72.43) and samples[0].ring_count == "automatic"
        return [
            {"status": "placed", "outer_ring_year": 1787, "summary": "Good.", "supported_by": ["Post"]},
            {"status": "undated", "summary": "No year."},
        ]

    monkeypatch.setattr(dating, "date_building", date_building)
    assert client.finish(client.call("POST", "/api/building", {})["job"])["state"] == "done"
    rows = client.call("GET", "/api/building")["rows"]
    assert [(row["name"], row["label"], row["result"]["supported_by"]) for row in rows] == [
        ("North sill", "Dated to within two years", ["Post"]),
        ("Post", "No date", []),
    ]
    assert rows[0]["settings"] == {
        "rings": len(marks) - 1, "species": None, "location": [43.08, -72.43],
        "year_from": 1600, "year_to": 1900, "ring_count": "automatic",
    }  # fmt: skip
    client.call("POST", "/api/samples/post/remove", {})
    assert len(client.call("GET", "/api/building")["rows"]) == 1


def test_a_failed_calculation_is_reported_in_words(client, sample, monkeypatch, capfd):
    save(client, with_marks(sample["session"], [10, 30, 55]), 1)

    def fail(sample, folder, progress):
        raise ValueError("The reference file is damaged")

    monkeypatch.setattr(dating, "date_sample", fail)
    job = client.finish(client.call("POST", "/api/samples/north-sill/date", date_request())["job"])
    assert (job["state"], job["message"]) == ("failed", "The reference file is damaged.")
    assert client.call("GET", "/api/jobs/unknown", status=404)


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
    assert address in second.communicate(timeout=60)[0]
    assert f"Port {port} cannot be used" in taken.communicate(timeout=60)[0]
    assert taken.returncode == 1

    process.send_signal(signal.SIGINT)
    rest = process.communicate(timeout=60)[0]
    assert "has stopped" in rest and process.returncode == 0
    assert not run_file.exists()


def test_the_page_can_stop_the_server(client):
    assert client.call("POST", "/api/quit", {}) == {"stopping": True}
    client.thread.join(timeout=10)
    assert not client.thread.is_alive()


def test_uploaded_and_linked_scans_keep_their_fingerprint(client, small_scan):
    assert client.upload(small_scan)["sha256"] == file_sha256(small_scan)
