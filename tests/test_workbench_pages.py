"""The page of the workbench: which files are served, and that the page needs nothing else."""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from .test_workbench_server import ROOT, start

STATIC = ROOT / "src" / "dendro" / "workbench" / "static"
FILES = sorted(path for path in STATIC.iterdir() if not path.name.startswith("."))
MODULES = [path for path in FILES if path.suffix == ".js"]
TYPES = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".html": "text/html"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pages")
    client = start(folder / "house")
    yield client
    client.server.shutdown()
    client.server.server_close()


def test_the_page_allows_only_its_own_scripts_and_styles(client):
    status, headers, data = client.send("GET", "/", token=False)
    assert status == 200 and data == (STATIC / "index.html").read_bytes()
    assert headers["Content-Type"] == "text/html; charset=utf-8"
    policy = dict(part.strip().split(" ", 1) for part in headers["Content-Security-Policy"].split(";"))
    assert policy["default-src"] == "'none'"
    assert policy["script-src"] == policy["style-src"] == policy["connect-src"] == "'self'"
    assert policy["frame-ancestors"] == policy["base-uri"] == policy["form-action"] == "'none'"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_every_file_of_the_page_is_served_as_it_is(client, path):
    address = "/" if path.name == "index.html" else f"/static/{path.name}"
    status, headers, data = client.send("GET", address, token=False)
    assert status == 200 and data == path.read_bytes()
    assert headers["Content-Type"].split(";")[0] == TYPES[path.suffix]


@pytest.mark.parametrize("name", ["other.js", ".DS_Store", "__init__.py", "app.js/", "APP.JS", "app.js%00", "app"])
def test_no_other_name_is_served(client, name):
    assert client.send("GET", f"/static/{name}")[0] == 404


def test_the_page_never_asks_another_computer():
    for path in FILES:
        text = path.read_text(encoding="utf-8")
        outside = {url for url in re.findall(r"\b(?:https?|wss?):/\S+", text) if "www.w3.org/2000/svg" not in url}
        assert not outside, path.name
        assert not re.search(r"@import|@font-face|url\(\s*['\"]?//", text), path.name


def test_the_page_holds_nothing_that_its_policy_forbids():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<style|\sstyle=|\son\w+=|<script(?![^>]*\ssrc=)", page)
    for path in MODULES:
        # Text from a file or a scan name must never become page code.
        assert not re.search(r"\binnerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function", path.read_text())


def test_every_import_and_every_link_names_a_shipped_file():
    names = {path.name for path in FILES}
    for path in MODULES:
        text = path.read_text(encoding="utf-8")
        assert set(re.findall(r"""(?:from|import)\s*\(?["']\./([^"']+)["']""", text)) <= names, path.name
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    linked = re.findall(r"""(?:src|href)="/static/([^"]+)\"""", page)
    assert linked and set(linked) <= names


def test_the_wheel_takes_every_file_of_the_page():
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    data = settings["tool"]["setuptools"]["package-data"]
    assert data["dendro.workbench"] == ["static/*"] and "data/*.npz" in data["dendro.dating"]
    assert all(path.is_file() for path in FILES), "The pattern static/* does not reach a folder inside static."


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.name)
def test_every_module_can_be_parsed(path: Path):
    done = subprocess.run(
        ["node", "--input-type=module", "--check"], input=path.read_bytes(), capture_output=True, timeout=60
    )
    assert done.returncode == 0, done.stderr.decode()
