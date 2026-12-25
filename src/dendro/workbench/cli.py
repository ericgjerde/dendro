"""The ``dendro workbench`` command."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import webbrowser
from pathlib import Path

import click

from .errors import WorkbenchError

DEFAULT_PORT = 8733
RUN_FILE = ".workbench-run.json"


@click.command()
@click.argument("project_dir", required=False, type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=None,
    help=f"Port to use. Default: {DEFAULT_PORT}, or any free port.",
)
@click.option("--no-browser", is_flag=True, help="Print the address and do not open a browser.")
@click.option(
    "--bank",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Use this reference bank instead of the built-in one.",
)
def workbench(project_dir: Path | None, port: int | None, no_browser: bool, bank: Path | None):
    """Measure and date tree rings in your browser, from scan to report.

    PROJECT_DIR holds the scans, measurements and reports. It is created when it
    does not exist. Without it, the current folder is used if it is a project,
    and ./dendro-project otherwise.
    """
    from .dating import DatingEngine
    from .project import Project
    from .server import Workbench, WorkbenchServer

    folder = project_dir or _default_project()
    if running := _running_address(folder):
        click.echo(f"This project is already open at {running}")
        if not no_browser:
            webbrowser.open(running)
        return
    engine = DatingEngine(bank and bank.resolve())
    # Without the built-in bank a person can still measure. A wrong file is a mistake to fix now.
    if bank and (problem := engine.describe()["problem"]):
        raise click.ClickException(problem)
    try:
        project = Project(folder)
    except (OSError, WorkbenchError) as exc:
        raise click.ClickException(f"The project folder {folder} cannot be used. {exc}") from exc
    application = Workbench(project, engine)
    server = _bind(WorkbenchServer, application, port)

    run_file = project.folder / RUN_FILE
    _write_private(
        run_file, json.dumps({"pid": os.getpid(), "port": server.server_port, "token": server.token})
    )
    click.echo(f"Project folder: {project.folder}")
    click.echo(f"Open this address on this computer: {server.url}")
    click.echo("Every change is saved. Press Ctrl+C to stop.")
    if not no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        application.jobs.close()
        run_file.unlink(missing_ok=True)
        click.echo("The workbench has stopped.")


def _default_project() -> Path:
    here = Path.cwd()
    return here if (here / "project.json").exists() else here / "dendro-project"


def _bind(server_class, application, port: int | None):
    if port is not None:
        try:
            return server_class(application, port)
        except OSError as exc:
            raise click.ClickException(
                f"Port {port} cannot be used: {exc.strerror}. Choose another port."
            ) from exc
    # The same port each time lets the browser keep its settings for this page.
    with contextlib.suppress(OSError):
        return server_class(application, DEFAULT_PORT)
    return server_class(application, 0)


def _running_address(folder: Path) -> str | None:
    """Address of a workbench that already serves this folder."""
    try:
        run = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
        port, token = int(run["port"]), str(run["token"])
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        with contextlib.closing(connection):
            connection.request("GET", "/api/status", headers={"X-Dendro-Token": token})
            reply = connection.getresponse()
            status = json.loads(reply.read())
        # On most Macs, House and house are one folder. The paths would differ.
        if reply.status == 200 and os.path.samefile(status["folder"], folder):
            return f"http://127.0.0.1:{port}/#token={token}"
    except OSError, ValueError, KeyError, TypeError, http.client.HTTPException:
        pass
    return None


def _write_private(path: Path, text: str) -> None:
    """The token gives access to the project, so only this user may read it."""
    path.unlink(missing_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(text)
