"""Long calculations that run while the user keeps working."""

from __future__ import annotations

import secrets
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from .errors import NotFound, WorkbenchError, sentence

KEPT_JOBS = 50


class Jobs:
    """Runs one job at a time and remembers the last results.

    A running job ends with the program. It stores its result in one step, so
    no half result is left.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._last: threading.Thread | None = None

    def start(self, work: Callable[[Callable[[str], None]], Any]) -> str:
        """Queue ``work``. It receives a function that reports progress as text."""
        job_id = secrets.token_hex(8)
        with self._lock:
            busy = any(job["state"] in ("waiting", "running") for job in self._jobs.values())
            self._jobs[job_id] = {
                "state": "waiting",
                "message": "Another calculation is running. This one starts after it."
                if busy
                else "Starting",
                "started": time.monotonic(),
            }
            while len(self._jobs) > KEPT_JOBS:
                self._jobs.popitem(last=False)
            self._last = threading.Thread(target=self._run, args=(job_id, work, self._last), daemon=True)
            self._last.start()
        return job_id

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFound("This calculation is not known. Start it again.")
            view = {key: value for key, value in job.items() if key not in ("started", "ended")}
            view["seconds"] = round(job.get("ended", time.monotonic()) - job["started"], 1)
            return view

    def active(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.get(job_id, {}).get("state") in ("waiting", "running")

    def _update(self, job_id: str, **values: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(values)

    def _run(
        self, job_id: str, work: Callable[[Callable[[str], None]], Any], before: threading.Thread | None
    ) -> None:
        if before:
            before.join()
        self._update(job_id, state="running", message="Starting")
        try:
            result = work(lambda message: self._update(job_id, message=message))
        except Exception as exc:
            if not isinstance(exc, WorkbenchError):
                traceback.print_exc(file=sys.stderr)
            self._update(job_id, state="failed", message=sentence(exc), ended=time.monotonic())
        else:
            self._update(job_id, state="done", message="Finished", result=result, ended=time.monotonic())
