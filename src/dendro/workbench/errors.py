"""Problems that the workbench explains to the user."""


class WorkbenchError(Exception):
    """A request that cannot be done. The message is shown to the user as written."""

    status = 400
    code = "invalid"


def sentence(problem: BaseException) -> str:
    """The message of a problem, with its full stop."""
    text = str(problem).strip() or type(problem).__name__
    return text if text.endswith((".", "!", "?")) else f"{text}."


class NotFound(WorkbenchError):
    status = 404
    code = "not_found"


class Conflict(WorkbenchError):
    """Somebody else changed the sample first."""

    status = 409
    code = "conflict"


class OtherScanName(WorkbenchError):
    """An older session names another file. The user can say that it is the same scan."""

    status = 409
    code = "other_scan_name"


class ScanUnavailable(WorkbenchError):
    """The scan file is missing, or it is not the file that was measured."""

    status = 409
    code = "scan_unavailable"


class ProjectUnavailable(WorkbenchError):
    """The project folder is out of reach. The page keeps the changes and saves them when it is back."""

    status = 503
    code = "project_unavailable"


class NoReferences(WorkbenchError):
    """There are no reference trees, so nothing can be dated."""

    status = 409
    code = "no_references"
