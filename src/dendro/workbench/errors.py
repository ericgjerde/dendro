"""Problems that the workbench explains to the user."""


class WorkbenchError(Exception):
    """A request that cannot be done. The message is shown to the user as written."""

    status = 400
    code = "invalid"


class NotFound(WorkbenchError):
    status = 404
    code = "not_found"


class Conflict(WorkbenchError):
    """Somebody else changed the sample first."""

    status = 409
    code = "conflict"


class ScanUnavailable(WorkbenchError):
    """The scan file is missing, or it is not the file that was measured."""

    status = 409
    code = "scan_unavailable"
