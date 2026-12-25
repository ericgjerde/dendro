"""Exercise a real Matplotlib GUI event loop on a temporary 16-bit scan.

The first window is closed with Escape. The second one must continue from there.
"""

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backend_bases import KeyEvent, MouseEvent

from dendro.imaging.viewer import MeasurementViewer
from dendro.reference.measurements import load_measurement_values


class ReviewSmoke(MeasurementViewer):
    """Schedule a short review once the GUI starts processing events."""

    failure: Exception | None = None

    def __init__(self, *args, review: Callable[[ReviewSmoke], None], **kwargs):
        super().__init__(*args, **kwargs)
        self.review = review

    def _connect_events(self):
        super()._connect_events()
        self.timer = self.fig.canvas.new_timer(interval=300)
        self.timer.single_shot = True
        self.timer.add_callback(self.run_review)
        self.timer.start()

    def run_review(self) -> None:
        try:
            self.fig.canvas.draw()
            self.review(self)
            assert not plt.fignum_exists(self.fig.number), "The window did not close"
        except Exception as exc:
            self.failure = exc
        finally:
            plt.close(self.fig)

    def click(self, x: int, button: int = 1) -> None:
        canvas = self.fig.canvas
        px, py = self.ax_image.transData.transform((x, 60))
        for name in ("button_press_event", "button_release_event"):
            canvas.callbacks.process(name, MouseEvent(name, canvas, px, py, button=button))

    def key(self, name: str) -> None:
        canvas = self.fig.canvas
        event = KeyEvent("key_press_event", canvas, key=name)
        canvas.callbacks.process(event.name, event)


def first_review(viewer: ReviewSmoke) -> None:
    viewer.click(2)
    viewer.click(476)
    toolbar = viewer.fig.canvas.toolbar
    for tool in (toolbar.zoom, toolbar.pan):
        tool()
        viewer.click(200)
        tool()
    assert len(viewer.session.path_points) == 2, "A zoom or pan click added a path point"
    viewer.key("enter")
    viewer.key("a")
    count = len(viewer.session.ring_boundaries_px)
    assert viewer.mode == "rings" and count >= 10, "Ring detection failed"
    viewer.click(20)
    assert len(viewer.session.ring_boundaries_px) == count + 1
    viewer.click(20, button=3)
    assert len(viewer.session.ring_boundaries_px) == count
    viewer.key("escape")


def second_review(viewer: ReviewSmoke) -> None:
    assert viewer.mode == "rings", "The unfinished review was not continued"
    viewer.key("enter")


def run(viewer: ReviewSmoke) -> ReviewSmoke:
    viewer.show()
    if viewer.failure is not None:
        raise viewer.failure
    return viewer


def main() -> None:
    with TemporaryDirectory() as scratch:
        scan = Path(scratch) / "beam.2.tif"
        session = scan.with_suffix(".session.json")
        ring = np.linspace(220, 44, 40, endpoint=False).astype(np.uint16)
        if not cv2.imwrite(str(scan), np.tile(ring, (120, 12))):
            raise RuntimeError("Could not create the temporary scan.")

        first = run(ReviewSmoke(scan, dpi=1200, session_output=session, review=first_review))
        assert not session.exists() and first.draft_output.exists(), "Escape did not keep a draft"

        viewer = run(ReviewSmoke(scan, dpi=1200, session_output=session, review=second_review))
        assert viewer.get_session().is_finalized
        assert viewer.get_session().ring_boundaries_px == first.get_session().ring_boundaries_px
        assert not viewer.draft_output.exists()
        np.testing.assert_allclose(load_measurement_values(session), viewer.get_widths())
        payload = json.loads(session.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 2
        np.testing.assert_allclose(
            np.diff(payload["ring_boundaries_mm"]),
            payload["ring_widths_mm_bark_to_pith"],
        )
        print(f"{matplotlib.get_backend()} exported and reloaded {len(viewer.get_widths())} widths")


if __name__ == "__main__":
    main()
