"""Exercise a real Matplotlib GUI event loop on a temporary 16-bit scan."""

import json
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

    def _connect_events(self):
        super()._connect_events()
        self.timer = self.fig.canvas.new_timer(interval=300)
        self.timer.single_shot = True
        self.timer.add_callback(self.review)
        self.timer.start()

    def review(self) -> None:
        canvas = self.fig.canvas

        def click(x: int, button: int = 1) -> None:
            px, py = self.ax_image.transData.transform((x + 0.5, 60.5))
            event = MouseEvent("button_press_event", canvas, px, py, button=button)
            canvas.callbacks.process(event.name, event)

        def key(name: str) -> None:
            event = KeyEvent("key_press_event", canvas, key=name)
            canvas.callbacks.process(event.name, event)

        try:
            canvas.draw()
            click(2)
            click(476)
            key("enter")
            key("a")
            count = len(self.session.ring_boundaries_px)
            assert self.mode == "rings" and count >= 10, "Ring detection failed"
            click(20)
            assert len(self.session.ring_boundaries_px) == count + 1
            click(20, button=3)
            assert len(self.session.ring_boundaries_px) == count
            key("enter")
        except Exception as exc:
            self.failure = exc
        finally:
            plt.close(self.fig)


def main() -> None:
    with TemporaryDirectory() as scratch:
        scan = Path(scratch) / "beam.2.tif"
        session = scan.with_suffix(".session.json")
        ring = np.linspace(220, 44, 40, endpoint=False).astype(np.uint16)
        if not cv2.imwrite(str(scan), np.tile(ring, (120, 12))):
            raise RuntimeError("Could not create the temporary scan.")
        viewer = ReviewSmoke(scan, dpi=1200, session_output=session)
        viewer.show()
        if viewer.failure is not None:
            raise viewer.failure
        assert viewer.get_session().is_finalized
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
