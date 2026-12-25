"""
Interactive measurement viewer with autosave, resume and durable session export.
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .scan_checks import check_contrast
from .session import (
    MeasurementSession,
    ScanMismatchError,
    SessionError,
    check_scan,
    file_sha256,
    path_length_px,
    read_scan_info,
    read_session,
)

try:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import KeyEvent, MouseEvent, key_press_handler
    from matplotlib.backends.registry import BackendFilter, backend_registry
    from matplotlib.patheffects import withStroke

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# Matplotlib needs about 70 bytes for each displayed pixel. Larger scans are
# shown as a reduced copy, and zooming in loads the visible part again.
MAX_DISPLAY_PIXELS = 24_000_000
MAX_DISPLAY_SIDE = 3_000
# How far from the path or from a mark a click may land, in points (1/72 inch).
CLICK_REACH_POINTS = 12
MAX_UNDO_STEPS = 200
UNDO_KEYS = {"ctrl+z", "cmd+z", "super+z"}
# Matplotlib shortcuts that stay available. The others close the window, change
# the axes, or use a key that this viewer needs, such as Backspace.
TOOLBAR_KEYS = {"f", "ctrl+f", "h", "home", "left", "right", "p", "o", "f1", "ctrl+w", "cmd+w"}

PATH_TITLE = "Path mode: click bark to pith, then press ENTER"
RINGS_TITLE = "Ring review mode: adjust boundaries, then press ENTER"


class MeasurementViewer:
    """Interactive viewer for building a measurement session.

    With ``session_output``, every change is also saved to a draft beside that
    file. The next run continues from the draft. The finished session itself
    changes only when the user presses ENTER in ring review mode. Without
    ``session_output`` nothing is written to disk.
    """

    fig = None
    mode = "path"
    draft_output: Path | None = None
    message = ""
    _display_range: tuple[float, float] | None = None  # Set only for scans shown as a reduced copy.
    _gray: np.ndarray | None = None
    _opening_warnings: tuple[str, ...] = ()
    _undo_steps: tuple = ()

    def __init__(
        self,
        image_path: str | Path,
        dpi: int = 1200,
        on_complete: Callable[[np.ndarray], None] | None = None,
        session_output: str | Path | None = None,
    ):
        if not HAS_MATPLOTLIB:
            raise ImportError("Matplotlib required. Install with: pip install matplotlib")
        if not np.isfinite(dpi) or dpi <= 0:
            raise ValueError("DPI must be finite and positive")

        self.image_path = Path(image_path)
        self.dpi = dpi
        self.on_complete = on_complete
        self.session_output = Path(session_output) if session_output else None
        if self.session_output:
            self.draft_output = self.session_output.with_name(f"{self.session_output.stem}.autosave.json")
        self.mode = "path"
        self.fig = None
        self.ax_image = None
        self.ax_profile = None
        self.ax_instructions = None
        self.image_display = None
        self.path_line = None
        self.path_markers = None
        self.path_end_labels: list = []
        self.ring_marker_artists: list = []
        self.profile = np.array([])
        self.profile_positions_mm = np.array([], dtype=np.float64)
        self.path_coords = np.empty((0, 2))

    def show(self):
        self._check_interactive_backend()
        self._load_image()
        self._open_session()
        self._setup_figure()
        self._connect_events()
        self._show_opened_session()
        plt.show()
        if self.draft_output and self.draft_output.exists() and not plt.fignum_exists(self.fig.number):
            print(f"Unfinished work is saved in {self.draft_output}. Run the same command to continue.")

    def _check_interactive_backend(self):
        backend = matplotlib.get_backend().lower()
        if backend in backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE) or "inline" in backend:
            raise RuntimeError(
                f"Interactive scan review cannot open with Matplotlib's {backend} backend. "
                "Run `dendro measure` in a desktop session with a GUI backend "
                "(such as TkAgg or QtAgg); headless servers and CI cannot review scans. "
                f"If MPLBACKEND is set to {backend}, unset it before launching the command."
            )
        if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            raise RuntimeError(
                "Interactive scan review requires a Linux display server. "
                "Run `dendro measure` from a desktop session, or connect a display "
                "and set DISPLAY before launching it; headless servers and CI cannot review scans."
            )

    def _load_image(self):
        from .ring_detector import load_image, to_display_image

        self.raw_image = load_image(self.image_path)
        height, width = self.raw_image.shape[:2]
        if height * width <= MAX_DISPLAY_PIXELS:
            self.image = to_display_image(self.raw_image)
            return
        overview = _reduce(self.raw_image)
        low, high = (float(value) for value in np.nanpercentile(overview, (0.5, 99.5)))
        self._display_range = (low, high if high > low else low + 1.0)
        self.image = self._screen_copy(overview)

    def _screen_copy(self, part: np.ndarray) -> np.ndarray:
        """Make an 8-bit copy with one brightness range for the whole scan."""
        from .ring_detector import to_display_image

        if part.dtype != np.uint8:
            low, high = self._display_range
            scaled = (part.astype(np.float32) - low) * (255.0 / (high - low))
            part = np.nan_to_num(np.clip(scaled, 0.0, 255.0)).astype(np.uint8)
        return to_display_image(part)

    def _show_visible_part(self, _axes=None):
        """Replace the reduced copy with the part of the scan that is in view."""
        height, width = self.raw_image.shape[:2]
        x0, x1 = sorted(self.ax_image.get_xlim())
        y0, y1 = sorted(self.ax_image.get_ylim())
        left, right = max(0, math.floor(x0)), min(width, math.ceil(x1) + 1)
        top, bottom = max(0, math.floor(y0)), min(height, math.ceil(y1) + 1)
        if left >= right or top >= bottom:
            return
        if (left, top, right, bottom) == (0, 0, width, height):
            part = self.image
        else:
            part = self._screen_copy(_reduce(self.raw_image[top:bottom, left:right]))
        self.image_display.set_data(part)
        self.image_display.set_extent((left - 0.5, right - 0.5, bottom - 0.5, top - 0.5))

    def _open_session(self):
        """Start a session, or continue the draft or finished session of this scan."""
        height, width = self.raw_image.shape[:2]
        fingerprint = file_sha256(self.image_path)
        try:
            metadata_dpi = read_scan_info(self.image_path).dpi_x
        except SessionError:
            metadata_dpi = None  # OpenCV reads some files that Pillow does not.
        self.session = MeasurementSession(
            image_path=str(self.image_path),
            dpi=self.dpi,
            image_shape=(height, width),
            image_sha256=fingerprint,
            metadata_dpi=metadata_dpi,
        )
        if self.session_output is None:
            return
        if not self.session_output.parent.is_dir():
            raise SessionError(f"The session folder does not exist: {self.session_output.parent}")
        source = next((path for path in (self.draft_output, self.session_output) if path.exists()), None)
        if source is None:
            return

        try:
            saved = MeasurementSession.from_dict(read_session(source))
            binding = check_scan(
                saved.scan, sha256=fingerprint, width=width, height=height, file_name=self.image_path.name
            )
            if any(not (0 <= x < width and 0 <= y < height) for x, y in saved.path_points):
                raise SessionError("This session has a path outside the scan.")
            samples = math.ceil(path_length_px(saved.path_points)) + 1
            if saved.ring_boundaries_px and saved.ring_boundaries_px[-1] >= samples:
                raise SessionError("This session has ring boundaries beyond the end of its path.")
        except SessionError as exc:
            error = ScanMismatchError if isinstance(exc, ScanMismatchError) else SessionError
            raise error(
                f"{exc} The file is {source}. It was not changed. "
                "Move it, or choose another file with --session-output."
            ) from exc

        self.session.path_points = saved.path_points
        self.session.ring_boundaries_px = saved.ring_boundaries_px
        self.session.notes = saved.notes
        if source == self.draft_output:
            self.message = "Continued your unfinished work."
        else:
            self.message = "Opened the finished session. It changes only when you press ENTER to save it again."
        if binding == "unverified":
            self.message += (
                " This older session does not identify its scan file (unverified): "
                "check that the marks match the rings."
            )
            note = "The marks come from an older session that did not identify its scan file."
            if note not in self.session.notes:
                self.session.notes.append(note)
        if saved.dpi != self.dpi:
            self._opening_warnings = (
                f"The saved session used {saved.dpi:g} DPI and this run uses {self.dpi:g} DPI, "
                "so every width changes",
            )

    def _show_opened_session(self):
        self._update_path_display()
        if self.session.ring_boundaries_px:
            self._start_rings()

    def _setup_figure(self):
        with matplotlib.rc_context({"toolbar": "toolbar2"}):
            self.fig = plt.figure(figsize=(14, 8))
        self.ax_image = self.fig.add_axes([0.05, 0.25, 0.6, 0.7])
        self.ax_image.set_title(PATH_TITLE)
        height, width = self.raw_image.shape[:2]
        self.image_display = self.ax_image.imshow(
            self.image, cmap="gray", vmin=0, vmax=255, extent=(-0.5, width - 0.5, height - 0.5, -0.5)
        )
        self.ax_image.axis("off")
        # New marks must not move the part of the scan the user zoomed to.
        self.ax_image.set_autoscale_on(False)
        if self._display_range:
            for change in ("xlim_changed", "ylim_changed"):
                self.ax_image.callbacks.connect(change, self._show_visible_part)

        self.ax_profile = self.fig.add_axes([0.73, 0.25, 0.25, 0.7])
        self.ax_profile.set_title("Intensity profile")
        self.ax_profile.set_xlabel("Position (mm)")
        self.ax_profile.set_ylabel("Intensity")

        self.ax_instructions = self.fig.add_axes([0.05, 0.02, 0.9, 0.17])
        self.ax_instructions.axis("off")

        # Blue with a white outline stays visible on brown wood for every type of color vision.
        self.path_line, = self.ax_image.plot(
            [], [], "-", color="#1f77d0", linewidth=2, path_effects=[withStroke(linewidth=4, foreground="white")]
        )
        self.path_markers = self.ax_image.scatter([], [], c="#1f77d0", edgecolors="white", s=30, zorder=4)
        self._update_instructions()

    def _connect_events(self):
        canvas = self.fig.canvas
        # Matplotlib's own shortcuts use Backspace, C and Q. Only safe ones are passed on.
        shortcuts = getattr(canvas.manager, "key_press_handler_id", None)
        if shortcuts is not None:
            canvas.mpl_disconnect(shortcuts)
        canvas.mpl_connect("button_press_event", self._on_click)
        canvas.mpl_connect("key_press_event", self._on_key)

    def _update_instructions(self):
        if self.fig is None:
            return
        kept = "your work is kept and opens next time" if self.draft_output else "without saving"
        instructions = {
            "path": (
                "PATH MODE\n"
                "• Left-click adds path points from bark to pith\n"
                "• Right-click removes the last path point, Ctrl+Z undoes a change\n"
                "• ENTER starts ring review\n"
                f"• ESC closes the window, {kept}"
            ),
            "rings": (
                "RING REVIEW MODE\n"
                "• Left-click on the path adds a boundary, right-click on a boundary removes it\n"
                "• A finds boundaries along the path, Ctrl+Z undoes a change\n"
                "• ENTER finalizes, saves the session, and exports widths\n"
                "• BACKSPACE returns to path mode\n"
                f"• ESC closes the window, {kept}"
            ),
        }
        self.ax_instructions.clear()
        self.ax_instructions.axis("off")
        self.ax_instructions.text(
            0.5,
            1.0,
            instructions[self.mode],
            ha="center",
            va="top",
            multialignment="left",
            fontsize=9,
            fontfamily="monospace",
            transform=self.ax_instructions.transAxes,
        )
        lines = [self.message] if self.message else []
        if self.session.warnings:
            lines.append("QC: " + " | ".join(self.session.warnings))
        self.ax_instructions.text(
            0.5,
            0.0,
            "\n".join(lines),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#9a4a00",
            transform=self.ax_instructions.transAxes,
        )
        self.fig.canvas.draw_idle()

    def _say(self, message: str):
        """Show a message. Unlike a session warning, it is not exported."""
        self.message = message
        self._update_instructions()

    def _toolbar_active(self) -> bool:
        """The zoom and pan tools own every click while one of them is on."""
        canvas = self.fig.canvas
        return bool(getattr(canvas.toolbar, "mode", "")) or canvas.widgetlock.locked()

    def _on_click(self, event: MouseEvent):
        if event.inaxes != self.ax_image or event.xdata is None or event.ydata is None:
            return
        # A double-click arrives as a normal click followed by this event.
        if self._toolbar_active() or (event.button == 1 and event.dblclick):
            return
        if self.mode == "path":
            self._click_path(event)
        elif self.mode == "rings":
            self._click_rings(event)

    def _click_path(self, event: MouseEvent):
        points = self.session.path_points
        if event.button == 1:
            height, width = self.raw_image.shape[:2]
            point = (round(event.xdata), round(event.ydata))
            if not (0 <= point[0] < width and 0 <= point[1] < height):
                self._say("That point is outside the scan.")
            elif not points or points[-1] != point:
                self._edit_path([*points, point])
        elif event.button == 3 and points:
            self._edit_path(points[:-1])

    def _edit_path(self, points: list[tuple[int, int]]):
        removed = len(self.session.ring_boundaries_px)
        self._remember()
        self.session.path_points = points
        # Boundaries are positions along the old path, so they cannot stay.
        self.session.ring_boundaries_px = []
        self._update_path_display()
        if removed:
            self._update_ring_display()
        self._changed(
            f"The path changed, so its {removed} ring boundaries were removed. Ctrl+Z brings them back."
            if removed
            else ""
        )

    def _click_rings(self, event: MouseEvent):
        boundaries = self.session.ring_boundaries_px
        if event.button == 1:
            position = self._nearest_to_click(self.path_coords, event)
            if position is None:
                self._say("Click on the path to add a boundary.")
                return
            if position in boundaries:
                return
            changed = sorted({*boundaries, position})
        elif event.button == 3 and boundaries:
            nearest = self._nearest_to_click(self.path_coords[boundaries], event)
            if nearest is None:
                self._say("Right-click on a boundary to remove it.")
                return
            changed = [value for index, value in enumerate(boundaries) if index != nearest]
        else:
            return
        self._remember()
        self.session.ring_boundaries_px = changed
        self._update_ring_display()
        self._changed()

    def _nearest_to_click(self, coords: np.ndarray, event: MouseEvent) -> int | None:
        """Index of the nearest point, or None when the click was not close to any."""
        if not len(coords):
            return None
        on_screen = self.ax_image.transData.transform(coords)
        distances = np.hypot(on_screen[:, 0] - event.x, on_screen[:, 1] - event.y)
        nearest = int(np.argmin(distances))
        return nearest if distances[nearest] <= CLICK_REACH_POINTS * self.fig.dpi / 72 else None

    def _on_key(self, event: KeyEvent):
        if event.key == "escape":
            plt.close(self.fig)
        elif event.key in UNDO_KEYS:
            self._undo()
        elif event.key in TOOLBAR_KEYS:
            key_press_handler(event)
        elif self.mode == "path":
            if event.key == "enter":
                self._start_rings()
        elif event.key == "backspace":
            self._start_path()
        elif event.key == "a":
            self._auto_detect_rings()
        elif event.key == "enter":
            self._finalize()

    def _start_path(self):
        self.mode = "path"
        self.ax_image.set_title(PATH_TITLE)
        self._say("")

    def _start_rings(self):
        if len(self.session.path_points) < 2:
            self._say("Click at least two points first: the bark end, then the pith end.")
            return
        try:
            self._compute_profile()
        except ValueError as exc:
            self.session.warnings = [f"Cannot analyze measurement path: {exc}"]
            self._update_instructions()
            return
        self.mode = "rings"
        self.ax_image.set_title(RINGS_TITLE)
        self._update_instructions()

    def _remember(self):
        """Keep the marks as they are now, so that the next change can be undone."""
        step = (self.mode, list(self.session.path_points), list(self.session.ring_boundaries_px))
        self._undo_steps = (*self._undo_steps, step)[-MAX_UNDO_STEPS:]

    def _undo(self):
        if not self._undo_steps:
            self._say("There is nothing to undo.")
            return
        mode, points, boundaries = self._undo_steps[-1]
        self._undo_steps = self._undo_steps[:-1]
        same_path = points == self.session.path_points
        self.session.path_points = points
        self.session.ring_boundaries_px = boundaries
        self._update_path_display()
        if mode == "path":
            self._start_path()
            if boundaries and not same_path:
                self._compute_profile()  # Otherwise the marks appear along the path that was there before.
        elif self.mode != "rings" or not same_path:
            self._start_rings()
        self._update_ring_display()
        self._changed("Undid the last change.")

    def _changed(self, message: str = ""):
        """After each change by the user: drop old results and save the draft."""
        self.session.is_finalized = False
        self.session.ring_boundaries_mm = []
        self.session.ring_widths_mm_bark_to_pith = []
        self.session.exported_widths_mm_oldest_to_newest = []
        if self.draft_output:
            try:
                self.session.save(self.draft_output)
            except OSError as exc:
                message = f"Autosave failed. Your last change is not on disk: {exc}"
        self._say(message)

    def _update_path_display(self):
        for label in self.path_end_labels:
            label.remove()
        self.path_end_labels = []
        points = self.session.path_points
        if points:
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            self.path_line.set_data(xs, ys)
            self.path_markers.set_offsets(np.column_stack([xs, ys]))
            ends = [("bark", points[0])] + ([("pith", points[-1])] if len(points) > 1 else [])
            self.path_end_labels = [
                self.ax_image.annotate(
                    text,
                    point,
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#1f77d0"},
                )
                for text, point in ends
            ]
        else:
            self.path_line.set_data([], [])
            self.path_markers.set_offsets(np.empty((0, 2)))
        self.fig.canvas.draw_idle()

    def _update_ring_display(self):
        for artist in self.ring_marker_artists:
            artist.remove()
        self.ring_marker_artists = []

        if self.path_coords.size and self.session.ring_boundaries_px:
            points = []
            for pos in self.session.ring_boundaries_px:
                if 0 <= pos < len(self.path_coords):
                    x, y = self.path_coords[pos]
                    points.append([x, y])
            if points:
                offsets = np.asarray(points)
                scatter = self.ax_image.scatter(
                    offsets[:, 0],
                    offsets[:, 1],
                    c="yellow",
                    edgecolors="black",
                    s=32,
                    zorder=5,
                )
                self.ring_marker_artists.append(scatter)

        self._update_profile_plot()
        self.fig.canvas.draw_idle()

    def _compute_profile(self):
        from .path_sampler import SamplePath, sample_along_path
        from .ring_detector import preprocess_for_rings

        # Analyze the original scan. The display image is normalized for viewing
        # and can lose information from 10/12/14-bit TIFF scans.
        if self._gray is None:
            self._gray = preprocess_for_rings(self.raw_image, enhance_contrast=False, denoise=False)

        path = SamplePath.from_points(self.session.path_points)
        sample = sample_along_path(self._gray, path, self.dpi)
        self.profile = sample.intensities
        self.profile_positions_mm = sample.positions_mm
        self.path_coords = path.interpolate(len(self.profile))
        self.session.warnings = self._profile_warnings(sample.intensities, path.to_mm(self.dpi))
        self._update_ring_display()
        self._update_instructions()

    def _update_profile_plot(self):
        self.ax_profile.clear()
        if len(self.profile) == 0:
            self.ax_profile.set_title("Intensity profile")
            self.ax_profile.set_xlabel("Position (mm)")
            self.ax_profile.set_ylabel("Intensity")
            return

        positions_mm = self._profile_positions_mm()
        self.ax_profile.plot(positions_mm, self.profile, "-", color="#1f77d0", linewidth=0.6)
        marks = [positions_mm[pos] for pos in self.session.ring_boundaries_px if 0 <= pos < len(self.profile)]
        self.ax_profile.vlines(
            marks, 0, 1, transform=self.ax_profile.get_xaxis_transform(), color="#c4510e", alpha=0.6, linewidth=1
        )
        ring_count = max(0, len(self.session.ring_boundaries_px) - 1)
        self.ax_profile.set_title(f"Intensity profile ({ring_count} rings)")
        self.ax_profile.set_xlabel("Position (mm)")
        self.ax_profile.set_ylabel("Intensity")

    def _auto_detect_rings(self):
        if len(self.profile) == 0:
            return
        from .ring_detector import detect_rings_in_array

        found = detect_rings_in_array(self.raw_image, self.session.path_points, dpi=self.dpi)
        replaced = bool(self.session.ring_boundaries_px)
        self._remember()
        # The detector samples the path in the same way, so its positions fit this profile.
        self.session.ring_boundaries_px = sorted({boundary.pixel_position for boundary in found.boundaries})
        self._update_ring_display()
        errors = found.expected_errors
        message = (
            f"Found {len(self.session.ring_boundaries_px)} boundaries. False or missed boundaries to expect: "
            f"{'fewer than 1' if errors < 1 else f'about {errors:.0f}'}. Check each one."
        )
        if replaced:
            message += " Ctrl+Z brings back the earlier marks."
        if found.direction_agrees is False:
            message += (
                "\nThe rings suggest that this path runs from the pith to the bark. "
                "Draw it from the bark to the pith, or the exported order is wrong."
            )
        self._changed(message)

    def _profile_warnings(self, profile: np.ndarray, path_length_mm: float) -> list[str]:
        warnings: list[str] = list(self._opening_warnings)
        metadata_dpi = self.session.metadata_dpi
        if metadata_dpi and abs(metadata_dpi / self.dpi - 1) > 0.01:
            warnings.append(f"The scan file says {metadata_dpi:g} DPI, but widths use {self.dpi:g} DPI")
        if self.dpi < 1200:
            warnings.append("DPI below the recommended 1200 minimum")
        if path_length_mm < 20:
            warnings.append("Measurement path is short; dating confidence may be poor")
        if (contrast := check_contrast(profile)).low:
            warnings.append(contrast.message)
        return warnings

    def _profile_positions_mm(self) -> np.ndarray:
        """Return real path-distance coordinates, with compatibility for manual sessions."""
        positions = getattr(self, "profile_positions_mm", np.array([], dtype=np.float64))
        if len(positions) == len(self.profile):
            return positions
        return np.arange(len(self.profile), dtype=np.float64) * (25.4 / self.dpi)

    def _finalize(self):
        if len(self.session.ring_boundaries_px) < 2:
            self._say("Need at least 2 boundaries to export measurements.")
            return

        boundaries_px = np.asarray(self.session.ring_boundaries_px, dtype=np.int64)
        if (
            np.any(boundaries_px < 0)
            or np.any(boundaries_px >= len(self.profile))
            or np.any(np.diff(boundaries_px) <= 0)
        ):
            self._say("Ring boundaries must be ordered, unique, and inside the sampled path.")
            return
        boundaries_mm = self._profile_positions_mm()[boundaries_px]
        widths_bark_to_pith = np.diff(boundaries_mm)
        exported_widths = widths_bark_to_pith[::-1]

        self.session.ring_boundaries_mm = boundaries_mm.tolist()
        self.session.schema_version = 2
        review_warnings = list(self.session.warnings)
        qc_warnings = list(review_warnings)
        if len(widths_bark_to_pith) < 30:
            qc_warnings.append("Fewer than 30 rings exported; analysis may be inconclusive")
        if np.any(widths_bark_to_pith <= 0):
            qc_warnings.append("Non-positive ring widths detected")
        if np.nanmax(widths_bark_to_pith) > 10:
            qc_warnings.append("Very wide rings detected; verify boundary placement")

        self.session.ring_widths_mm_bark_to_pith = widths_bark_to_pith.tolist()
        self.session.exported_widths_mm_oldest_to_newest = exported_widths.tolist()
        self.session.warnings = qc_warnings
        self.session.is_finalized = True

        if self.session_output:
            try:
                self.session.save(self.session_output)
            except OSError as exc:
                self.session.warnings = review_warnings
                self._changed(f"Could not save the session. The window stays open so that you can try again: {exc}")
                return
            # The finished session now holds everything that was in the draft.
            self.draft_output.unlink(missing_ok=True)

        if self.on_complete:
            self.on_complete(exported_widths)

        plt.close(self.fig)

    def get_widths(self) -> np.ndarray:
        return np.asarray(self.session.exported_widths_mm_oldest_to_newest, dtype=np.float64)

    def get_session(self) -> MeasurementSession:
        return self.session


def _reduce(image: np.ndarray) -> np.ndarray:
    """Average neighboring pixels until the longer side fits on a large screen."""
    import cv2

    scale = MAX_DISPLAY_SIDE / max(image.shape[:2])
    if scale >= 1:
        return image
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def interactive_measure(
    image_path: str | Path,
    dpi: int = 1200,
    session_output: str | Path | None = None,
) -> np.ndarray:
    result: list[np.ndarray] = []

    def on_complete(widths: np.ndarray):
        result.append(widths)

    viewer = MeasurementViewer(image_path, dpi, on_complete=on_complete, session_output=session_output)
    viewer.show()
    return result[0] if result else np.array([])
