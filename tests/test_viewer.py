"""The Matplotlib viewer, driven with simulated events on the Agg canvas."""

import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.backend_bases import FigureCanvasBase, KeyEvent, MouseEvent, NavigationToolbar2
from PIL import Image

from dendro.imaging import session as sessions
from dendro.imaging import viewer as viewer_module
from dendro.imaging.ring_detector import detect_rings_in_array
from dendro.imaging.session import MeasurementSession, ScanMismatchError, SessionError
from dendro.imaging.viewer import MeasurementViewer
from dendro.reference.measurements import load_measurement_values

WIDTH, HEIGHT = 480, 120


class Review:
    """One viewer window and the simulated mouse and keyboard."""

    def __init__(self, scan, session, dpi=1200):
        self.exported = []
        self.viewer = viewer = MeasurementViewer(
            scan, dpi=dpi, on_complete=self.exported.append, session_output=session
        )
        viewer._load_image()
        viewer._open_session()
        viewer._setup_figure()
        viewer._connect_events()
        viewer._show_opened_session()
        viewer.ax_image.apply_aspect()  # The first draw does this, and clicks depend on it.

    @property
    def points(self):
        return self.viewer.session.path_points

    @property
    def boundaries(self):
        return self.viewer.session.ring_boundaries_px

    def click(self, x, y=60, button=1, dblclick=False):
        canvas = self.viewer.fig.canvas
        px, py = self.viewer.ax_image.transData.transform((x, y))
        event = MouseEvent("button_press_event", canvas, px, py, button=button, dblclick=dblclick)
        canvas.callbacks.process(event.name, event)

    def key(self, name):
        canvas = self.viewer.fig.canvas
        event = KeyEvent("key_press_event", canvas, key=name)
        canvas.callbacks.process(event.name, event)

    def is_open(self):
        return viewer_module.plt.fignum_exists(self.viewer.fig.number)


@pytest.fixture(autouse=True)
def quick_figures(monkeypatch):
    """Agg redraws at once for each request, where a window waits until it is idle."""
    monkeypatch.setattr(FigureCanvasBase, "draw_idle", lambda *_, **__: None)
    yield
    viewer_module.plt.close("all")


@pytest.fixture
def scan(tmp_path):
    """Twelve rings of 40 pixels. The bark is on the left: from there each ring starts with dark latewood."""
    path = tmp_path / "beam.2.tif"
    ring = np.linspace(44, 220, 40, endpoint=False).astype(np.uint16)
    assert cv2.imwrite(str(path), np.tile(ring, (HEIGHT, 12)))
    return path


@pytest.fixture
def session_path(tmp_path):
    return tmp_path / "beam.2.session.json"


@pytest.fixture
def review(scan, session_path):
    return Review(scan, session_path)


def start_rings(review):
    review.click(2)
    review.click(476)
    review.key("enter")
    assert review.viewer.mode == "rings"


def test_review_from_path_to_saved_widths(review, session_path):
    start_rings(review)
    review.key("a")
    count = len(review.boundaries)
    assert count >= 10
    review.click(20)
    assert len(review.boundaries) == count + 1
    review.click(20, button=3)
    assert len(review.boundaries) == count
    review.viewer.fig.canvas.draw()
    assert not session_path.exists()
    assert review.viewer.draft_output.exists()

    review.key("enter")

    assert not review.is_open()
    np.testing.assert_allclose(load_measurement_values(session_path), review.exported[0])
    assert not review.viewer.draft_output.exists()
    payload = json.loads(session_path.read_text())
    assert payload["is_finalized"] is True
    assert payload["image_sha256"] == sessions.file_sha256(review.viewer.image_path)


def test_automatic_marks_come_from_the_ring_detector(review, session_path):
    start_rings(review)
    review.key("a")
    found = detect_rings_in_array(review.viewer.raw_image, [(2, 60), (476, 60)], dpi=1200)
    assert review.boundaries == [boundary.pixel_position for boundary in found.boundaries]
    assert len(review.boundaries) == 11
    assert review.viewer.message == (
        "Found 11 boundaries. False or missed boundaries to expect: fewer than 1. Check each one."
    )
    review.key("a")
    assert review.viewer.message.endswith("Ctrl+Z brings back the earlier marks.")
    # The message is for the person at the screen. It does not enter the files.
    assert "Found 11" not in review.viewer.draft_output.read_text()


def test_a_path_from_pith_to_bark_gets_a_warning(review):
    review.click(476)
    review.click(2)
    review.key("enter")
    review.key("a")
    assert "suggest that this path runs from the pith to the bark" in review.viewer.message


@pytest.mark.parametrize("bits", [8, 16])
@pytest.mark.parametrize(("share", "low"), [(0.02, True), (0.2, False)])
def test_the_same_wood_gets_the_same_answer_about_its_contrast_at_8_and_16_bits(tmp_path, bits, share, low):
    ring = np.linspace(0.5, 0.5 + share, 40, endpoint=False) * (2**bits - 1)
    ring = ring.astype(np.uint8 if bits == 8 else np.uint16)
    path = tmp_path / "scan.tif"
    assert cv2.imwrite(str(path), np.tile(ring, (HEIGHT, 12)))
    review = Review(path, None)
    start_rings(review)
    assert any("Low contrast along the path" in text for text in review.viewer.session.warnings) == low


# Zoom and pan


@pytest.mark.parametrize("tool", ["zoom", "pan"])
def test_clicks_for_the_zoom_and_pan_tools_do_not_edit(review, tool):
    toolbar = NavigationToolbar2(review.viewer.fig.canvas)
    getattr(toolbar, tool)()
    review.click(100)
    assert review.points == []

    getattr(toolbar, tool)()  # A second press turns the tool off.
    start_rings(review)
    review.click(100)
    marks = list(review.boundaries)
    assert len(marks) == 1

    getattr(toolbar, tool)()
    review.click(200)
    review.click(100, button=3)
    assert review.boundaries == marks


def test_clicks_do_not_edit_while_another_tool_holds_the_canvas(review):
    owner = object()
    review.viewer.fig.canvas.widgetlock(owner)
    review.click(100)
    assert review.points == []
    review.viewer.fig.canvas.widgetlock.release(owner)
    review.click(100)
    assert review.points == [(100, 60)]


def test_new_marks_do_not_move_a_zoomed_view(review):
    start_rings(review)
    review.viewer.ax_image.set_xlim(90, 140)
    review.viewer.ax_image.set_ylim(80, 40)
    review.click(100)
    review.viewer.fig.canvas.draw()
    assert review.viewer.ax_image.get_xlim() == (90, 140)


# Where a click lands


def test_points_go_to_the_nearest_pixel(review):
    review.click(10.6, 59.6)
    assert review.points == [(11, 60)]


def test_clicks_outside_the_scan_are_refused(review):
    review.viewer.ax_image.set_xlim(-200, 700)
    review.viewer.ax_image.set_ylim(300, -150)
    review.click(-50)
    review.click(600)
    review.click(100, -20)
    assert review.points == []
    assert "outside the scan" in review.viewer.message


def test_a_double_click_adds_one_point(review):
    review.click(50)
    review.click(50, dblclick=True)
    assert review.points == [(50, 60)]


def test_clicks_far_from_the_path_or_from_a_mark_do_nothing(review):
    start_rings(review)
    review.click(200, 115)
    assert review.boundaries == []
    assert "Click on the path" in review.viewer.message

    review.click(200)
    review.click(400)
    review.click(300, button=3)
    assert len(review.boundaries) == 2
    assert "Right-click on a boundary" in review.viewer.message


# Undo and keys


def test_undo_restores_marks_that_detection_and_path_edits_replaced(review):
    start_rings(review)
    review.click(33)
    by_hand = list(review.boundaries)
    review.key("a")
    assert review.boundaries != by_hand
    review.key("ctrl+z")
    assert review.boundaries == by_hand

    review.key("backspace")
    assert review.viewer.mode == "path"
    assert review.boundaries == by_hand
    review.click(470, 80)
    assert len(review.points) == 3
    assert review.boundaries == []
    assert "Ctrl+Z brings them back" in review.viewer.message
    review.key("ctrl+z")
    assert len(review.points) == 2
    assert review.boundaries == by_hand
    review.key("enter")
    assert review.viewer.mode == "rings"
    assert review.boundaries == by_hand


def test_undo_draws_the_marks_on_their_own_path(review):
    def shown():
        (marks,) = review.viewer.ring_marker_artists
        return marks.get_offsets()

    start_rings(review)
    review.click(100)
    review.click(300)
    review.key("backspace")
    review.click(400, button=3)
    review.click(300, 115)  # Another path. Its profile replaces the first one.
    review.key("enter")
    review.key("ctrl+z")
    review.key("ctrl+z")
    assert review.points == [(2, 60), (476, 60)]
    np.testing.assert_allclose(shown(), [(100, 60), (300, 60)])


def test_undo_goes_back_to_an_empty_path(review):
    start_rings(review)
    review.key("ctrl+z")
    assert review.viewer.mode == "path"
    assert review.points == [(2, 60)]
    review.key("ctrl+z")
    review.key("ctrl+z")
    assert review.points == []
    assert "nothing to undo" in review.viewer.message


@pytest.mark.parametrize("key", ["q", "c", "s", "g", "l", "k", "backspace"])
def test_plot_shortcuts_do_not_act_on_the_scan(review, key):
    NavigationToolbar2(review.viewer.fig.canvas)
    axes = review.viewer.ax_image
    before = (axes.get_xscale(), axes.get_yscale(), axes.get_xlim())
    review.key(key)
    assert review.is_open()
    assert (axes.get_xscale(), axes.get_yscale(), axes.get_xlim()) == before


def test_zoom_shortcut_still_works(review):
    toolbar = NavigationToolbar2(review.viewer.fig.canvas)
    review.key("o")
    assert toolbar.mode
    review.key("o")
    assert not toolbar.mode


def test_enter_explains_what_is_missing(review):
    review.click(5)
    review.key("enter")
    assert review.viewer.mode == "path"
    assert "at least two points" in review.viewer.message


# Autosave and resume


def test_escape_keeps_unfinished_work_for_the_next_run(review, scan, session_path):
    start_rings(review)
    review.key("a")
    review.click(20)
    marks, points = list(review.boundaries), list(review.points)
    review.key("escape")
    assert not review.is_open()
    assert not review.exported
    assert not session_path.exists()

    again = Review(scan, session_path)
    assert again.viewer.mode == "rings"
    assert (again.points, again.boundaries) == (points, marks)
    assert "Continued your unfinished work" in again.viewer.message
    again.key("enter")
    assert len(again.exported[0]) == len(marks) - 1


def test_reopening_a_finished_session_keeps_it_until_it_is_saved_again(review, scan, session_path):
    start_rings(review)
    review.key("a")
    review.key("enter")
    finished = session_path.read_bytes()

    again = Review(scan, session_path)
    assert again.viewer.mode == "rings"
    assert "finished session" in again.viewer.message
    again.click(20)
    count = len(again.boundaries)
    again.key("escape")
    assert session_path.read_bytes() == finished

    third = Review(scan, session_path)
    assert len(third.boundaries) == count
    third.key("enter")
    assert len(json.loads(session_path.read_text())["ring_boundaries_px"]) == count


def test_a_draft_never_holds_results_from_before_a_change(review, scan, session_path):
    start_rings(review)
    review.key("a")
    review.key("enter")
    again = Review(scan, session_path)
    again.click(20)
    draft = json.loads(again.viewer.draft_output.read_text())
    assert draft["is_finalized"] is False
    assert draft["ring_widths_mm_bark_to_pith"] == []
    assert draft["exported_widths_mm_oldest_to_newest"] == []


def test_failed_saves_are_shown_and_the_window_stays_open(review, session_path, monkeypatch):
    start_rings(review)
    review.key("a")
    real_replace = os.replace

    def refuse_final(source, target):
        if str(target).endswith(".autosave.json"):
            return real_replace(source, target)
        raise OSError("No space left on device")

    monkeypatch.setattr(sessions.os, "replace", refuse_final)
    review.key("enter")
    assert review.is_open()
    assert not review.exported
    assert "Could not save the session" in review.viewer.message
    assert review.viewer.session.is_finalized is False
    assert not any("Fewer than 30" in warning for warning in review.viewer.session.warnings)

    monkeypatch.setattr(sessions.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("No space left")))
    review.click(20)
    assert "Autosave failed" in review.viewer.message

    monkeypatch.setattr(sessions.os, "replace", real_replace)
    review.key("enter")
    assert not review.is_open()
    assert session_path.exists()


def test_messages_are_not_exported_as_warnings(review, session_path):
    start_rings(review)
    review.key("enter")
    assert "at least 2 boundaries" in review.viewer.message
    review.key("a")
    review.key("enter")
    warnings = json.loads(session_path.read_text())["warnings"]
    assert not any("at least 2 boundaries" in warning for warning in warnings)


def test_a_missing_session_folder_is_reported_before_work_starts(scan, tmp_path):
    with pytest.raises(SessionError, match="folder does not exist"):
        Review(scan, tmp_path / "missing" / "beam.session.json")


# Scan identity


def test_a_session_from_another_scan_is_refused_and_left_alone(review, scan, session_path, tmp_path):
    start_rings(review)
    review.key("a")
    review.key("enter")
    before = session_path.read_bytes()
    other = tmp_path / "other" / scan.name
    other.parent.mkdir()
    pixels = cv2.imread(str(scan), cv2.IMREAD_UNCHANGED)
    pixels[0, 0] += 1
    assert cv2.imwrite(str(other), pixels)

    with pytest.raises(ScanMismatchError, match="different scan"):
        Review(other, session_path)
    assert session_path.read_bytes() == before


def old_session(scan, **values):
    return MeasurementSession(
        image_path=str(scan),
        dpi=1200,
        image_shape=(HEIGHT, WIDTH),
        path_points=[(2, 60), (476, 60)],
        ring_boundaries_px=[0, 40, 80],
        ring_boundaries_mm=[0.0, 40 * 25.4 / 1200, 80 * 25.4 / 1200],
        is_finalized=True,
        **values,
    )


def test_older_sessions_open_as_unverified_and_gain_a_fingerprint(scan, session_path):
    old_session(scan).save(session_path)
    review = Review(scan, session_path)
    assert review.boundaries == [0, 40, 80]
    assert "unverified" in review.viewer.message
    review.key("enter")
    payload = json.loads(session_path.read_text())
    assert payload["image_sha256"] == sessions.file_sha256(scan)
    assert any("did not identify its scan" in note for note in payload["notes"])


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"image_shape": (10, 10)}, "10 x 10 pixels"),
        ({"image_path": "chair.tif"}, "made from chair.tif"),
        ({"path_points": [(2, 60), (4760, 60)]}, "outside the scan"),
        ({"ring_boundaries_px": [0, 40, 800]}, "beyond the end"),
    ],
)
def test_older_sessions_that_cannot_belong_to_the_scan_are_refused(scan, session_path, values, message):
    session = old_session(scan)
    for key, value in values.items():
        setattr(session, key, value)
    session.save(session_path)
    with pytest.raises(SessionError, match=message):
        Review(scan, session_path)


def test_a_damaged_draft_is_reported_and_kept(scan, session_path):
    draft = session_path.with_name("beam.2.session.autosave.json")
    draft.write_text("{")
    with pytest.raises(SessionError, match="damaged.*autosave.json"):
        Review(scan, session_path)
    assert draft.read_text() == "{"


# Scale


def test_warns_when_the_resolution_disagrees_with_the_scan_or_the_saved_session(tmp_path, session_path):
    scan = tmp_path / "beam.png"
    Image.fromarray(np.tile(np.linspace(220, 44, 40).astype(np.uint8), (HEIGHT, 12))).save(scan, dpi=(600, 600))
    old_session(scan).save(session_path)

    review = Review(scan, session_path, dpi=2400)

    warnings = " ".join(review.viewer.session.warnings)
    assert "The scan file says 600 DPI, but widths use 2400 DPI" in warnings
    assert "The saved session used 1200 DPI and this run uses 2400 DPI" in warnings
    assert not any("600 DPI" in warning for warning in Review(scan, None, dpi=600).viewer.session.warnings)


# Large scans


@pytest.mark.parametrize("channels", [1, 3])
def test_large_scans_use_a_reduced_copy_and_load_detail_when_zoomed(tmp_path, monkeypatch, channels):
    monkeypatch.setattr(viewer_module, "MAX_DISPLAY_PIXELS", 10_000)
    monkeypatch.setattr(viewer_module, "MAX_DISPLAY_SIDE", 100)
    pixels = np.zeros((200, 1000, channels), dtype=np.uint16)
    pixels[:, ::2] = 40_000
    pixels[:, 600:] = 20_000
    scan = tmp_path / "large.tif"
    assert cv2.imwrite(str(scan), pixels)

    review = Review(scan, None)
    viewer = review.viewer
    assert viewer.image.dtype == np.uint8
    assert max(viewer.image.shape[:2]) == 100
    assert viewer.raw_image.shape[:2] == (200, 1000)
    assert tuple(viewer.image_display.get_extent()) == (-0.5, 999.5, 199.5, -0.5)

    viewer.ax_image.set_xlim(100, 150)
    viewer.ax_image.set_ylim(90, 60)
    shown = np.asarray(viewer.image_display.get_array())
    left, right, bottom, top = viewer.image_display.get_extent()
    assert (left, right, bottom, top) == (99.5, 150.5, 90.5, 59.5)
    assert shown.shape[:2] == (31, 51)
    column = shown[0, :, 0] if shown.ndim == 3 else shown[0]
    assert column[0] > column[1]  # Single-pixel stripes are visible again.

    review.click(120, 70)
    assert review.points == [(120, 70)]
    viewer.fig.canvas.draw()
    viewer.ax_image.set_xlim(-0.5, 999.5)
    viewer.ax_image.set_ylim(199.5, -0.5)
    assert np.asarray(viewer.image_display.get_array()).shape[:2] == viewer.image.shape[:2]


# Starting


@pytest.mark.parametrize("backend", ["agg", "svg", "module://matplotlib_inline.backend_inline"])
def test_backends_without_a_window_are_refused(monkeypatch, backend):
    monkeypatch.setattr(viewer_module.matplotlib, "get_backend", lambda: backend)
    with pytest.raises(RuntimeError, match="GUI backend"):
        MeasurementViewer("scan.tif")._check_interactive_backend()


def test_linux_needs_x11_or_wayland(monkeypatch):
    viewer = MeasurementViewer("scan.tif")
    monkeypatch.setattr(viewer_module.matplotlib, "get_backend", lambda: "tkagg")
    monkeypatch.setattr(viewer_module.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(RuntimeError, match="display server"):
        viewer._check_interactive_backend()
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    viewer._check_interactive_backend()


def test_show_says_where_unfinished_work_is(scan, session_path, monkeypatch, capsys):
    viewer = MeasurementViewer(scan, session_output=session_path)
    monkeypatch.setattr(viewer, "_check_interactive_backend", lambda: None)

    def user_adds_a_point_and_closes_the_window():
        px, py = viewer.ax_image.transData.transform((30, 60))
        event = MouseEvent("button_press_event", viewer.fig.canvas, px, py, button=1)
        viewer.fig.canvas.callbacks.process(event.name, event)
        viewer_module.plt.close(viewer.fig)

    monkeypatch.setattr(viewer_module.plt, "show", user_adds_a_point_and_closes_the_window)
    viewer.show()
    assert f"Unfinished work is saved in {viewer.draft_output}" in capsys.readouterr().out
