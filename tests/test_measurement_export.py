import json

import numpy as np
import pytest

from dendro.imaging.path_sampler import widths_to_csv
from dendro.imaging.viewer import MeasurementSession
from dendro.reference.measurements import load_measurement_values, resolve_scan_measurement_artifact
from dendro.reference.tucson_parser import load_measurement_session


def test_widths_to_csv_exports_canonical_oldest_to_newest(tmp_path):
    output = tmp_path / "measurements.csv"
    csv_text = widths_to_csv(
        np.array([0.2, 0.5, 0.9]),
        orientation="bark_to_pith",
        output_path=output,
    )

    lines = csv_text.splitlines()
    assert lines[0] == "ring_index,width_mm"
    assert lines[1] == "1,0.900"
    assert lines[-1] == "3,0.200"
    assert output.exists()


def test_measurement_session_round_trips_exported_widths(tmp_path):
    session = MeasurementSession(
        image_path="sample.tiff",
        dpi=1200,
        image_shape=(100, 200),
        schema_version=1,
        ring_widths_mm_bark_to_pith=[0.2, 0.5, 0.9],
        exported_widths_mm_oldest_to_newest=[0.9, 0.5, 0.2],
        warnings=["Low profile contrast"],
        is_finalized=True,
    )

    path = tmp_path / "session.json"
    session.save(path)

    payload = json.loads(path.read_text())
    assert payload["export_orientation"] == "oldest_to_newest"

    df = load_measurement_session(path)
    assert list(df["width"]) == [0.9, 0.5, 0.2]


def test_measurement_session_v2_uses_cumulative_path_distances(tmp_path):
    session = MeasurementSession(
        image_path="sample.tiff",
        dpi=1200,
        image_shape=(100, 200),
        schema_version=2,
        ring_boundaries_px=[0, 10, 20, 30],
        ring_boundaries_mm=[2.4, 2.6, 3.1, 4.0],
        ring_widths_mm_bark_to_pith=[0.2, 0.5, 0.9],
        exported_widths_mm_oldest_to_newest=[0.9, 0.5, 0.2],
        is_finalized=True,
    )
    path = tmp_path / "session-v2.json"
    session.save(path)

    df = load_measurement_session(path)

    assert list(df["width"]) == [0.9, 0.5, 0.2]


def test_measurement_session_v2_rejects_widths_inconsistent_with_path_distances(tmp_path):
    session = MeasurementSession(
        image_path="sample.tiff",
        dpi=1200,
        image_shape=(100, 200),
        ring_boundaries_mm=[2.4, 2.6, 3.1, 4.0],
        ring_widths_mm_bark_to_pith=[0.2, 0.5, 0.8],
        exported_widths_mm_oldest_to_newest=[0.8, 0.5, 0.2],
        is_finalized=True,
    )
    path = tmp_path / "session-v2.json"
    session.save(path)

    with pytest.raises(ValueError, match="inconsistent with its millimeter boundaries"):
        load_measurement_session(path)


def test_measurement_session_v2_requires_millimeter_boundaries(tmp_path):
    session = MeasurementSession(
        image_path="sample.tiff",
        dpi=1200,
        image_shape=(100, 200),
        schema_version=2,
        ring_widths_mm_bark_to_pith=[0.2, 0.5],
        exported_widths_mm_oldest_to_newest=[0.5, 0.2],
        is_finalized=True,
    )
    path = tmp_path / "session-v2.json"
    session.save(path)

    with pytest.raises(ValueError, match="no millimeter ring boundaries"):
        load_measurement_session(path)


def test_legacy_measurement_session_keeps_pixel_and_dpi_width_check(tmp_path):
    widths = np.array([10, 20], dtype=float) * 25.4 / 1200
    path = tmp_path / "legacy-session.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dpi": 1200,
                "ring_boundaries_px": [0, 10, 30],
                "ring_widths_mm_bark_to_pith": widths.tolist(),
                "exported_widths_mm_oldest_to_newest": widths[::-1].tolist(),
            }
        ),
        encoding="utf-8",
    )

    assert np.allclose(load_measurement_session(path)["width"], widths[::-1])


def test_measurements_csv_preserves_an_explicit_interior_missing_ring(tmp_path):
    path = tmp_path / "measurements.csv"
    path.write_text("ring_index,width_mm\n1,1.0\n2,\n3,0.8\n", encoding="utf-8")

    widths = load_measurement_values(path)

    assert widths[0] == 1.0
    assert np.isnan(widths[1])
    assert widths[2] == 0.8


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("ring_index,width_mm\n1,1.0\n3,0.8\n", "consecutive"),
        ("ring_index,width_mm\n1,1.0\n1,0.8\n", "consecutive"),
        ("ring_index,calendar_year,width_mm\n1,1800,1.0\n2,1802,0.8\n", "consecutive"),
        ("ring_index,width_mm\n1,1.0\n2,-0.8\n", "Negative ring width"),
        ("ring_index,width_mm\n1,1.0\n2,inf\n", "Non-finite ring width"),
        ("ring_index,width_mm\n1,\n2,0.8\n", "leading or trailing gaps"),
    ],
)
def test_measurement_csv_rejects_invalid_coordinates_or_widths(tmp_path, contents, message):
    path = tmp_path / "measurements.csv"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_measurement_values(path)


def test_measurement_session_rejects_noncanonical_orientation(tmp_path):
    path = tmp_path / "sample.session.json"
    path.write_text(
        json.dumps(
            {
                "export_orientation": "bark_to_pith",
                "exported_widths_mm_oldest_to_newest": [1.0, 0.8],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="oldest_to_newest"):
        load_measurement_values(path)


def test_session_and_csv_resolver_uses_full_dotted_scan_stem_and_checks_agreement(tmp_path):
    scan = tmp_path / "beam.2.tif"
    widths = np.array([1.0004, 0.8003, 0.8996])
    session = tmp_path / "beam.2.measurements.session.json"
    session.write_text(
        json.dumps(
            {
                "image_path": str(scan),
                "export_orientation": "oldest_to_newest",
                "exported_widths_mm_oldest_to_newest": widths.tolist(),
            }
        ),
        encoding="utf-8",
    )
    csv = tmp_path / "beam.2.measurements.csv"
    widths_to_csv(widths, output_path=csv)

    assert resolve_scan_measurement_artifact(scan) == session

    csv.write_text("ring_index,width_mm\n1,1.0\n2,0.7\n3,0.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contain different widths"):
        resolve_scan_measurement_artifact(scan)


def test_scan_resolver_rejects_a_session_for_a_different_image(tmp_path):
    scan = tmp_path / "sample.tif"
    session = tmp_path / "sample.session.json"
    session.write_text(
        json.dumps(
            {
                "image_path": "different.tif",
                "exported_widths_mm_oldest_to_newest": [1.0, 0.8],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="belongs to different.tif"):
        resolve_scan_measurement_artifact(scan)


def test_width_only_csv_retains_interior_blank_line(tmp_path):
    path = tmp_path / "widths.csv"
    path.write_text("width_mm\n1.5\n\n2.0\n")
    np.testing.assert_allclose(load_measurement_values(path), [1.5, np.nan, 2.0])


@pytest.mark.parametrize("header", ["width,width", "width,width_mm", "width,", "width, WIDTH "])
def test_ambiguous_width_headers_are_rejected_before_column_renaming(tmp_path, header):
    path = tmp_path / "widths.csv"
    path.write_text(f"{header}\n0.1,0.2\n")
    with pytest.raises(ValueError, match="header|Ambiguous"):
        load_measurement_values(path)


def test_dataframe_entry_point_rejects_coordinate_gaps_before_matching(tmp_path):
    import pandas as pd

    from dendro.crossdating.matcher import date_measurements

    frame = pd.DataFrame({"ring_index": [1, 3], "width_mm": [1, 2]})
    with pytest.raises(ValueError, match="consecutive"):
        date_measurements(frame, tmp_path)
    assert list(frame.columns) == ["ring_index", "width_mm"]
