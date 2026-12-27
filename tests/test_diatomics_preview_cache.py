"""Test diatomic plots, cached previews and data downloads."""

from __future__ import annotations

from base64 import b64decode
import csv
import json
from types import SimpleNamespace

from dash.exceptions import PreventUpdate
import pandas as pd
import pytest

from ml_peg.analysis.physicality.diatomics import analyse_diatomics as analysis
from ml_peg.app.physicality.diatomics import app_diatomics as app
from ml_peg.app.physicality.diatomics import curve_utils as curves
from ml_peg.app.physicality.diatomics.download_utils import download_curves


@pytest.fixture
def preview(tmp_path, monkeypatch):
    """Count renders with source-dependent output, avoiding Matplotlib allocations."""
    curves._cached_preview_png.cache_clear()
    calls = []

    def load(curve_dir, model_name, element_value):
        files = curves.selected_curve_files(curve_dir, model_name, element_value)
        if not files:
            raise PreventUpdate
        calls.append((model_name, element_value))
        return b"".join(path.read_bytes() for path in files)

    monkeypatch.setattr(curves, "load_curves", load)
    monkeypatch.setattr(curves, "build_gallery", lambda data, *args: (data, args[-1]))
    monkeypatch.setattr(curves, "figure_to_bytes", lambda data, *args, **kwargs: data)
    for model in ("A", "B"):
        folder = tmp_path / model
        folder.mkdir()
        for pair in ("H-H", "H-O", "O-O"):
            (folder / f"{pair}.json").write_text(f"{model}:{pair}")
    yield tmp_path, calls
    curves._cached_preview_png.cache_clear()


def get(root, model="A", element=None, quantity=curves.ENERGY):
    """Request a normal screen preview."""
    return curves._preview_png(root, model, element, quantity)


def test_repeat_selection_and_model_separation(preview):
    """Repeated selections reuse bytes without mixing models or element views."""
    root, calls = preview
    overview = get(root)
    assert get(root) == overview
    assert get(root, quantity=curves.FORCE) != overview
    assert get(root, "B") != overview
    assert get(root, element="H") != overview
    assert len(calls) == 4


@pytest.mark.parametrize("change", ["edit", "add", "remove", "replace"])
def test_source_changes_invalidate(preview, change):
    """Changes to the selected dataset cannot return the previous cached image."""
    root, calls = preview
    old = get(root)
    path = root / "A/H-H.json"
    if change == "edit":
        path.write_text("new curve")
    elif change == "add":
        (root / "A/C-C.json").write_text("new curve")
    elif change == "remove":
        path.unlink()
    else:
        replacement = root / "replacement.json"
        replacement.write_text("new curve")
        replacement.replace(path)
    assert get(root) != old
    assert len(calls) == 2


def test_unrelated_curve_does_not_invalidate(preview):
    """Editing a heteronuclear curve leaves the homonuclear preview cached."""
    root, calls = preview
    old = get(root)
    (root / "A/H-O.json").write_text("new heteronuclear curve")
    assert get(root) == old
    assert len(calls) == 1


def test_missing_data_recovers(preview):
    """An empty selection is not cached and becomes available when data arrives."""
    root, calls = preview
    with pytest.raises(PreventUpdate):
        get(root, element="C")
    (root / "A/C-C.json").write_text("new curve")
    assert get(root, element="C")[0] == b"new curve"
    assert len(calls) == 1


def test_cache_is_bounded(preview):
    """Visiting many model previews evicts older entries."""
    root, calls = preview
    for number in range(18):
        folder = root / str(number)
        folder.mkdir()
        (folder / "H-H.json").write_text(str(number))
        get(root, str(number))
    assert curves._cached_preview_png.cache_info().currsize == 16
    get(root, "0")
    assert len(calls) == 19


def test_file_removed_before_stat(preview, monkeypatch):
    """A disappearing source still allows the remaining curves to render."""
    root, calls = preview
    select = curves.selected_curve_files
    missing = root / "A/H-H.json"

    def remove_after_selection(*args):
        paths = select(*args)
        missing.unlink(missing_ok=True)
        return paths

    monkeypatch.setattr(curves, "selected_curve_files", remove_after_selection)
    assert get(root)[0] == b"A:O-O"
    assert len(calls) == 1


def test_reference_invalidates_preview(preview):
    """Replacing existing PBE data invalidates the cached gallery."""
    root, calls = preview
    path = root / "pbe.json"
    path.write_text("first")
    get(root)
    path.write_text("second")
    get(root)
    assert len(calls) == 2


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    """Generate an intentionally unsorted reference on a different distance grid."""
    folder = tmp_path / "A"
    folder.mkdir()
    for pair in ("H-H", "O-O", "H-O"):
        (folder / f"{pair}.json").write_text(
            '{"distance":[1,6],"energy":[-8,-5],"force_parallel":[3,1]}'
        )
    ref = pd.DataFrame(
        {"distance": [6, 0.8, 2], "energy": [-3, 1, -7], "force_parallel": [-1, 12, -2]}
    )
    monkeypatch.setattr(analysis, "CURVE_PATH", tmp_path)
    monkeypatch.setattr(analysis, "load_reference", lambda: {"H-H": ref})
    analysis.collect_metrics({})
    return tmp_path


@pytest.mark.parametrize(
    ("quantity", "prediction", "reference"),
    [(curves.ENERGY, [-3, 0], [4, -4, 0]), (curves.FORCE, [3, 1], [12, -2, -1])],
)
def test_reference_overlay(gallery, quantity, prediction, reference, monkeypatch):
    """Enlarging a cell preserves both grids, energy zeros and unshifted forces."""
    data = curves.load_curves(gallery, "A", None)
    fig, cells = curves.build_gallery(data, "A", None, quantity)
    hydrogen, oxygen = fig.axes
    assert [ax.get_title() for ax in fig.axes] == ["H", "O"]
    assert cells[0][0] == "H-H" and cells[1][15] == "O-O"
    assert len(oxygen.lines) == 2  # model and zero line
    assert len(fig.legends) == 1
    model, pbe, _ = hydrogen.lines
    assert pbe.is_dashed() and not model.is_dashed()
    monkeypatch.setattr(curves, "_preview_png", lambda *args: (b"png", cells))
    table = curves.curve_figure(gallery, "A", None, quantity, None)
    targets = table.data[0].customdata
    assert targets[-1][0] == "H-H" and targets[-2][15] == "O-O"
    assert targets[-1][1] is None
    detail = curves.curve_figure(gallery, "A", None, quantity, targets[-1][0])
    assert [trace.name for trace in detail.data] == ["A", "PBE"]
    for axis_line, trace, grid, values in (
        (model, detail.data[0], [1, 6], prediction),
        (pbe, detail.data[1], [0.8, 2, 6], reference),
    ):
        assert list(axis_line.get_xdata()) == list(trace.x) == grid
        assert list(axis_line.get_ydata()) == list(trace.y) == values


def test_metric_selection(monkeypatch):
    """Metric clicks select the row ID and quantity without hijacking other cells."""
    callbacks = {}
    monkeypatch.setattr(
        app,
        "callback",
        lambda *args, **kwargs: lambda fn: callbacks.setdefault(fn.__name__, fn),
    )
    page = SimpleNamespace(table_id="test", metrics=analysis.DEFAULT_THRESHOLDS)
    app.DiatomicsApp.register_callbacks(page)
    select = callbacks["_select_metric"]
    for metric in page.metrics:
        force = metric in {"Force flips", "Force MAE vs PBE", "Force-energy mismatch"}
        assert select({"row_id": "B", "column_id": metric}) == (
            "B",
            curves.FORCE if force else curves.ENERGY,
            None,
        )
    with pytest.raises(PreventUpdate):
        select({"column_id": "MLIP"})


@pytest.mark.parametrize("forces", [[90, None, -50, -30], [80, 80, 80, 80]])
def test_enlarged_force_range(gallery, forces):
    """Detail and export fit both curves while the overview retains a common scale."""
    (gallery / "A/H-H.json").write_text(
        json.dumps(
            {"distance": [1, 2, 3, 6], "energy": [1, 2, 3, 0], "force_parallel": forces}
        )
    )
    data = curves.load_curves(gallery, "A", None, "H-H")
    overview, _ = curves.build_gallery(data, "A", None, curves.FORCE)
    assert overview.axes[0].get_ylim() == curves.LIMITS[curves.FORCE]
    export, _ = curves.build_gallery(data, "A", None, curves.FORCE, "H-H")
    plot = curves.curve_figure(gallery, "A", None, curves.FORCE, "H-H")
    low, high = plot.layout.yaxis.range
    assert export.axes[0].get_ylim() == (low, high)
    assert all(low < value < high for value in [*forces, 12, -2] if value is not None)


def test_download_curves(gallery):
    """CSV and JSON label PBE separately and retain its extra sample."""
    args = (gallery, "A", "H", curves.FORCE)
    rows = list(
        csv.DictReader(download_curves(*args, "H-H", "csv")["content"].splitlines())
    )
    assert [row["model"] for row in rows] == ["A", "A", "PBE", "PBE", "PBE"]
    assert {row["view"] for row in rows} == {"homonuclear"}
    assert [float(row["distance"]) for row in rows] == [1, 6, 0.8, 2, 6]
    assert [float(row["force_parallel"]) for row in rows] == [3, 1, 12, -2, -1]
    mixed = json.loads(download_curves(*args, None, "json")["content"])
    assert mixed["view"] == "mixed"
    homo, hetero = mixed["pairs"]
    assert homo["view"] == "homonuclear" and hetero["view"] == "heteronuclear"
    for curve in mixed["pairs"]:
        selected = json.loads(download_curves(*args, curve["pair"], "json")["content"])
        assert selected["view"] == curve["view"]
    rows = csv.DictReader(download_curves(*args, None, "csv")["content"].splitlines())
    assert {(row["pair"], row["view"]) for row in rows} == {
        ("H-H", "homonuclear"),
        ("H-O", "heteronuclear"),
    }
    assert homo["pbe"]["shifted_energy"] == [4, -4, 0]
    assert homo["pbe"]["force_parallel"] == [12, -2, -1]
    assert "pbe" not in hetero
    svg = b64decode(download_curves(*args, "H-H", "svg")["content"])
    assert b"Projected force" in svg and b"PBE" in svg


@pytest.mark.parametrize(
    ("distances", "energies"),
    [
        ([1, 5], [-8, -2]),
        ([1, 6], [-8, None]),
        ([1, 2, 6], [-8, None, -2]),
        ([1, 6], []),
        ([], []),
    ],
)
def test_failed_model_has_no_reference_only_plot(tmp_path, distances, energies):
    """Only show PBE alongside a drawable model curve with a 6 Å zero."""
    folder = tmp_path / "A"
    folder.mkdir()
    (tmp_path / "pbe.json").write_text('{"H-H":{"distance":[1,6],"energy":[1,-2]}}')
    (folder / "H-H.json").write_text(
        json.dumps({"distance": distances, "energy": energies})
    )
    (folder / "H-O.json").write_text('{"distance":[1,6],"energy":[1,-2]}')
    data = curves.load_curves(tmp_path, "A", "H")
    fig, cells = curves.build_gallery(data, "A", "H", curves.ENERGY)
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["Model"]
    assert cells[0][0] is None and cells[1][15] == "H-O"


def test_missing_reference(tmp_path):
    """Missing PBE data affects only views with homonuclear pairs."""
    folder = tmp_path / "A"
    folder.mkdir()
    (folder / "H-O.json").write_text('{"distance":[1,6],"energy":[1,-2]}')
    get(tmp_path, element="H")
    (folder / "H-H.json").write_text('{"distance":[1,6],"energy":[1,-2]}')
    with pytest.raises(PreventUpdate, match="pbe.json"):
        get(tmp_path, element="H")


def test_reference_failure_preserves_gallery(gallery, monkeypatch):
    """A failed fetch leaves the last published reference and model curves intact."""
    previous = (gallery / "pbe.json").read_bytes()

    def unavailable():
        raise OSError("offline")

    monkeypatch.setattr(analysis, "load_reference", unavailable)
    monkeypatch.setattr(
        analysis, "persist_diatomics_pair_data", lambda: pytest.fail("wrote models")
    )
    with pytest.raises(OSError, match="offline"):
        analysis.collect_metrics()
    assert (gallery / "pbe.json").read_bytes() == previous


def test_force_does_not_require_energy_zero(gallery):
    """A missing endpoint energy leaves forces and valid JSON available."""
    (gallery / "A/H-H.json").write_text(
        '{"distance":[1,6],"energy":[1,NaN],"force_parallel":[2,-1]}'
    )
    fig = curves.curve_figure(gallery, "A", None, curves.FORCE, "H-H")
    assert list(fig.data[0].y) == [2, -1]
    result = download_curves(gallery, "A", None, curves.FORCE, "H-H", "json")
    curve = json.loads(result["content"])["pairs"][0]
    assert curve["energy"] == [1, None]
    assert curve["shifted_energy"] == [None, None]
