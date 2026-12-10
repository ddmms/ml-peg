"""Unit tests for partial element filtering of benchmark tables."""

from __future__ import annotations

from copy import deepcopy
import json
from math import isnan
from pathlib import Path

from dash._utils import to_json
from dash.html import Div
import numpy as np
import plotly.graph_objects as go
import pytest

from ml_peg import analysis
from ml_peg.analysis.utils.decorators import plot_parity
from ml_peg.analysis.utils.utils import calc_table_scores, mae
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.filtering import (
    drop_unavailable_models,
    keep_mask,
    subset_list,
    subset_values,
    values_from_json,
    values_from_parity,
    write_values,
)
from ml_peg.app.utils.plot_helpers import PARITY_LINE_NAME

SYSTEMS = ["sys_a", "sys_b", "sys_c"]
REF = [1.0, 2.0, 3.0]
PREDS = {"model_a": [1.5, 2.5, 2.0], "model_b": [0.5, 2.0, 3.5]}


def _parity_figure(*, ref_on_x: bool = True, extras: bool = True) -> go.Figure:
    """Build a parity figure in the shape `plot_parity` writes."""
    customdata = [[system] for system in SYSTEMS]
    figure = go.Figure()
    for name, preds in PREDS.items():
        x, y = (REF, preds) if ref_on_x else (preds, REF)
        figure.add_trace(
            go.Scatter(x=x, y=y, name=name, mode="markers", customdata=customdata)
        )
    if extras:
        # A model with no results, and the y=x guide
        figure.add_trace(
            go.Scatter(x=[], y=[], name="model_empty", customdata=customdata)
        )
        figure.add_trace(
            go.Scatter(x=[0, 4], y=[0, 4], name=PARITY_LINE_NAME, mode="lines")
        )
    return figure


def test_values_from_parity_reads_full_precision() -> None:
    """Values come back exactly as plotted, keyed by model."""
    labels, values = values_from_parity(_parity_figure())

    assert labels == SYSTEMS
    assert values == {"ref": REF} | PREDS


def test_values_from_parity_detects_swapped_axes() -> None:
    """Figures predating the axis swap are read the same way.

    The reference is identified as the axis every trace shares, so predictions are
    never returned as references.
    """
    assert values_from_parity(_parity_figure(ref_on_x=False)) == values_from_parity(
        _parity_figure()
    )


def test_values_from_parity_skips_guide_and_empty_traces() -> None:
    """The y=x guide and result-less models are left out of the values."""
    _, values = values_from_parity(_parity_figure())

    assert PARITY_LINE_NAME not in values
    assert "model_empty" not in values


def test_values_from_parity_accepts_dict_figure() -> None:
    """A figure loaded by `read_plot` is a dict, not a `go.Figure`."""
    figure = _parity_figure()

    assert values_from_parity(figure.to_plotly_json()) == values_from_parity(figure)


def test_values_from_parity_restores_nan() -> None:
    """Points a model failed come back as NaN, not the null the figure stores."""
    figure = _parity_figure(extras=False)
    figure.data[0].y = [1.5, float("nan"), 2.0]

    _, values = values_from_parity(json.loads(figure.to_json()))

    assert isnan(values["model_a"][1])
    assert isnan(mae(values["ref"], values["model_a"]))


def test_values_from_parity_reads_numpy_backed_traces() -> None:
    """Traces plotted from numpy arrays are stored as base64, not as lists."""
    figure = go.Figure()
    for name, preds in PREDS.items():
        figure.add_trace(
            go.Scatter(
                x=np.array(REF),
                y=np.array(preds),
                name=name,
                mode="markers",
                customdata=[[system] for system in SYSTEMS],
            )
        )

    assert "bdata" in json.loads(figure.to_json())["data"][0]["x"]
    assert values_from_parity(json.loads(figure.to_json())) == (
        SYSTEMS,
        {"ref": REF} | PREDS,
    )


def test_values_from_parity_rejects_mismatched_systems() -> None:
    """Traces covering different systems cannot share a mask."""
    figure = _parity_figure(extras=False)
    figure.data[1].customdata = [["other"], ["systems"], ["entirely"]]

    with pytest.raises(ValueError, match="different systems"):
        values_from_parity(figure)


def test_values_from_parity_rejects_unshared_axes() -> None:
    """Neither axis being shared means the reference cannot be identified."""
    figure = _parity_figure(extras=False)
    figure.data[1].x = [9.0, 9.5, 9.9]

    with pytest.raises(ValueError, match="No parity axis is shared"):
        values_from_parity(figure)


def test_plot_parity_defers_callable_hoverdata(tmp_path: Path) -> None:
    """Hover data is read when the plot is built, not when the module is imported.

    Apps import the analysis' metric functions, so reading the calculation
    outputs at import would break the app wherever they are absent.
    """
    calls = []

    def read_outputs() -> dict[str, list]:
        calls.append(None)
        return {"System": SYSTEMS}

    @plot_parity(filename=tmp_path / "parity.json", hoverdata=read_outputs)
    def results() -> dict[str, list]:
        return {"ref": REF} | PREDS

    assert not calls

    results()
    assert calls == [None]

    figure = json.loads((tmp_path / "parity.json").read_text())
    assert values_from_parity(figure) == (SYSTEMS, {"ref": REF} | PREDS)


def test_write_values_round_trip(tmp_path: Path) -> None:
    """Values written by the analysis read back unchanged."""
    path = tmp_path / "values.json"
    write_values(path, SYSTEMS, {"ref": REF} | PREDS)

    assert values_from_json(path) == (SYSTEMS, {"ref": REF} | PREDS)


def test_write_values_preserves_models_when_updating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Updating in place keeps models outside the run, as saved tables do."""
    path = tmp_path / "values.json"
    write_values(path, SYSTEMS, {"ref": REF, "model_a": PREDS["model_a"]})

    monkeypatch.setattr(analysis, "update_results", True)
    write_values(path, SYSTEMS, {"ref": REF, "model_b": PREDS["model_b"]})

    assert values_from_json(path) == (SYSTEMS, {"ref": REF} | PREDS)


def test_write_values_discards_stale_systems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Values saved against different systems cannot be merged in."""
    path = tmp_path / "values.json"
    write_values(path, SYSTEMS, {"ref": REF, "model_a": PREDS["model_a"]})

    monkeypatch.setattr(analysis, "update_results", True)
    write_values(path, ["only_one"], {"ref": [1.0], "model_b": [2.0]})

    assert values_from_json(path) == (["only_one"], {"ref": [1.0], "model_b": [2.0]})


def test_keep_mask_and_subsets() -> None:
    """Systems containing a deselected element are dropped from every list."""
    system_elements = [["Fe", "O"], ["C", "H"], ["O", "H"]]
    keep = keep_mask(system_elements, ["Fe"])

    assert keep == [False, True, True]
    assert subset_list(SYSTEMS, keep) == ["sys_b", "sys_c"]
    assert subset_values({"ref": REF}, keep) == {"ref": [2.0, 3.0]}


def test_drop_unavailable_models() -> None:
    """Models the values do not cover are left unset rather than reported."""
    metrics = {"MAE": {"model_a": 1.0, "model_missing": float("nan")}}

    assert drop_unavailable_models(metrics, {"ref": REF} | PREDS) == {
        "MAE": {"model_a": 1.0}
    }


class _StubApp(BaseApp):
    """Benchmark app recomputing a metric as the number of systems kept."""

    partial = True
    recomputed: dict[str, dict] | None = None

    def register_callbacks(self) -> None:
        """Register no callbacks."""

    def recompute_metrics(
        self, keep: list[bool]
    ) -> dict[str, dict[str, float | None]] | None:
        """Report how many systems survived, for each model."""
        if not self.partial:
            return None
        if self.recomputed is not None:
            return self.recomputed
        return {"MAE": {"model_a": float(sum(keep))}}


def _build_app(tmp_path: Path, rows: list[dict]) -> _StubApp:
    """Build an app over three systems, two of which contain iron."""
    table_path = tmp_path / "table.json"
    table_path.write_text(
        json.dumps(
            {
                "data": rows,
                "columns": [
                    {"name": "MLIP", "id": "MLIP"},
                    {"name": "MAE", "id": "MAE"},
                ],
                "thresholds": {"MAE": {"good": 0.0, "bad": 1.0, "unit": "eV"}},
                "tooltip_header": {},
                "weights": {"MAE": 1.0},
            }
        )
    )
    info_path = tmp_path / "info.json"
    info_path.write_text(json.dumps({"elements": [["Fe", "O"], ["C"], ["Fe"]]}))

    return _StubApp(
        name="Stub",
        description="Stub benchmark",
        table_path=table_path,
        extra_components=[Div(id="stub")],
        info_path=info_path,
    )


@pytest.fixture
def stub_app(tmp_path: Path) -> _StubApp:
    """Build an app holding one model with a result."""
    return _build_app(tmp_path, [{"MLIP": "model_a", "id": "model_a", "MAE": 10.0}])


@pytest.fixture
def failed_model_app(tmp_path: Path) -> _StubApp:
    """Build an app whose second model failed every system."""
    return _build_app(
        tmp_path,
        [
            {"MLIP": "model_a", "id": "model_a", "MAE": 10.0},
            {"MLIP": "model_failed", "id": "model_failed", "MAE": "NaN"},
        ],
    )


def test_filter_restores_originals_when_nothing_overlaps(stub_app: _StubApp) -> None:
    """A filter touching none of the benchmark's elements changes nothing."""
    assert [row["MAE"] for row in stub_app.filter_table(["Xe"])] == [10.0]
    assert [row["MAE"] for row in stub_app.filter_table([])] == [10.0]


def test_filter_recomputes_surviving_systems(stub_app: _StubApp) -> None:
    """Only the systems containing a deselected element are dropped."""
    assert [row["MAE"] for row in stub_app.filter_table(["Fe"])] == [1.0]


def test_filter_blanks_when_nothing_survives(stub_app: _StubApp) -> None:
    """Filtering every system reports None, meaning filtered, not NaN."""
    assert [row["MAE"] for row in stub_app.filter_table(["Fe", "C"])] == [None]


def test_filter_round_trip_restores_originals(stub_app: _StubApp) -> None:
    """Clearing a filter restores the original metrics, repeatably."""
    original = deepcopy(stub_app.original_data)

    for _ in range(3):
        assert [row["MAE"] for row in stub_app.filter_table(["Fe"])] == [1.0]
        assert stub_app.filter_table([]) == original

    # Recomputing must not consume the values it filters
    assert stub_app.table.data == original
    assert stub_app.original_data == original


def test_failed_metrics_survive_round_trip(stub_app: _StubApp) -> None:
    """A failed metric stays a failure after being stored and rescored."""
    stub_app.recomputed = {"MAE": {"model_a": float("nan")}}

    rows = stub_app.filter_table(["Fe"])
    assert rows[0]["MAE"] == "NaN"

    round_tripped = json.loads(to_json(rows))
    assert round_tripped[0]["MAE"] == "NaN"

    # With a model that holds a value, so the column is still scored
    scored = calc_table_scores(
        [*round_tripped, {"MLIP": "model_b", "id": "model_b", "MAE": 2.0}],
        {"MAE": 1.0},
        None,
    )
    assert scored[0]["Score"] == "NaN"
    assert scored[1]["Score"] == 2.0


def test_filter_recovers_failed_model(
    failed_model_app: _StubApp,
) -> None:
    """A model hidden for failing every system reappears once its failures go.

    Dropping the systems a model failed can leave it a valid metric, so the rows
    hidden at load have to be recomputed too, not just the visible ones.
    """
    app = failed_model_app
    assert [row["MLIP"] for row in app.table.data] == ["model_a"]

    app.recomputed = {"MAE": {"model_a": 1.0, "model_failed": 2.0}}
    rows = app.filter_table(["Fe"])
    assert [(row["MLIP"], row["MAE"]) for row in rows] == [
        ("model_a", 1.0),
        ("model_failed", 2.0),
    ]

    # Clearing the filter hides it again
    assert [row["MLIP"] for row in app.filter_table([])] == ["model_a"]


def test_unrecovered_models_stay_hidden(failed_model_app: _StubApp) -> None:
    """A model the filter cannot help holds nothing, so it is left out again.

    Benchmark tables render the rows they are given, so a row that gained
    nothing has to be dropped here rather than by the table.
    """
    app = failed_model_app
    app.recomputed = {"MAE": {"model_a": 1.0, "model_failed": float("nan")}}

    assert [row["MLIP"] for row in app.filter_table(["Fe"])] == ["model_a"]


def test_filtered_models_kept_as_rows(failed_model_app: _StubApp) -> None:
    """A model shown at load stays listed once filtering empties it."""
    app = failed_model_app
    app.recomputed = {"MAE": {"model_a": None, "model_failed": None}}

    assert [(row["MLIP"], row["MAE"]) for row in app.filter_table(["Fe"])] == [
        ("model_a", None)
    ]


def test_filter_blanks_without_partial_support(stub_app: _StubApp) -> None:
    """Benchmarks not opting in keep the all-or-nothing behaviour."""
    stub_app.partial = False

    assert [row["MAE"] for row in stub_app.filter_table(["Fe"])] == [None]
