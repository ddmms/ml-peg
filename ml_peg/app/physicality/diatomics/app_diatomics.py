"""Run diatomics app."""

from __future__ import annotations

from dash import Input, Output, State, callback, ctx, dcc, no_update
from dash.exceptions import PreventUpdate
from dash.html import Div, Label
import plotly.graph_objects as go

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.physicality.diatomics.curve_utils import (
    ENERGY,
    FORCE,
    curve_figure,
    selected_curve_files,
)
from ml_peg.app.physicality.diatomics.download_utils import download_curves
from ml_peg.app.utils.build_components import build_data_download_controls
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
BENCHMARK_NAME = "Diatomics"
DATA_PATH = APP_ROOT / "data" / "physicality" / "diatomics"
CURVE_PATH = DATA_PATH / "curves"
OVERVIEW_LABEL = "Homonuclear diatomics"
MODEL_ID = "Diatomics-model-dropdown"
ELEMENT_ID = "Diatomics-element-dropdown"
PAIR_ID = "Diatomics-pair"
QUANTITY_ID = "Diatomics-quantity"
FIGURE_ID = "Diatomics-figure"
DATA_DOWNLOAD_ID = "Diatomics-curve-data-download"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/physicality.html#diatomics"
)
INFO_PATH = DATA_PATH / "info.json"


class DiatomicsApp(BaseApp):
    """Diatomics benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register gallery selection, plotting and download callbacks."""

        @callback(
            Output(MODEL_ID, "value"),
            Output(QUANTITY_ID, "value"),
            Output(self.table_id, "active_cell"),
            Input(self.table_id, "active_cell"),
            prevent_initial_call=True,
        )
        def _select_metric(cell: dict | None):
            """
            Open the clicked model's energy or force gallery.

            Parameters
            ----------
            cell
                Active cell in the metrics table.

            Returns
            -------
            tuple
                Model, quantity and cleared cell so it can be clicked again.
            """
            if not cell or cell.get("column_id") not in self.metrics:
                raise PreventUpdate
            quantity = FORCE if cell["column_id"].startswith("Force") else ENERGY
            return cell["row_id"], quantity, None

        @callback(
            Output(ELEMENT_ID, "options"),
            Output(ELEMENT_ID, "value"),
            Input(MODEL_ID, "value"),
        )
        def _elements(model: str):
            """
            List elements found in the selected model's pair filenames.

            Parameters
            ----------
            model
                Selected model.

            Returns
            -------
            tuple
                Options and default overview selection.
            """
            elements = {
                symbol
                for path in (CURVE_PATH / model).glob("*-*.json")
                for symbol in path.stem.split("-")
            }
            return [OVERVIEW_LABEL, *sorted(elements)], OVERVIEW_LABEL

        @callback(
            Output(PAIR_ID, "options"),
            Output(PAIR_ID, "value"),
            Input(MODEL_ID, "value"),
            Input(ELEMENT_ID, "value"),
            Input(FIGURE_ID, "clickData"),
        )
        def _pairs(model: str, view: str, click: dict | None):
            """
            Enlarge a clicked cell or reset the pair when changing tables.

            Parameters
            ----------
            model
                Selected model.
            view
                Overview label or element symbol.
            click
                Clicked point, if any.

            Returns
            -------
            tuple
                Available pairs and the enlarged pair.
            """
            if ctx.triggered_id == FIGURE_ID:
                if not click:
                    raise PreventUpdate
                return no_update, click["points"][0].get("customdata", no_update)
            files = selected_curve_files(
                CURVE_PATH, model, view if view != OVERVIEW_LABEL else None
            )
            return [path.stem for path in files], None

        @callback(
            Output(FIGURE_ID, "figure"),
            Input(MODEL_ID, "value"),
            Input(ELEMENT_ID, "value"),
            Input(QUANTITY_ID, "value"),
            Input(PAIR_ID, "value"),
        )
        def _plot(model: str, view: str, quantity: str, pair: str | None):
            """
            Plot the active table or pair.

            Parameters
            ----------
            model
                Selected model.
            view
                Overview label or element symbol.
            quantity
                Shifted energy or projected force.
            pair
                Pair to enlarge.

            Returns
            -------
            go.Figure
                Selected curves or a missing-data message.
            """
            try:
                return curve_figure(
                    CURVE_PATH,
                    model,
                    view if view != OVERVIEW_LABEL else None,
                    quantity,
                    pair,
                )
            except PreventUpdate as exc:
                fig = go.Figure()
                fig.add_annotation(text=str(exc), showarrow=False)
                fig.update_layout(xaxis_visible=False, yaxis_visible=False)
                return fig

        @callback(
            Output(f"{DATA_DOWNLOAD_ID}-download", "data"),
            Output(f"{DATA_DOWNLOAD_ID}-status", "children"),
            Input(f"{DATA_DOWNLOAD_ID}-button", "n_clicks"),
            State(f"{DATA_DOWNLOAD_ID}-format", "value"),
            State(MODEL_ID, "value"),
            State(ELEMENT_ID, "value"),
            State(QUANTITY_ID, "value"),
            State(PAIR_ID, "value"),
            prevent_initial_call=True,
            running=[(Output(f"{DATA_DOWNLOAD_ID}-button", "disabled"), True, False)],
        )
        def _download(
            clicks: int,
            fmt: str,
            model: str,
            view: str,
            quantity: str,
            pair: str | None,
        ):
            """
            Download data or an image for the selected view.

            Parameters
            ----------
            clicks
                Download button clicks.
            fmt
                Download format.
            model
                Selected model.
            view
                Overview label or element symbol.
            quantity
                Quantity for image exports.
            pair
                Enlarged pair, if any.

            Returns
            -------
            tuple
                Download payload and status text.
            """
            if not clicks:
                raise PreventUpdate
            try:
                return download_curves(
                    CURVE_PATH,
                    model,
                    view if view != OVERVIEW_LABEL else None,
                    quantity,
                    pair,
                    fmt,
                ), ""
            except PreventUpdate as exc:
                return no_update, str(exc)


def get_app() -> DiatomicsApp:
    """
    Get diatomics benchmark app layout and callback registration.

    Returns
    -------
    DiatomicsApp
        Benchmark layout and callback registration.
    """
    selectors = [
        ("Model", MODEL_ID, MODELS, MODELS[0], "270px"),
        ("Table", ELEMENT_ID, [OVERVIEW_LABEL], OVERVIEW_LABEL, "245px"),
        ("Enlarge pair", PAIR_ID, [], None, "155px"),
    ]
    controls = Div(
        [
            Div(
                [
                    Label(label, htmlFor=control_id),
                    dcc.Dropdown(
                        id=control_id,
                        options=options,
                        value=value,
                        clearable=value is None,
                        placeholder="All pairs",
                    ),
                ],
                style={"width": width},
            )
            for label, control_id, options, value, width in selectors
        ]
        + [
            dcc.RadioItems(
                id=QUANTITY_ID,
                options={ENERGY: "Energy", FORCE: "Force"},
                value=ENERGY,
                inline=True,
                labelStyle={"marginRight": "12px"},
            ),
            build_data_download_controls(
                DATA_DOWNLOAD_ID,
                formats=(
                    ("CSV", "csv"),
                    ("JSON", "json"),
                    ("PNG", "png"),
                    ("SVG", "svg"),
                ),
            ),
        ],
        style={
            "display": "flex",
            "flexWrap": "wrap",
            "gap": "16px",
            "alignItems": "end",
        },
    )
    extra_components = [
        controls,
        Div(
            "Click a metric to select its model and plot. Click a pair to enlarge it. "
            "Clear the pair to return to the table.",
            style={"margin": "14px 0", "fontSize": "0.9em"},
        ),
        dcc.Loading(
            dcc.Graph(
                id=FIGURE_ID,
                style={"height": "min(700px, 51vw)", "minHeight": "360px"},
                config={"displaylogo": False},
            ),
            type="circle",
        ),
    ]

    return DiatomicsApp(
        name=BENCHMARK_NAME,
        test_suite_ids=["mace-multihead", "mace-mp", "matbench-discovery"],
        description=(
            "Solid lines show model predictions and dashed lines show PBE. "
            "Energies are relative to 6 Å. Forces are projected along the bond."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "diatomics_metrics_table.json",
        extra_components=extra_components,
        info_path=INFO_PATH,
    )
