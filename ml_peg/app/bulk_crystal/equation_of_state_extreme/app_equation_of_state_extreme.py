"""Run extreme compression and tension EOS benchmark app."""

from __future__ import annotations

from dash import ALL, Input, Output, callback, callback_context
from dash.dcc import Graph
from dash.exceptions import PreventUpdate
from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_cell
from ml_peg.app.utils.load import read_json
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
BENCHMARK_NAME = "Equation of state (compression and tension)"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/"
    "benchmarks/bulk_crystal.html#equation-of-state-extreme"
)
DATA_PATH = APP_ROOT / "data" / "bulk_crystal" / "equation_of_state_extreme"
PT_TYPE = "eos-extreme-periodic-table"
CURVE_ID = f"{BENCHMARK_NAME}-pressure-curve"
METRICS = [
    ("Compression P MAE (PBE)", "p_mae_pbe_periodic_table"),
    ("Compression P MAE (r2SCAN)", "p_mae_r2scan_periodic_table"),
    ("Unphysical Turning Points", "turning_points_periodic_table"),
]
INFO_PATH = DATA_PATH / "info.json"


class EquationOfStateExtremeApp(BaseApp):
    """Extreme compression and tension EOS benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks for table cells and per-element P(V) plots."""
        cell_to_plot = {}
        for model in MODELS:
            plots = {}
            for column_id, file_stem in METRICS:
                path = DATA_PATH / model / f"{file_stem}.json"
                if path.exists():
                    plots[column_id] = Graph(
                        id={"type": PT_TYPE, "model": model, "metric": file_stem},
                        figure=read_json(path),
                    )
            if plots:
                cell_to_plot[model] = plots

        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            cell_to_plot=cell_to_plot,
        )

        @callback(
            Output(CURVE_ID, "children"),
            Input({"type": PT_TYPE, "model": ALL, "metric": ALL}, "clickData"),
            prevent_initial_call=True,
        )
        def show_pressure_curves(_):
            """
            Show the P(V) curves of the clicked element for the selected model.

            Parameters
            ----------
            _ : Any
                Click data from the periodic table; callback context identifies
                the clicked element and model.

            Returns
            -------
            Div
                Dash container holding the element P(V) figure.
            """
            triggered_id = callback_context.triggered_id
            if not isinstance(triggered_id, dict):
                raise PreventUpdate
            click_data = callback_context.triggered[0]["value"]
            if not click_data or not click_data.get("points"):
                raise PreventUpdate
            element = click_data["points"][0].get("text", "").split("<br>")[0].strip()
            if not element or len(element) > 3:
                raise PreventUpdate
            model = triggered_id["model"]
            fig_path = DATA_PATH / model / f"{element}_eos_extreme_figure.json"
            if not fig_path.exists():
                return Div(f"No data for {element} / {model}.")
            return Div(Graph(figure=read_json(str(fig_path))))


def get_app() -> EquationOfStateExtremeApp:
    """
    Build extreme EOS benchmark Dash app.

    Returns
    -------
    EquationOfStateExtremeApp
        Benchmark layout and callback registration instance.
    """
    return EquationOfStateExtremeApp(
        name=BENCHMARK_NAME,
        description=(
            "Hydrostatic pressure P(V) and energy-volume curves of ACWF elemental "
            "solids across 0.70-1.30 V0 against PBE and r2SCAN DFT references, "
            "detecting compression softening and unphysical turning points."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "eos_extreme_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=CURVE_ID),
        ],
        info_path=INFO_PATH,
    )
