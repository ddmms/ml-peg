"""Run metal water interfaces app."""

from __future__ import annotations

import json
from warnings import warn

from dash import Input, Output, callback, dcc
from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.surfaces.copper_water_interface.app_copper_water_interface import (
    render_subplot_component,
)
from ml_peg.app.utils.build_callbacks import (
    plot_from_table_cell,
    plot_with_download_controls,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

# Get all models
MODELS = get_model_names(current_models)
BENCHMARK_NAME = "Metal Water Interfaces"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/"
    "surfaces.html#metal-water-interfaces"
)
DATA_PATH = APP_ROOT / "data" / "surfaces" / "metal_water_interfaces"
INFO_PATH = DATA_PATH / "info.json"
METRICS = ["density_score", "rdf_score"]
COMPARISON_ID = f"{BENCHMARK_NAME}-figure-plot-container"


class MetalWaterInterfacesApp(BaseApp):
    """Metal Water Interfaces benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        cell_plots = {}

        # Pre-generated bar figures for each model-metric pair, from @cell_to_bar
        for metric in METRICS:
            path = DATA_PATH / f"{metric}_bar.json"
            try:
                with open(path) as f:
                    interactive_data = json.load(f)
            except FileNotFoundError:
                continue
            except json.JSONDecodeError as exc:
                warn(f"Skipping unreadable {path}: {exc}", stacklevel=2)
                continue

            for model_name, model_data in interactive_data.get("models", {}).items():
                if model_name not in MODELS:
                    continue
                for metric_key, figure_data in model_data.get("figures", {}).items():
                    # The comparison sits inside the cell's plot, so selecting
                    # another cell replaces it rather than leaving it behind
                    graph = dcc.Graph(
                        id=f"{BENCHMARK_NAME}-figure-bar-{model_name}",
                        figure=figure_data,
                    )
                    cell_plots.setdefault(model_name, {})[metric_key] = Div(
                        [
                            plot_with_download_controls(graph),
                            Div(id=f"{COMPARISON_ID}-{model_name}"),
                        ]
                    )

        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            cell_to_plot=cell_plots,
        )

        # Show reference vs model curves when a bar is clicked
        for model_name in cell_plots:

            @callback(
                Output(f"{COMPARISON_ID}-{model_name}", "children"),
                Input(f"{BENCHMARK_NAME}-figure-bar-{model_name}", "clickData"),
                prevent_initial_call=True,
            )
            def show_comparison_plot(click_data, model_name=model_name):
                plot = render_subplot_component(click_data)
                if plot is None:
                    return None
                return Div([Div(f"Model: {model_name}"), plot])


def get_app() -> MetalWaterInterfacesApp:
    """
    Get Metal Water Interfaces benchmark app layout and callback registration.

    Returns
    -------
    MetalWaterInterfacesApp
        Benchmark layout and callback registration.
    """
    extra_components = [Div(id=f"{BENCHMARK_NAME}-figure-placeholder")]

    return MetalWaterInterfacesApp(
        name=BENCHMARK_NAME,
        description=(
            "Water density profiles and RDFs at Ag, Au, Pd, Pt and Rh (111) "
            "surfaces compared to RPBE-D3(0) AIMD."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "metal_water_interfaces_metrics_table.json",
        info_path=INFO_PATH,
        extra_components=extra_components,
    )
