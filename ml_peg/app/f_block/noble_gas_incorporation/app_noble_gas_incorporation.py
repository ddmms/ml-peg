"""Run noble gas incorporation app."""

from __future__ import annotations

from dash import Dash
from dash.dcc import Graph
from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_cell, struct_from_scatter
from ml_peg.app.utils.load import read_json

BENCHMARK_NAME = "Noble Gas Incorporation"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/f_block.html"
    "#noble-gas-incorporation"
)
DATA_PATH = APP_ROOT / "data" / "f_block" / "noble_gas_incorporation"
INFO_PATH = DATA_PATH / "info.json"
SCATTER_PATH = DATA_PATH / "noble_gas_incorporation_scatter.json"
ASSETS_PREFIX = "/assets/f_block/noble_gas_incorporation"


class NobleGasIncorporationApp(BaseApp):
    """Noble gas incorporation benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        if not SCATTER_PATH.exists():
            return
        dataset = read_json(SCATTER_PATH)
        metric_labels = dataset.get("metrics", {})

        cell_to_plot = {}
        for model, model_data in dataset.get("models", {}).items():
            cell_to_plot[model] = {}
            for metric_key, figure in model_data.get("figures", {}).items():
                scatter_id = f"{BENCHMARK_NAME}-{model}-{metric_key}-figure"
                cell_to_plot[model][metric_labels.get(metric_key, metric_key)] = Graph(
                    id=scatter_id, figure=figure, config={"displaylogo": False}
                )

                # Point customdata holds the system label, which is the file stem
                points = model_data["metrics"][metric_key].get("points", [])
                struct_from_scatter(
                    scatter_id=scatter_id,
                    struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
                    structs={
                        point["id"]: f"{ASSETS_PREFIX}/{model}/{point['id']}.xyz"
                        for point in points
                    },
                    mode="struct",
                )

        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            cell_to_plot=cell_to_plot,
        )


def get_app() -> NobleGasIncorporationApp:
    """
    Get noble gas incorporation benchmark app layout and callback registration.

    Returns
    -------
    NobleGasIncorporationApp
        Benchmark layout and callback registration.
    """
    return NobleGasIncorporationApp(
        name=BENCHMARK_NAME,
        description=(
            "Incorporation energies of He, Kr and Xe at octahedral interstitial and "
            "bound Schottky defect sites in ThO2, UO2, NpO2 and PuO2."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "noble_gas_incorporation_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
    )


if __name__ == "__main__":
    # Create Dash app
    full_app = Dash(__name__, assets_folder=DATA_PATH.parent.parent)

    # Construct layout and register callbacks
    noble_gas_app = get_app()
    full_app.layout = noble_gas_app.layout
    noble_gas_app.register_callbacks()

    # Run app
    full_app.run(port=8055, debug=True)
