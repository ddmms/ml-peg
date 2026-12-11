"""Run WBM materials-discovery benchmark app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_cell
from ml_peg.app.utils.load import read_density_plot_for_model
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
BENCHMARK_NAME = "Materials discovery (WBM)"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/"
    "benchmarks/bulk_crystal.html#materials-discovery-wbm"
)
DATA_PATH = APP_ROOT / "data" / "bulk_crystal" / "materials_discovery"
METRICS = ("Stability F1", "DAF", "Energy above hull MAE")


class MaterialsDiscoveryApp(BaseApp):
    """WBM materials-discovery benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        density_plots = {}
        for model in MODELS:
            graph = read_density_plot_for_model(
                filename=DATA_PATH / "figure_e_hull_density.json",
                model=model,
                id=f"{BENCHMARK_NAME}-{model}-density",
            )
            if graph is not None:
                density_plots[model] = dict.fromkeys(METRICS, graph)

        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            cell_to_plot=density_plots,
        )


def get_app() -> MaterialsDiscoveryApp:
    """
    Get WBM materials-discovery benchmark app layout and callback registration.

    Returns
    -------
    MaterialsDiscoveryApp
        Benchmark layout and callback registration.
    """
    return MaterialsDiscoveryApp(
        name=BENCHMARK_NAME,
        test_suite_ids="matbench-discovery",
        description=(
            "Stability of hypothetical crystals from the WBM dataset, relaxed from "
            "their unrelaxed structures, against the Materials Project hull (PBE)."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "materials_discovery_metrics_table.json",
        info_path=DATA_PATH / "info.json",
        extra_components=[Div(id=f"{BENCHMARK_NAME}-figure-placeholder")],
    )
