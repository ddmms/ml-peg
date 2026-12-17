"""Display the AM26 scored table, with diagnostic heatmaps shown on click."""

from __future__ import annotations

from dash.html import Div, P

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_column
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "AM26"
DATA_PATH = APP_ROOT / "data" / "amorphous_materials" / "AM26"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/amorphous_materials.html#am26"
)


class AM26App(BaseApp):
    """Standard ML-PEG table; clicking a metric column shows its heatmap."""

    def register_callbacks(self) -> None:
        """Show the energy or force heatmap when its table column is clicked."""
        energy_heatmap = read_plot(
            DATA_PATH / "figure_energy_relrmse_heatmap.json",
            id=f"{BENCHMARK_NAME}-energy-relrmse-heatmap",
        )
        force_heatmap = read_plot(
            DATA_PATH / "figure_force_relrmse_heatmap.json",
            id=f"{BENCHMARK_NAME}-force-relrmse-heatmap",
        )
        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={
                "Mean Energy RelRMSE": energy_heatmap,
                "Mean Force RelRMSE": force_heatmap,
            },
        )


def get_app() -> AM26App:
    """
    Load the standard table, element metadata, and a heatmap placeholder.

    Returns
    -------
    AM26App
        Benchmark component discovered under the existing amorphous category.
    """
    return AM26App(
        name=BENCHMARK_NAME,
        description=(
            "Elementally aligned zero-shot energy and force errors across five AM26 "
            "amorphous-material systems."
        ),
        table_path=DATA_PATH / "am26_metrics_table.json",
        docs_url=DOCS_URL,
        info_path=DATA_PATH / "info.json",
        extra_components=[
            P(
                "Diagnostic heatmaps show all recorded models and do not "
                "follow table filters."
            ),
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
        ],
    )
