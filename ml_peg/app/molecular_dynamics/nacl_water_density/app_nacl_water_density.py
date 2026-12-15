"""Display NaCl water densities using the liquid-density app pattern."""

from __future__ import annotations

import json

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import (
    plot_from_table_column,
    struct_from_scatter,
)
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "NaCl Water Density"
DATA_PATH = APP_ROOT / "data/molecular_dynamics/nacl_water_density"
DOCS_URL = "https://ddmms.github.io/ml-peg/user_guide/benchmarks/molecular_dynamics.html#nacl-water-density"


class NaClWaterDensityApp(BaseApp):
    """NaCl density app layout and structure callbacks."""

    def register_callbacks(self) -> None:
        """Show the density parity plot and the clicked model's structure."""
        scatter = read_plot(
            DATA_PATH / "figure_nacl_water_density.json",
            id=f"{BENCHMARK_NAME}-figure",
        )
        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={"MAE": scatter},
        )
        struct_from_scatter(
            scatter_id=f"{BENCHMARK_NAME}-figure",
            struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
            structs=self.info.get("structure_assets", {}) if self.info else {},
            mode="struct",
        )


def get_app() -> NaClWaterDensityApp:
    """
    Get the NaCl density benchmark layout and callbacks.

    Returns
    -------
    NaClWaterDensityApp
        Density benchmark app.
    """
    info = json.loads((DATA_PATH / "info.json").read_text())
    description = (
        "Performance in predicting aqueous NaCl densities versus molality. "
        "Reference data are NIST ThermoML experimental densities, "
        "interpolated to 298 K."
    )
    if info.get("smoke_test_data"):
        description += " Current results use ten-step test trajectories."
    if info.get("reference_provisional"):
        description += " Experimental reference values are provisional."
    return NaClWaterDensityApp(
        name=BENCHMARK_NAME,
        description=description,
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "nacl_water_density_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=DATA_PATH / "info.json",
        framework_ids="mace-polar-1",
    )
