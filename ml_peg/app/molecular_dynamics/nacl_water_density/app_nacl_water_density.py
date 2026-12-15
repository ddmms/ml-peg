"""Run the NaCl water density app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import (
    plot_from_table_column,
    struct_from_multi_scatters,
)
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "NaCl Water Density"
DOCS_URL = "https://ddmms.github.io/ml-peg/user_guide/benchmarks/molecular_dynamics.html#nacl-water-density"
DATA_PATH = APP_ROOT / "data" / "molecular_dynamics" / "nacl_water_density"
INFO_PATH = DATA_PATH / "info.json"


class NaClWaterDensityApp(BaseApp):
    """NaCl water density benchmark layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to show the curve and each model's final structure."""
        scatter = read_plot(
            DATA_PATH / "figure_nacl_water_density.json",
            id=f"{BENCHMARK_NAME}-figure",
        )

        # Use the saved trace order, including any models retained by --update.
        labels = self.info["filenames"] if self.info else []
        structs = []
        for trace in (scatter.figure or {}).get("data", []):
            model = trace["name"]
            structs.append(
                []
                if model == "Reference"
                else [
                    f"/assets/molecular_dynamics/nacl_water_density/{model}/{label}.xyz"
                    for label in labels
                ]
            )

        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={"MAE": scatter},
        )
        struct_from_multi_scatters(
            scatter_id=f"{BENCHMARK_NAME}-figure",
            struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
            structs=structs,
            mode="struct",
        )


def get_app() -> NaClWaterDensityApp:
    """
    Get the NaCl water density benchmark layout and callbacks.

    Returns
    -------
    NaClWaterDensityApp
        Benchmark layout and callback registration.
    """
    return NaClWaterDensityApp(
        name=BENCHMARK_NAME,
        description=(
            "Performance in predicting aqueous NaCl densities versus molality. "
            "Reference data are NIST ThermoML experimental densities, "
            "interpolated to 298 K."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "nacl_water_density_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
    )
