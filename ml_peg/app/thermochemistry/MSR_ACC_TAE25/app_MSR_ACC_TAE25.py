"""Run MSR-ACC/TAE25 app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_cell, struct_from_scatter
from ml_peg.app.utils.load import read_density_plot_for_model
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

# Get all models
MODELS = get_model_names(current_models)
BENCHMARK_NAME = "MSR-ACC/TAE25"
DOCS_URL = "https://ddmms.github.io/ml-peg/user_guide/benchmarks/thermochemistry.html#msr-acc-tae25"
DATA_PATH = APP_ROOT / "data" / "thermochemistry" / "MSR_ACC_TAE25"
INFO_PATH = DATA_PATH / "info.json"


class MSRACCTAE25App(BaseApp):
    """MSR-ACC/TAE25 benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        
        density_plots = {}
        for model in MODELS:
            plot = read_density_plot_for_model(
                DATA_PATH / "MSR_ACC_TAE25_density_plot.json",
                id=f"{BENCHMARK_NAME}-{model}-figure",
                model=model,
            )

            density_plots[model] = {"MAE": plot}

        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot=density_plots,
        )

        for model in MODELS:
            structs_dir = DATA_PATH / model
            structs = [
                f"/assets/thermochemistry/MSR_ACC_TAE25/{model}/{struct_file.stem}.xyz"
                for struct_file in sorted(structs_dir.glob("*.xyz"))
            ]

            struct_from_scatter(
                scatter_id=f"{BENCHMARK_NAME}-{model}-figure",
                struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
                structs=structs,
                mode="struct",
            )


def get_app() -> MSRACCTAE25App:
    """
    Get  benchmark app layout and callback registration.

    Returns
    -------
    MSRACCTAE25App
        Benchmark layout and callback registration.
    """
    return MSRACCTAE25App(
        name=BENCHMARK_NAME,
        description="Total atomization energy for closed-shell neutral molecules.",
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "MSR_ACC_TAE25_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
    )
