"""Run Al2O3 dopant NEBs app."""

from __future__ import annotations

from dash.dcc import Graph
from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import (
    clear_from_table_cell,
    plot_from_scatter_files,
    plot_from_table_cell,
    struct_from_scatter,
)
from ml_peg.app.utils.load import read_plot
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
BENCHMARK_NAME = "Al2O3 dopant NEBs"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/nebs.html#al2o3-defects"
)
DATA_PATH = APP_ROOT / "data" / "nebs" / "al2o3_defects"
INFO_PATH = DATA_PATH / "info.json"

_METRIC_PLOTS: tuple[tuple[str, str, str], ...] = (
    ("Force MAE", "figure_force_mae.json", "force"),
    ("Relative Energy MAE", "figure_relative_energy.json", "rel-energy"),
    ("Barrier MAE", "figure_barrier.json", "barrier"),
)


class Al2O3DefectsApp(BaseApp):
    """Al2O3 dopant NEBs benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register interactive callbacks for table, profile, and structure views."""
        cell_to_plot: dict[str, dict[str, Graph]] = {}

        for model in MODELS:
            model_dir = DATA_PATH / model
            model_plots: dict[str, Graph] = {}
            structs = {
                path.stem.removeprefix("band_"): (
                    f"/assets/nebs/al2o3_defects/{model}/{path.name}"
                )
                for path in model_dir.glob("band_*.extxyz")
            }

            for metric_name, filename, slug in _METRIC_PLOTS:
                plot_path = model_dir / filename
                if not plot_path.exists():
                    continue
                graph_id = f"{BENCHMARK_NAME}-{model}-{slug}"
                model_plots[metric_name] = read_plot(plot_path, id=graph_id)

                profile_id = plot_from_scatter_files(
                    scatter_id=graph_id,
                    plot_id=f"{BENCHMARK_NAME}-profile",
                    plot_dir=model_dir / "profiles",
                    clear_plot_ids=[f"{BENCHMARK_NAME}-struct"],
                )
                struct_from_scatter(
                    scatter_id=profile_id,
                    struct_id=f"{BENCHMARK_NAME}-struct",
                    structs=structs,
                    mode="traj",
                    follow_frames=True,
                )

            if model_plots:
                cell_to_plot[model] = model_plots

        clear_from_table_cell(
            self.table_id,
            [f"{BENCHMARK_NAME}-profile", f"{BENCHMARK_NAME}-struct"],
        )
        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure",
            cell_to_plot=cell_to_plot,
        )


def get_app() -> Al2O3DefectsApp:
    """
    Get Al2O3 dopant NEBs benchmark app layout and callback registration.

    Returns
    -------
    Al2O3DefectsApp
        Benchmark layout and callback registration.
    """
    return Al2O3DefectsApp(
        name=BENCHMARK_NAME,
        test_suite_ids="mace-mp",
        description=(
            "Force, relative energy, and barrier MAE of MLIPs on fixed CASTEP PBE "
            "dopant migration NEB images in alpha-Al2O3."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "al2o3_defects_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure"),
            Div(id=f"{BENCHMARK_NAME}-profile"),
            Div(id=f"{BENCHMARK_NAME}-struct"),
        ],
        info_path=INFO_PATH,
    )
