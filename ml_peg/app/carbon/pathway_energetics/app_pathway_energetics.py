"""Run pathway energetics app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import (
    clear_from_table_cell,
    plot_from_scatter_files,
    plot_from_table_column,
    struct_from_scatter,
)
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "Pathway energetics"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/carbon.html"
    "#pathway-energetics"
)
DATA_PATH = APP_ROOT / "data" / "carbon" / "pathway_energetics"
INFO_PATH = DATA_PATH / "info.json"


class PathwayEnergeticsApp(BaseApp):
    """Pathway energetics benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        energies = read_plot(
            DATA_PATH / "figure_energies.json",
            id=f"{BENCHMARK_NAME}-energies",
        )

        steps = read_plot(
            DATA_PATH / "figure_steps.json",
            id=f"{BENCHMARK_NAME}-steps",
        )

        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={
                "Relative energy MAE": energies,
                "Stepwise energy difference MAE": steps,
            },
        )
        profile_id = f"{BENCHMARK_NAME}-profile"
        struct_id = f"{BENCHMARK_NAME}-struct"
        clear_from_table_cell(self.table_id, [profile_id, struct_id])

        trajectories = {
            path.stem: f"/assets/carbon/pathway_energetics/{path.name}"
            for path in DATA_PATH.glob("*.extxyz")
        }
        for scatter in (energies, steps):
            graph_id = plot_from_scatter_files(
                scatter_id=scatter.id,
                plot_id=profile_id,
                plot_dir=DATA_PATH / "profiles",
                clear_plot_ids=[struct_id],
            )
            struct_from_scatter(
                scatter_id=graph_id,
                struct_id=struct_id,
                structs=trajectories,
                mode="traj",
                follow_frames=True,
            )


def get_app() -> PathwayEnergeticsApp:
    """
    Get pathway energetics benchmark app layout and callback registration.

    Returns
    -------
    PathwayEnergeticsApp
        Benchmark layout and callback registration.
    """
    return PathwayEnergeticsApp(
        name=BENCHMARK_NAME,
        description=(
            "Single-point energies along single- and two-step "
            "graphite-to-diamond pathways in an eight-atom cell. "
            "Reference energies were calculated using CASTEP with r²SCAN."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "pathway_energetics_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-profile"),
            Div(id=f"{BENCHMARK_NAME}-struct"),
        ],
        info_path=INFO_PATH,
    )
