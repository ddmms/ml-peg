"""Run pathway energetics app."""

from __future__ import annotations

from dash.dcc import Tab, Tabs
from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_column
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
            Tabs(
                id=f"{BENCHMARK_NAME}-paths",
                value="single",
                children=[
                    Tab(
                        label="Single step",
                        value="single",
                        children=[
                            read_plot(
                                DATA_PATH / "profile_single.json",
                                id=f"{BENCHMARK_NAME}-single",
                            )
                        ],
                    ),
                    Tab(
                        label="Two steps",
                        value="two_step",
                        children=[
                            read_plot(
                                DATA_PATH / "profile_two_step.json",
                                id=f"{BENCHMARK_NAME}-two-step",
                            )
                        ],
                    ),
                ],
            ),
        ],
        info_path=INFO_PATH,
    )
