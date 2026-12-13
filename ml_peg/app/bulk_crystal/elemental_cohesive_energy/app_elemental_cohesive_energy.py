"""Run elemental cohesive energy app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import (
    plot_from_table_column,
    struct_from_multi_scatters,
)
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "Elemental cohesive energy"
DOCS_URL = "https://ddmms.github.io/ml-peg/user_guide/benchmarks/bulk_crystal.html#elemental-cohesive-energy"
DATA_PATH = APP_ROOT / "data" / "bulk_crystal" / "elemental_cohesive_energy"
INFO_PATH = DATA_PATH / "info.json"
ASSETS_DIR = "/assets/bulk_crystal/elemental_cohesive_energy"


class ElementalCohesiveEnergyApp(BaseApp):
    """Elemental cohesive energy benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        scatters = {
            column: read_plot(
                DATA_PATH / f"figure_cohesive_energies_{ref}.json",
                id=f"{BENCHMARK_NAME}-figure-{ref}",
            )
            for column, ref in (("MAE (PBE)", "pbe"), ("MAE (Experimental)", "exp"))
        }

        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot=scatters,
        )

        for scatter in scatters.values():
            # Paths per trace from each point's element; empty for the parity line
            structs = [
                [
                    f"{ASSETS_DIR}/{trace['name']}/{data[-1]}.xyz"
                    for data in trace.get("customdata") or []
                ]
                for trace in (scatter.figure or {}).get("data") or []
            ]
            struct_from_multi_scatters(
                scatter_id=scatter.id,
                struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
                structs=structs,
                mode="traj",
                follow_frames=False,
            )


def get_app() -> ElementalCohesiveEnergyApp:
    """
    Get elemental cohesive energy benchmark app layout and callback registration.

    Returns
    -------
    ElementalCohesiveEnergyApp
        Benchmark layout and callback registration.
    """
    return ElementalCohesiveEnergyApp(
        name=BENCHMARK_NAME,
        description="Cohesive energies of 25 elemental crystals.",
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "elemental_cohesive_energy_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
    )
