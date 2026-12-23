"""Run Ca2+ in water benchmark app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_column
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "Ca2+ in Water"
DATA_PATH = APP_ROOT / "data" / "aqueous_solutions" / "ca_water"
INFO_PATH = DATA_PATH / "info.json"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/"
    "aqueous_solutions.html#ca2-in-water"
)


class CaWaterApp(BaseApp):
    """Ca2+ in water benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        rdf_plot = read_plot(
            DATA_PATH / "figure_ca_o_rdf.json", id=f"{BENCHMARK_NAME}-figure"
        )
        cn_plot = read_plot(
            DATA_PATH / "figure_ca_o_cn.json", id=f"{BENCHMARK_NAME}-figure"
        )
        # Every reference is plotted in each figure
        column_to_plot = {}
        for reference in ("CCSD(T) MLIP", "PBE-D3 MLIP", "r2SCAN MLIP"):
            column_to_plot[f"RDF score ({reference})"] = rdf_plot
            column_to_plot[f"CN error ({reference})"] = cn_plot
        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot=column_to_plot,
        )


def get_app() -> CaWaterApp:
    """
    Get Ca2+ in water benchmark app layout and callback registration.

    Returns
    -------
    CaWaterApp
        Benchmark layout and callback registration.
    """
    return CaWaterApp(
        name=BENCHMARK_NAME,
        description=(
            "Hydration structure of a Ca2+ ion in water from 500 ps of NVT MD at "
            "298 K: the Ca-O coordination number and Ca-O and Ca-H RDFs, against "
            "reference MD with MLIPs trained at CCSD(T) (scored), and PBE-D3 and "
            "r2SCAN (zero weight)."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "ca_water_metrics_table.json",
        extra_components=[Div(id=f"{BENCHMARK_NAME}-figure-placeholder")],
        info_path=INFO_PATH,
    )
