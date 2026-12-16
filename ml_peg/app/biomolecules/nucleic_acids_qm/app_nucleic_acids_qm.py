"""Run nucleic-acid QM benchmark app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_column
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "Nucleic acid fragments"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/biomolecules.html"
    "#nucleic-acid-fragments"
)
# Written by the analysis (analyse_nucleic_acids_qm.py)
DATA_PATH = APP_ROOT / "data" / "biomolecules" / "nucleic_acids_qm"
INFO_PATH = DATA_PATH / "info.json"

# Metric (table column) -> its parity plot. The keys must match the metric names in
# metrics.yml.
COLUMN_TO_FIGURE = {
    "Base stacking MAE": "figure_base_stacking.json",
    "Base pairing MAE": "figure_base_pairing.json",
    "Phosphate-pi MAE": "figure_phosphate_pi.json",
    "Base-phosphate MAE": "figure_base_phosphate.json",
    "Base-phosphate (MP2) MAE": "figure_base_phosphate_mp2.json",
    "Sugar pucker MAE": "figure_sugar_pucker.json",
    "Backbone MAE": "figure_backbone.json",
    "Backbone (MP2/CBS) MAE": "figure_backbone_mp2.json",
}


class NucleicAcidsQMApp(BaseApp):
    """Nucleic-acid QM benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        # Clicking a metric column shows the parity plot of that subset
        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={
                column: read_plot(DATA_PATH / filename, id=f"{BENCHMARK_NAME}-figure")
                for column, filename in COLUMN_TO_FIGURE.items()
            },
        )


def get_app() -> NucleicAcidsQMApp:
    """
    Get nucleic-acid QM benchmark app layout and callback registration.

    Returns
    -------
    NucleicAcidsQMApp
        Benchmark layout and callback registration.
    """
    return NucleicAcidsQMApp(
        name=BENCHMARK_NAME,
        description=(
            "Gas-phase interaction and conformational energies of nucleic-acid "
            "fragments: base stacking and pairing, phosphate-pi and base-phosphate "
            "contacts, sugar pucker and sugar-phosphate backbone."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "nucleic_acids_qm_metrics_table.json",
        extra_components=[
            # Filled with a parity plot when a table column is clicked
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
        ],
        info_path=INFO_PATH,
    )
