"""Run nucleic-acid QM benchmark app."""

from __future__ import annotations

from urllib.parse import quote

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_cell, struct_from_scatter
from ml_peg.app.utils.load import density_plot_for_model, read_json, read_plot
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
BENCHMARK_NAME = "Nucleic acid fragments"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/biomolecules.html"
    "#nucleic-acid-fragments"
)
# Written by the analysis (analyse_nucleic_acids_qm.py)
DATA_PATH = APP_ROOT / "data" / "biomolecules" / "nucleic_acids_qm"
INFO_PATH = DATA_PATH / "info.json"
STRUCTS_PATH = DATA_PATH / "structures"
STRUCTS_URL = "/assets/biomolecules/nucleic_acids_qm/structures"

# Metric (table column) -> its plot. The keys must match the metric names in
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

# Metrics with a density plot of each model, rather than a parity plot of all models
DENSITY_COLUMNS = ("Base stacking MAE", "Phosphate-pi MAE", "Sugar pucker MAE")


class NucleicAcidsQMApp(BaseApp):
    """Nucleic-acid QM benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        # Only one plot is shown at a time, so all share an ID
        figure_id = f"{BENCHMARK_NAME}-figure"

        # Clicking a cell shows the density plot of that model, or for small subsets
        # the parity plot of all models
        cell_to_plot: dict[str, dict] = {model: {} for model in MODELS}
        for column, filename in COLUMN_TO_FIGURE.items():
            path = DATA_PATH / filename
            if column in DENSITY_COLUMNS:
                figure = read_json(path)
                plots = {
                    model: density_plot_for_model(figure, model, figure_id)
                    for model in MODELS
                }
            else:
                plots = dict.fromkeys(MODELS, read_plot(path, id=figure_id))
            for model, plot in plots.items():
                if plot is not None:
                    cell_to_plot[model][column] = plot

        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            cell_to_plot=cell_to_plot,
        )

        # Clicking a point shows its structure, the same for every model. Point IDs
        # contain characters such as "+", so must be quoted in the URL
        struct_from_scatter(
            scatter_id=figure_id,
            struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
            structs={
                path.stem: f"{STRUCTS_URL}/{quote(path.name)}"
                for path in STRUCTS_PATH.glob("*.xyz")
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
            # Filled with a plot when a table cell is clicked
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            # Filled with a structure when a point of the plot is clicked
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
    )
