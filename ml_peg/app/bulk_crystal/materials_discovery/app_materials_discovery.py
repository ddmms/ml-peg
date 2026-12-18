"""Run WBM materials-discovery benchmark app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_cell
from ml_peg.app.utils.load import density_plot_for_model, read_json
from ml_peg.app.utils.utils import is_missing_score

BENCHMARK_NAME = "Materials discovery (WBM)"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/"
    "benchmarks/bulk_crystal.html#materials-discovery-wbm"
)
DATA_PATH = APP_ROOT / "data" / "bulk_crystal" / "materials_discovery"
# Metrics of the relaxed structures, shown with the volume plot
STRUCTURE_METRICS = (
    "RMSD AUC",
    "Symmetry match",
    "Symmetry decrease",
    "Symmetry increase",
)


class MaterialsDiscoveryApp(BaseApp):
    """WBM materials-discovery benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        density_plots = {}
        energy_metrics = [
            metric for metric in self.metrics if metric not in STRUCTURE_METRICS
        ]
        for filename, score, metrics in (
            ("figure_e_hull_density.json", "Stability F1", energy_metrics),
            ("figure_volume_density.json", "RMSD AUC", STRUCTURE_METRICS),
        ):
            path = DATA_PATH / filename
            if not path.is_file():
                continue
            figure = read_json(path)
            for row in self.original_data:
                # A failed rerun can leave an older trace on disk.
                if is_missing_score(row[score]):
                    continue
                model = row["id"]
                graph = density_plot_for_model(
                    figure, model, f"{BENCHMARK_NAME}-{model}-{path.stem}"
                )
                if graph is not None:
                    density_plots.setdefault(model, {}).update(
                        dict.fromkeys(metrics, graph)
                    )

        plot_from_table_cell(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            cell_to_plot=density_plots,
        )


def get_app() -> MaterialsDiscoveryApp:
    """
    Get WBM materials-discovery benchmark app layout and callback registration.

    Returns
    -------
    MaterialsDiscoveryApp
        Benchmark layout and callback registration.
    """
    return MaterialsDiscoveryApp(
        name=BENCHMARK_NAME,
        test_suite_ids="matbench-discovery",
        description=(
            "Stability of 10,000 WBM crystals against the Materials Project hull "
            "after relaxation and removal of one fitted energy offset per element, "
            "and agreement of the relaxed structures with PBE(+U). Click a metric to "
            "compare the model with PBE(+U)."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "materials_discovery_metrics_table.json",
        info_path=DATA_PATH / "info.json",
        extra_components=[Div(id=f"{BENCHMARK_NAME}-figure-placeholder")],
    )
