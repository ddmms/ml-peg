"""Run inference speed benchmark app."""

from __future__ import annotations

from dash import Dash
from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import plot_from_table_column
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "InferenceSpeed"
DOCS_URL = "https://ddmms.github.io/ml-peg/user_guide/benchmarks/molecular_dynamics.html#inference-speed"
DATA_PATH = APP_ROOT / "data" / "molecular_dynamics" / "inference_speed"


class InferenceSpeedApp(BaseApp):
    """Inference speed benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        scatter = read_plot(
            DATA_PATH / "figure_inference_speed_scaling.json",
            id=f"{BENCHMARK_NAME}-figure",
        )

        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={"Forward Time / Atom": scatter},
        )


def get_app() -> InferenceSpeedApp:
    """
    Get inference speed benchmark app layout and callback registration.

    Returns
    -------
    InferenceSpeedApp
        Benchmark layout and callback registration.
    """
    return InferenceSpeedApp(
        name="Inference Speed",
        test_suite_ids="mlip_audit",
        description=(
            "Model inference speed and how it scales with system size, measured on a "
            "size-stratified protein dataset by timing the model forward pass "
            "(energy + forces). Wall-clock and hardware-dependent (H100 reference)."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "inference_speed_metrics_table.json",
        info_path=DATA_PATH / "info.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
        ],
    )


if __name__ == "__main__":
    full_app = Dash(__name__, assets_folder=DATA_PATH.parent.parent)
    benchmark_app = get_app()
    full_app.layout = benchmark_app.layout
    benchmark_app.register_callbacks()
    full_app.run(port=8070, debug=True)
