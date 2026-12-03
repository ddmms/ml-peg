"""Run locality benchmark app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import struct_from_table

BENCHMARK_NAME = "Locality"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/physicality.html#locality"
)
DATA_PATH = APP_ROOT / "data" / "physicality" / "locality"
INFO_PATH = DATA_PATH / "info.json"


class LocalityApp(BaseApp):
    """Ghost atoms benchmark app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        # Assets dir will be parent directory - individual files for each system
        assets_dir = "/assets/physicality/locality/mock"
        structs = {
            "Ghost atoms max ΔF": f"{assets_dir}/system_ghost.xyz",
            "Random hydrogen mean ΔF": f"{assets_dir}/system_random_H.xyz",
            "Random hydrogen std ΔF": f"{assets_dir}/system_random_H.xyz",
        }

        struct_from_table(
            table_id=self.table_id,
            struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
            column_to_struct=structs,
            mode="struct",
        )


def get_app() -> LocalityApp:
    """
    Get locality benchmark app layout and callback registration.

    Returns
    -------
    LocalityApp
        Benchmark layout and callback registration.
    """
    return LocalityApp(
        name=BENCHMARK_NAME,
        test_suite_ids="mace-multihead",
        description="Force sensitivity for ghost atoms and randomly place hydrogens.",
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "locality_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
    )
