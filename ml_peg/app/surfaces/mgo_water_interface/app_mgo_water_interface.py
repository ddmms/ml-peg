"""Run unified MgO(100)/water interface benchmark app."""

from __future__ import annotations

from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import (
    plot_from_table_column,
    struct_from_scatter,
)
from ml_peg.app.utils.load import read_plot

BENCHMARK_NAME = "MgO(100)/water interface"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/surfaces.html"
    "#mgo-100-water-interface"
)
DATA_PATH = APP_ROOT / "data" / "surfaces" / "mgo_water_interface"
INFO_PATH = DATA_PATH / "info.json"


class MgOWaterInterfaceApp(BaseApp):
    """Unified MgO(100)/water interface app layout and callbacks."""

    def register_callbacks(self) -> None:
        """Register interactive table-to-plot and plot-to-structure callbacks."""
        l1l2_scatter = read_plot(
            DATA_PATH / "figure_l1l2_vertical_gaps.json",
            id=f"{BENCHMARK_NAME}-figure-l1l2",
        )
        dissoc_scatter = read_plot(
            DATA_PATH / "figure_dissoc_vertical_gaps.json",
            id=f"{BENCHMARK_NAME}-figure-dissoc",
        )

        structs_dir = DATA_PATH / "mock"
        l1l2_structs = {
            struct_file.stem: (
                f"/assets/surfaces/mgo_water_interface/mock/{struct_file.stem}.xyz"
            )
            for struct_file in sorted(structs_dir.glob("l1l2_*.xyz"))
        }
        dissoc_structs = {
            struct_file.stem: (
                f"/assets/surfaces/mgo_water_interface/mock/{struct_file.stem}.xyz"
            )
            for struct_file in sorted(structs_dir.glob("dissoc_*.xyz"))
        }

        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={
                "L1/L2 MAE": l1l2_scatter,
                "L1/L2 Abs Mean Bias": l1l2_scatter,
                "Dissoc MAE": dissoc_scatter,
                "Dissoc Abs Mean Bias": dissoc_scatter,
            },
        )

        struct_from_scatter(
            scatter_id=f"{BENCHMARK_NAME}-figure-l1l2",
            struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
            structs=l1l2_structs,
            mode="struct",
        )

        struct_from_scatter(
            scatter_id=f"{BENCHMARK_NAME}-figure-dissoc",
            struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
            structs=dissoc_structs,
            mode="struct",
        )


def get_app() -> MgOWaterInterfaceApp:
    """
    Get unified MgO(100)/water interface app layout and callback registration.

    Returns
    -------
    MgOWaterInterfaceApp
        Benchmark layout and callback registration.
    """
    return MgOWaterInterfaceApp(
        name=BENCHMARK_NAME,
        description=(
            "Interfacial proton-transfer and water-dissociation energetics at "
            "MgO(100)/water across 48 paired configurations: 24 L1/L2 hydroxide "
            "layer-preference pairs vs RPA@PBE0/CBS and 24 balanced molecular/"
            "dissociated water pairs vs CP2K revPBE0-D3(0)/ADMM."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "mgo_water_interface_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
    )
