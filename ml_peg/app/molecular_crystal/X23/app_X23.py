"""Run X23 app."""

from __future__ import annotations

from functools import cached_property
import warnings

from dash.html import Div

from ml_peg.analysis.molecular_crystal.X23.analyse_X23 import get_metrics
from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_callbacks import (
    plot_from_table_column,
    struct_from_scatter,
)
from ml_peg.app.utils.filtering import (
    drop_unavailable_models,
    subset_values,
    values_from_parity,
)
from ml_peg.app.utils.load import read_plot

# Get all models
BENCHMARK_NAME = "X23 Lattice Energies"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/molecular_crystal.html#x23"
)
DATA_PATH = APP_ROOT / "data" / "molecular_crystal" / "X23"
INFO_PATH = DATA_PATH / "info.json"
FIGURE_PATH = DATA_PATH / "figure_lattice_energies.json"


class X23App(BaseApp):
    """X23 benchmark app layout and callbacks."""

    @cached_property
    def lattice_energies(self) -> dict[str, list[float]] | None:
        """
        Lattice energy of each system, read back out of the parity plot.

        Returns
        -------
        dict[str, list[float]] | None
            Lattice energies for each system, keyed by model name, plus a "ref"
            entry holding the reference energies. `None` if they cannot be read.
        """
        if not FIGURE_PATH.exists():
            warnings.warn(f"{FIGURE_PATH} not found", stacklevel=2)
            return None
        try:
            labels, values = values_from_parity(read_plot(FIGURE_PATH).figure)
        except (KeyError, ValueError) as err:
            warnings.warn(
                f"Unable to read lattice energies for {self.name}: {err}", stacklevel=2
            )
            return None

        # Guard the order the mask relies on, rather than silently mismatching
        if labels != list(self.info.get("system", [])):
            warnings.warn(
                f"Systems plotted for {self.name} do not match those recorded in "
                "info.json, so results cannot be filtered.",
                stacklevel=2,
            )
            return None
        return values

    def recompute_metrics(
        self, keep: list[bool]
    ) -> dict[str, dict[str, float | None]] | None:
        """
        Recompute metrics over the systems a filter keeps.

        Parameters
        ----------
        keep
            Whether to keep each system.

        Returns
        -------
        dict[str, dict[str, float | None]] | None
            Metric values keyed by metric name then model name, or `None` if the
            lattice energies could not be read back.
        """
        if self.lattice_energies is None:
            return None
        values = subset_values(self.lattice_energies, keep)
        return drop_unavailable_models(get_metrics(values), values)

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        scatter = read_plot(FIGURE_PATH, id=f"{BENCHMARK_NAME}-figure")

        # Assets dir will be parent directory - individual files for each system
        structs_dir = DATA_PATH / "mock"
        if not structs_dir.exists():
            warnings.warn(f"Structures directory {structs_dir} not found", stacklevel=2)
        structs = [
            f"/assets/molecular_crystal/X23/mock/{struct_file.stem}.xyz"
            for struct_file in sorted(structs_dir.glob("*.xyz"))
        ]

        plot_from_table_column(
            table_id=self.table_id,
            plot_id=f"{BENCHMARK_NAME}-figure-placeholder",
            column_to_plot={"MAE": scatter},
        )

        struct_from_scatter(
            scatter_id=f"{BENCHMARK_NAME}-figure",
            struct_id=f"{BENCHMARK_NAME}-struct-placeholder",
            structs=structs,
            mode="struct",
        )


def get_app() -> X23App:
    """
    Get X23 benchmark app layout and callback registration.

    Returns
    -------
    X23App
        Benchmark layout and callback registration.
    """
    return X23App(
        name=BENCHMARK_NAME,
        description="Lattice energies for 23 organic molecular crystals.",
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "x23_metrics_table.json",
        extra_components=[
            Div(id=f"{BENCHMARK_NAME}-figure-placeholder"),
            Div(id=f"{BENCHMARK_NAME}-struct-placeholder"),
        ],
        info_path=INFO_PATH,
        test_suite_ids=["mace-multihead", "mace-polar-1", "mace-mp"],
    )
