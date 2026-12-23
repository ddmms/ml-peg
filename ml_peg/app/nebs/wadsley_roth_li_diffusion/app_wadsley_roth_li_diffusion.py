"""Run Wadsley-Roth Li diffusion app."""

from __future__ import annotations

from functools import cached_property, partial
import json
from typing import Any
import warnings

from dash import Input, Output, callback, ctx, dcc, html

from ml_peg.analysis.nebs.wadsley_roth_li_diffusion import (
    analyse_wadsley_roth_li_diffusion as analysis,
)
from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.nebs.OC20NEB.interactive_helpers import (
    lookup_system_entry,
    render_geometry_comparison,
    render_neb_profile,
)
from ml_peg.app.utils.build_callbacks import (
    model_asset_from_scatter,
    scatter_and_assets_from_table,
)
from ml_peg.app.utils.filtering import (
    drop_unavailable_models,
    subset_values,
    values_from_json,
)
from ml_peg.app.utils.plot_helpers import (
    build_serialized_scatter_content,
    resolve_scatter_selection,
)

BENCHMARK_NAME = "Wadsley-Roth Li diffusion"
DOCS_URL = (
    "https://ddmms.github.io/ml-peg/user_guide/benchmarks/nebs.html"
    "#wadsley-roth-li-diffusion"
)
DATA_PATH = APP_ROOT / "data" / "nebs" / "wadsley_roth_li_diffusion"
SCATTER_PATH = DATA_PATH / "interactive.json"

PLOT_CONTAINER_ID = f"{BENCHMARK_NAME}-plot-container"
PROFILE_CONTAINER_ID = f"{BENCHMARK_NAME}-profile-container"
GEOMETRY_CONTAINER_ID = f"{BENCHMARK_NAME}-geometry-container"
LAST_CELL_STORE_ID = f"{BENCHMARK_NAME}-last-cell"
SCATTER_STORE_ID = f"{BENCHMARK_NAME}-scatter-meta"
PROFILE_STORE_ID = f"{BENCHMARK_NAME}-profile-meta"
SCATTER_ID = f"{BENCHMARK_NAME}-scatter"
PROFILE_ID = f"{BENCHMARK_NAME}-profile"

TABLE_MESSAGE = "Click on an MAE to view a scatter plot of all hops."
SCATTER_MESSAGE = "Click on a scatter point to view the energy along the hop."
PROFILE_MESSAGE = "Click on a point along the hop to view the structures."


def get_geometry(point: dict[str, Any], hop: dict[str, Any] | None) -> dict | None:
    """
    Get the structures to show for a point clicked along a hop.

    Parameters
    ----------
    point
        Point clicked in the energy profile.
    hop
        Structure paths and label of the hop plotted.

    Returns
    -------
    dict | None
        Context to render the structures from, or `None` if no hop is selected.
    """
    if not hop:
        return None
    # The images plotted are those saved, with the same number for each band
    return hop | {"image_index": point["pointNumber"]}


class WadsleyRothLiDiffusionApp(BaseApp):
    """Wadsley-Roth Li diffusion benchmark app layout and callbacks."""

    @cached_property
    def hop_values(self) -> dict[str, dict[str, list[float]]] | None:
        """
        Get barriers, reaction energies, and convergence, as written by the analysis.

        Returns
        -------
        dict[str, dict[str, list[float]]] | None
            Values keyed by quantity then model name. `None` if they cannot be read.
        """
        values = {}
        for quantity in analysis.HOP_VALUES:
            path = DATA_PATH / f"{quantity}.json"
            if not path.exists():
                warnings.warn(f"{path} not found", stacklevel=2)
                return None
            labels, values[quantity] = values_from_json(path)
            if labels != list(self.info.get("filenames", [])):
                warnings.warn(
                    f"Hops in {path} do not match those in info.json, so results "
                    "cannot be filtered.",
                    stacklevel=2,
                )
                return None
        if len({frozenset(model_values) for model_values in values.values()}) > 1:
            warnings.warn(
                f"Files in {DATA_PATH} cover different models, so results cannot be "
                "filtered. Rerun the analysis for all models.",
                stacklevel=2,
            )
            return None
        return values

    def recompute_metrics(
        self, keep: list[bool]
    ) -> dict[str, dict[str, float | None]] | None:
        """
        Recompute metrics over the hops a filter keeps.

        Parameters
        ----------
        keep
            Whether to keep each hop.

        Returns
        -------
        dict[str, dict[str, float | None]] | None
            Metric values keyed by metric name then model name, or `None` if the
            values for each hop could not be read.
        """
        if self.hop_values is None:
            return None
        values = {
            quantity: subset_values(model_values, keep)
            for quantity, model_values in self.hop_values.items()
        }
        return drop_unavailable_models(analysis.get_metrics(values), values["forward"])

    def register_callbacks(self) -> None:
        """Register callbacks to app."""
        try:
            with SCATTER_PATH.open(encoding="utf8") as file:
                data = json.load(file)
            models_data, label_map = data["models"], data["metrics"]
        except (json.JSONDecodeError, KeyError) as exc:
            warnings.warn(f"Skipping unreadable {SCATTER_PATH}: {exc!r}", stacklevel=2)
            return

        scatter_and_assets_from_table(
            table_id=self.table_id,
            table_data=self.table.data,
            plot_container_id=PLOT_CONTAINER_ID,
            scatter_metadata_store_id=SCATTER_STORE_ID,
            last_cell_store_id=LAST_CELL_STORE_ID,
            column_handlers={},
            default_handler=partial(
                build_serialized_scatter_content,
                models_data=models_data,
                label_map=label_map,
                scatter_id=SCATTER_ID,
                instructions=SCATTER_MESSAGE,
            ),
            scatter_id=SCATTER_ID,
        )

        get_selection = partial(
            resolve_scatter_selection,
            models_data=models_data,
            system_lookup=lookup_system_entry,
        )
        model_asset_from_scatter(
            scatter_id=SCATTER_ID,
            metadata_store_id=SCATTER_STORE_ID,
            asset_container_id=PROFILE_CONTAINER_ID,
            data_lookup=get_selection,
            asset_renderer=partial(render_neb_profile, scatter_id=PROFILE_ID),
            empty_message=SCATTER_MESSAGE,
            missing_message="No energy profile available for this point.",
        )

        @callback(
            Output(PROFILE_STORE_ID, "data"),
            Input(SCATTER_ID, "clickData"),
            Input(SCATTER_STORE_ID, "data"),
            prevent_initial_call=True,
        )
        def store_hop(click_data: dict | None, metadata: dict | None) -> dict | None:
            """
            Store the hop plotted, for its structures to be looked up.

            Parameters
            ----------
            click_data
                Point clicked in the scatter plot.
            metadata
                Model and metric of the scatter plot.

            Returns
            -------
            dict | None
                Structure paths and label. `None` if no hop is selected in the current
                scatter plot.
            """
            # The last click belongs to the previous scatter plot if this has changed
            if SCATTER_STORE_ID in ctx.triggered_prop_ids.values():
                return None
            if not click_data or not click_data.get("points") or not metadata:
                return None
            context = get_selection(click_data["points"][0], metadata)
            if not context:
                return None
            hop = context["selection"]
            return {
                "ref_profile": hop["data_paths"]["ref"],
                "pred_profile": hop["data_paths"]["pred"],
                "system_label": hop["reaction"],
            }

        model_asset_from_scatter(
            scatter_id=PROFILE_ID,
            metadata_store_id=PROFILE_STORE_ID,
            asset_container_id=GEOMETRY_CONTAINER_ID,
            data_lookup=get_geometry,
            asset_renderer=render_geometry_comparison,
            empty_message=PROFILE_MESSAGE,
            missing_message="No structures available for this point.",
        )


def get_app() -> WadsleyRothLiDiffusionApp:
    """
    Get Wadsley-Roth Li diffusion benchmark app layout and callback registration.

    Returns
    -------
    WadsleyRothLiDiffusionApp
        Benchmark layout and callback registration.
    """
    return WadsleyRothLiDiffusionApp(
        name=BENCHMARK_NAME,
        description=(
            "Performance in predicting energy barriers for 127 Li hops in 14 "
            "Wadsley-Roth oxides."
        ),
        docs_url=DOCS_URL,
        table_path=DATA_PATH / "wadsley_roth_li_diffusion_metrics_table.json",
        extra_components=[
            dcc.Store(id=LAST_CELL_STORE_ID),
            dcc.Store(id=SCATTER_STORE_ID),
            dcc.Store(id=PROFILE_STORE_ID),
            html.Div(TABLE_MESSAGE, id=PLOT_CONTAINER_ID),
            html.Div(SCATTER_MESSAGE, id=PROFILE_CONTAINER_ID),
            html.Div(PROFILE_MESSAGE, id=GEOMETRY_CONTAINER_ID),
        ],
        info_path=DATA_PATH / "info.json",
    )
