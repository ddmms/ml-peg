"""Base class to construct app layouts and register callbacks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from copy import deepcopy
from math import isnan
from pathlib import Path
import warnings

from dash.dcc import Store
from dash.development.base_component import Component
from dash.html import Div

from ml_peg.app import APP_ROOT
from ml_peg.app.utils.build_components import build_test_layout
from ml_peg.app.utils.filtering import keep_mask
from ml_peg.app.utils.load import read_json, rebuild_table
from ml_peg.app.utils.utils import (
    RESERVED_TABLE_COLUMNS,
    normalize_test_suite_id,
    row_has_no_results,
)
from ml_peg.calcs import CALCS_ROOT
from ml_peg.utils.citations import (
    CitationMetadataError,
    app_citation_metadata_path,
    load_optional_benchmark_credits,
)


class BaseApp(ABC):
    """
    Abstract base class to construct app layouts and register callbacks.

    Parameters
    ----------
    name
        Name of application test.
    description
        Description of benchmark.
    table_path
        Path to json file containing Dash table data for application metrics.
    extra_components
        List of other Dash components to add to app.
    docs_url
        URL for online documentation. Default is None.
    test_suite_ids
        Extra test suite identifiers used for benchmark attribution tags, as a single
        string or a sequence of strings. If `include_ml_peg` is True, the  `"ml_peg"`
        tag is also included, so this need only list additional test suites (e.g.
        `"mace-multihead"`).
    include_ml_peg
        Whether to add the default `"ml_peg"` tag. Set to `False` to opt a
        benchmark out and show only its explicit `test_suite_ids`. Default is True.
    info_path
        Path to json file containing additional info for filtering. Default is None.
    disclaimer
        Text for a highlighted disclaimer box shown below the description, as a string
        or a list of strings and components for inline links. Default is None, in which
        case no box is shown.
    """

    def __init__(
        self,
        name: str,
        description: str,
        table_path: Path,
        extra_components: list[Component],
        docs_url: str | None = None,
        test_suite_ids: str | Sequence[str] = (),
        include_ml_peg: bool = True,
        info_path: Path | None = None,
        disclaimer: str | list[str | Component] | None = None,
    ):
        """
        Initiaise class.

        Parameters
        ----------
        name
            Name of application test.
        description
            Description of benchmark.
        table_path
            Path to json file containing Dash table data for application metrics.
        extra_components
            List of other Dash components to add to app.
        docs_url
            URL to online documentation. Default is None.
        test_suite_ids
            Extra test suite identifiers used for benchmark attribution tags, as a
            single string or a sequence of strings. If `include_ml_peg` is True, the
            `"ml_peg"` tag is also included, so this need only list additional
            test suites (e.g. `"mace-multihead"`).
        include_ml_peg
            Whether to add the default `"ml_peg"` tag. Set to `False` to opt a
            benchmark out and show only its explicit `test_suite_ids`. Default is True.
        info_path
            Path to json file containing additional info for filtering. Default is None.
        disclaimer
            Text for a highlighted disclaimer box shown below the description, as a
            string or a list of strings and components for inline links. Default is
            None, in which case no box is shown.
        """
        self.name = name
        self.description = description
        self.table_path = table_path
        self.extra_components = extra_components
        self.docs_url = docs_url
        self.disclaimer = disclaimer
        # The "ml_peg" tag is shown on every benchmark by default; any extra
        # test suites (e.g. "mace-multihead") are displayed alongside it.
        self.test_suite_ids = [
            normalize_test_suite_id(test_suite_id)
            for test_suite_id in (
                [test_suite_ids] if isinstance(test_suite_ids, str) else test_suite_ids
            )
        ]
        if include_ml_peg and "ml_peg" not in self.test_suite_ids:
            self.test_suite_ids.insert(0, "ml_peg")
        self.table_id = f"{self.name}-table"
        self.table = rebuild_table(
            self.table_path, id=self.table_id, description=description
        )
        try:
            benchmark_path = self.table_path.parent.relative_to(APP_ROOT / "data")
        except ValueError:
            self.credits = None
        else:
            # Invalid metadata shows as "To be added" rather than breaking the app
            try:
                self.credits = load_optional_benchmark_credits(
                    app_citation_metadata_path(
                        benchmark_path.parent.name, benchmark_path.name, CALCS_ROOT
                    )
                )
            except CitationMetadataError as err:
                warnings.warn(f"Invalid citations for {self.name}: {err}", stacklevel=2)
                self.credits = None
        self.table.citation_credits = self.credits
        self.metrics = [
            col["id"]
            for col in self.table.columns
            if col["id"] not in RESERVED_TABLE_COLUMNS
        ]
        # Keep only the original row data (not a full DataTable deepcopy) so the
        # element filter can restore values; deepcopying every table was a
        # measurable chunk of cold start.
        self.original_data = deepcopy(self.table.data)
        self.layout = self.build_layout()
        if info_path:
            self.load_info(info_path)
        else:
            self.info = None
            warnings.warn("No info_path provided.", stacklevel=2)
        if self.info is not None and hasattr(self, "set_elements"):
            self.set_elements()
        else:
            self.elements = None

    def load_info(self, info_path: Path) -> None:
        """
        Load additional info for app.

        Parameters
        ----------
        info_path
            Path to json file containing additional info for filtering.
        """
        if not info_path.exists():
            warnings.warn(f"{info_path} does not exist, skipping.", stacklevel=2)
            self.info = None
            return
        self.info = read_json(info_path)

    def build_layout(self) -> Div:
        """
        Build layout for application.

        Returns
        -------
        Div
            Div component with list all components for app.
        """
        # Define all components/placeholders
        # Metric-weight controls defined inside build_test_layout for all benchmarks
        return build_test_layout(
            name=self.name,
            description=self.description,
            docs_url=self.docs_url,
            test_suite_ids=self.test_suite_ids,
            table=self.table,
            column_widths=getattr(self.table, "column_widths", None),
            speed=getattr(self.table, "speed", None),
            thresholds=self.table.thresholds,
            extra_components=self.extra_components,
            credits=self.credits,
            disclaimer=self.disclaimer,
        )

    @abstractmethod
    def register_callbacks(self):
        """Register callbacks with app."""
        pass

    def set_elements(self) -> None:
        """Get element sets for filtering."""
        try:
            if isinstance(self.info["elements"][0], list):
                self.elements = {
                    elements
                    for sublist in self.info["elements"]
                    for elements in sublist
                }
            else:
                self.elements = set(self.info["elements"])
        except (AttributeError, KeyError, TypeError, IndexError) as err:
            self.elements = set()
            warnings.warn(
                f"Unable to read elements lists for {self.name}: {err}", stacklevel=2
            )

    @property
    def partial_elements(self) -> list[set[str]] | None:
        """
        Get the elements of each system, for benchmarks supporting partial filtering.

        Returns
        -------
        list[set[str]] | None
            Elements present in each system, or `None` if `info.json` records
            elements for the benchmark as a whole rather than per system.
        """
        try:
            elements = self.info["elements"]
            if not isinstance(elements[0], list):
                return None
            return [set(system_elements) for system_elements in elements]
        except (AttributeError, KeyError, TypeError, IndexError) as err:
            warnings.warn(
                f"Unable to read per-system elements for {self.name}: {err}",
                stacklevel=2,
            )
            return None

    def recompute_metrics(
        self, keep: list[bool]
    ) -> dict[str, dict[str, float | None]] | None:
        """
        Recompute metrics over the systems a filter keeps.

        Overriding this opts a benchmark into partial filtering, rather than being
        blanked whenever a deselected element appears anywhere in it. See
        `ml_peg.app.utils.filtering` for recovering the values to pass back through
        the analysis' own metric function.

        Parameters
        ----------
        keep
            Whether to keep each system, aligned with `partial_elements`.

        Returns
        -------
        dict[str, dict[str, float | None]] | None
            Metric values keyed by metric name then model name, as returned by the
            analysis. `None` if the benchmark cannot be partially filtered, in
            which case it is blanked as usual.
        """
        return None

    def filter_table(self, filter_elements: list[str] | None) -> dict[str, dict]:
        """
        Filter data by elements.

        Parameters
        ----------
        filter_elements
            List of elements to filter out of data.

        Returns
        -------
        dict[str, dict]
            Updated benchmark table.
        """
        if self.elements is None:
            warnings.warn("No elements info available, skipping filter.", stacklevel=2)
            return self.table.data

        filter_elements = set(filter_elements) if filter_elements else set()

        table_data = deepcopy(self.table.data)

        # Get overlap of deselected elements with each system's elements
        if not bool(self.elements & filter_elements):
            for current_row, original_row in zip(
                table_data, self.original_data, strict=True
            ):
                for metric in self.metrics:
                    current_row[metric] = original_row[metric]
            return table_data

        # Some systems may survive a filter that the benchmark as a whole does not
        new_metrics = None
        partial_elements = self.partial_elements
        if partial_elements is not None:
            keep = keep_mask(partial_elements, filter_elements)
            if any(keep):
                new_metrics = self.recompute_metrics(keep)

        if new_metrics is None:
            for row in table_data:
                for metric in self.metrics:
                    row[metric] = None
            return table_data

        # Models hidden for failing everything may be recovered by the filter
        table_data = deepcopy(getattr(self.table, "all_data", self.table.data))
        # Display name may differ from the analysis' (e.g. a -D3 suffix)
        shown = {row.get("id", row["MLIP"]) for row in self.table.data}

        rows = []
        for row in table_data:
            model = row.get("id", row["MLIP"])
            for metric in self.metrics:
                value = new_metrics.get(metric, {}).get(model)
                # NaN serialises to the store as null, reading back as filtered
                if isinstance(value, float) and isnan(value):
                    value = "NaN"
                row[metric] = value
            # Benchmark tables are rendered as given, so re-hide the unrecovered
            if model in shown or not row_has_no_results(row):
                rows.append(row)

        return rows

    @property
    def stores(self) -> list[Store]:
        """
        List Stores to be registered with full app.

        Returns
        -------
        list[Store]
            List of Stores to be registered with full app.
        """
        # Weights/thresholds (and their derived computed/raw rows) are scoped to
        # the session, not local, on purpose. Within a tab this still resyncs
        # everywhere it needs to: prevent_initial_call only suppresses the
        # app-load initial batch, while a table INSERTED later (router page
        # visit, lazy card expand) fires its score callbacks on insertion and
        # re-reads these stores — pinned by tests/app/test_state_resync.py.
        # Local persistence would instead rehydrate every store on every page
        # load, firing one full recompute per REGISTERED benchmark (mostly for
        # tables absent from the page, whose outputs are dropped) for any
        # returning user with edited state — an off-screen recompute flood for
        # working state that is per-tab by intent anyway.
        # See register_callbacks.update_benchmark_table_scores.
        return [
            Store(
                id=f"{self.table_id}-computed-store",
                storage_type="session",
                data=self.table.data,
            ),
            Store(
                id=f"{self.table_id}-raw-data-store",
                storage_type="session",
                data=self.table.data,
            ),
            Store(
                id=f"{self.table_id}-weight-store",
                storage_type="session",
                data=self.table.weights,
            ),
            Store(
                id=f"{self.table_id}-thresholds-store",
                storage_type="session",
                data=self.table.thresholds,
            ),
        ]
