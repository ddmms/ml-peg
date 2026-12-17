"""Apps of the MADBench errors and reference comparison pages."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

from dash import Input, Output, State, callback, dcc, html
from dash.dash_table import DataTable
from dash.dash_table.Format import Format, Scheme
from dash.html import Div, Label

from ml_peg.analysis.utils.utils import get_table_style
from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp

DATA_PATH = APP_ROOT / "data" / "madbench"

TEST_SUITE_ID = "madbench"

DOCS_URL = "https://ddmms.github.io/ml-peg/user_guide/benchmarks/madbench.html"

# label, unit, decimals and key suffix
PROPERTIES = {
    "forces": ("Forces", "meV/Å", 1, "meV_per_A"),
    "energy": ("Energy", "meV/atom", 1, "meV_per_atom"),
    "stress": ("Stress", "meV/Å³", 2, "meV_per_A3"),
}

PROPERTY_OPTIONS = [
    {"label": value[0], "value": key} for key, value in PROPERTIES.items()
]

STATISTICS = {"mae": "MAE", "rmse": "RMSE", "p95": "p95", "max": "Max"}

CLASS_OPTIONS = [
    {"label": "All", "value": "all"},
    {"label": "Bulk", "value": "bulk"},
    {"label": "Surfaces", "value": "surface"},
    {"label": "2D layers", "value": "2D"},
    {"label": "Molecules", "value": "molecule"},
    {"label": "Clusters", "value": "cluster"},
]

MODE_OPTIONS = [
    {"label": "Frames shared by ranked models", "value": "common"},
    {"label": "All frames each model predicted", "value": "available"},
]

# MAD-2 cells differ from VASP cells here
INTERNAL_DATASET = "mad2"
MAD_REFERENCE = "mad/r2scan"

RANK_NOTE = (
    "Only complete scores on the same frames are ranked and coloured, other scores "
    "are diagnostic."
)

ENERGY_NOTE = (
    "Energies only where POTCAR, Hubbard U and energy definition match the model's "
    "training data."
)

MAD_COLUMN_NOTE = (
    "Outside bulk the model is run on the MAD-2 frame for the MAD-2 column and on the "
    "VASP frame, the same atoms in another cell, for the other five."
)

SELECTOR_STYLE = {"display": "flex", "flexWrap": "wrap", "gap": "12px"}
NOTE_STYLE = {"fontSize": "13px", "margin": "6px 0", "color": "#555555"}
CELL_STYLE = {"fontSize": "13px", "padding": "4px 10px", "textAlign": "left"}
HEADER_STYLE = {"fontWeight": "bold", "whiteSpace": "normal", "height": "auto"}
PINNED_STYLE = {
    "if": {"column_id": "MLIP"},
    "minWidth": "230px",
    "position": "sticky",
    "left": 0,
    "zIndex": 1,
    "backgroundColor": "white",
}


def load_data(root: Path = DATA_PATH) -> tuple[dict, dict]:
    """
    Read the datasets and their app data written by the analysis.

    Parameters
    ----------
    root
        MADBench data directory with ``datasets.json``.

    Returns
    -------
    tuple[dict, dict]
        Datasets by ID and their data by ID, a dataset without a data file is
        skipped with a warning.
    """
    path = root / "datasets.json"

    if not path.exists():
        warnings.warn(f"{path} does not exist, no MADBench datasets.", stacklevel=2)
        return {}, {}

    datasets = {}
    data = {}

    for dataset in json.loads(path.read_text())["datasets"]:
        file = root / f"{dataset['id']}.json"

        if not file.exists():
            warnings.warn(f"Skipping {dataset['id']}, {file} is missing.", stacklevel=2)
            continue

        datasets[dataset["id"]] = dataset
        data[dataset["id"]] = json.loads(file.read_text())

    return datasets, data


def property_choices(
    options: list[dict], classes: list[str], value: str | None
) -> tuple[list[dict], str | None]:
    """
    Get the properties offered for a dataset.

    Parameters
    ----------
    options
        All property options.
    classes
        Structure classes of the dataset.
    value
        Selected property.

    Returns
    -------
    tuple[list[dict], str | None]
        The options, stress only for a dataset with bulk, and the selected property,
        the first option when the previous one is not offered.
    """
    offered = [
        option for option in options if option["value"] != "stress" or "bulk" in classes
    ]
    values = [option["value"] for option in offered]

    if value in values:
        return offered, value

    return offered, values[0] if values else None


def class_choices(
    classes: list[str], prop: str | None, value: str | None
) -> tuple[list[dict], str | None]:
    """
    Get the structure classes offered for a dataset and property.

    Parameters
    ----------
    classes
        Structure classes of the dataset.
    prop
        Selected property.
    value
        Selected structure class.

    Returns
    -------
    tuple[list[dict], str | None]
        Bulk only for stress, otherwise all and the classes of the dataset, and the
        selected class, bulk or the first class when the previous one is not offered.
    """
    if prop == "stress":
        offered = [option for option in CLASS_OPTIONS if option["value"] == "bulk"]
        offered = offered if "bulk" in classes else []
    else:
        offered = [
            option
            for option in CLASS_OPTIONS
            if option["value"] == "all" or option["value"] in classes
        ]

        # a dataset of one class needs no "All"
        if len(offered) == 2:
            offered = offered[1:]

    values = [option["value"] for option in offered]

    if value in values:
        return offered, value

    if "bulk" in values:
        return offered, "bulk"

    return offered, values[0] if values else None


def filtered_selection(
    dataset: dict, class_name: str, excluded: list[str] | None
) -> str:
    """
    Get the notice that hides a selection with an excluded element.

    Parameters
    ----------
    dataset
        Dataset entry of datasets.json, with the elements of each class.
    class_name
        Selected structure class.
    excluded
        Elements excluded in the global filter.

    Returns
    -------
    str
        The notice, empty when the selection has no excluded element.
    """
    if not excluded:
        return ""

    elements = dataset.get("elements")

    if not elements:
        return "Missing element metadata. Clear the element filter to see results."

    overlap = set(elements.get(class_name, elements["all"])).intersection(excluded)

    if not overlap:
        return ""

    return (
        "This selection includes excluded elements "
        f"({', '.join(sorted(overlap))}). Clear the filter or choose another selection."
    )


def coverage(text: str) -> tuple[int, int]:
    """
    Read a coverage field.

    Parameters
    ----------
    text
        Coverage, for example "148 / 199".

    Returns
    -------
    tuple[int, int]
        Scored and eligible frames.
    """
    scored, _, total = str(text).partition("/")

    return int(scored), int(total)


def complete(row: dict, prop: str) -> bool:
    """
    Check whether a model is ranked, scored on every eligible frame.

    Parameters
    ----------
    row
        Row of the errors table.
    prop
        Selected property.

    Returns
    -------
    bool
        True when the analysis ranks the model and it has every eligible frame.
    """
    if not row.get(f"{prop}_ranked"):
        return False

    scored, total = coverage(row[f"{prop}_coverage"])

    return scored == total and total > 0


def reasons_text(reasons: dict[str, int]) -> str:
    """
    List why frames have no score.

    Parameters
    ----------
    reasons
        Number of frames by reason.

    Returns
    -------
    str
        One sentence with the reasons and their frame counts, most frequent first.
    """
    if not reasons:
        return "Every labelled frame is scored."

    ordered = sorted(reasons.items(), key=lambda item: -item[1])

    return "Frames without a score: " + ", ".join(
        f"{count} {reason}" for reason, count in ordered
    )


def model_tooltip(model: dict, extra: str = "") -> dict:
    """
    Get the tooltip of a model name.

    Parameters
    ----------
    model
        Model entry of the app data.
    extra
        Further line, for example why frames have no score.

    Returns
    -------
    dict
        Markdown tooltip for the model cell.
    """
    lines = [
        f"**{model['name']}**",
        f"Identifier: `{model['identifier']}`",
        f"Checkpoint: {model['checkpoint']}",
        f"Training: {model['training_data']}",
    ]

    return {
        "value": "  \n".join([*lines, extra] if extra else lines),
        "type": "markdown",
    }


def number(nully: str, precision: int) -> Format:
    """
    Get a fixed point format with a label for empty cells.

    Parameters
    ----------
    nully
        Text shown instead of an empty value.
    precision
        Digits after the decimal point.

    Returns
    -------
    Format
        Dash table number format.
    """
    return Format(precision=precision, scheme=Scheme.fixed, nully=nully)


def dropdown(identifier: str, label: str, options: list, value: str | None) -> Div:
    """
    Build a labelled dropdown.

    Parameters
    ----------
    identifier
        Component ID.
    label
        Label above the dropdown.
    options
        Dropdown options.
    value
        Selected value.

    Returns
    -------
    Div
        Label and dropdown.
    """
    return Div(
        [
            Label(label),
            dcc.Dropdown(
                id=identifier,
                options=options,
                value=value,
                clearable=False,
                style={"width": "270px"},
            ),
        ]
    )


def data_table(identifier: str, **kwargs) -> DataTable:
    """
    Build a table with the model column pinned.

    Parameters
    ----------
    identifier
        Component ID.
    **kwargs
        Further DataTable arguments.

    Returns
    -------
    DataTable
        Dash table.
    """
    return DataTable(
        id=identifier,
        style_table={"minWidth": "100%", "overflowX": "auto"},
        style_cell=CELL_STYLE,
        style_cell_conditional=[PINNED_STYLE],
        style_header=HEADER_STYLE,
        style_header_conditional=[{**PINNED_STYLE, "zIndex": 2}],
        tooltip_delay=0,
        tooltip_duration=None,
        page_size=120,
        **kwargs,
    )


def rank_colours(rows: list[dict], columns: list[str]) -> list[dict]:
    """
    Colour each column by the rank of the ranked scores in it.

    Parameters
    ----------
    rows
        Table rows, None where a score is not ranked.
    columns
        Numeric columns to colour, lower is better.

    Returns
    -------
    list[dict]
        Conditional styles, cells without a ranked score stay uncoloured.
    """
    if not rows:
        return []

    scored = [dict(row) for row in rows]

    for column in columns:
        values = sorted({row[column] for row in rows if row[column] is not None})

        for row in scored:
            if row[column] is not None:
                rank = values.index(row[column])
                row[column] = rank / (len(values) - 1) if len(values) > 1 else 0.0

    style = []

    for column in columns:
        style += get_table_style(
            rows, scored_data=scored, normalized=True, all_cols=False, col_names=column
        )

    # keep colours, do not dim columns
    return [
        entry
        for entry in style
        if "backgroundColor" in entry and entry.get("color") != "transparent"
    ]


class MadbenchApp(BaseApp):
    """
    Shared loading, selectors and header of the two MADBench pages.

    Parameters
    ----------
    name
        Benchmark name shown in the app.
    description
        Benchmark description shown in the app.
    """

    # folder of the empty metrics table
    part = ""

    def __init__(self, name: str, description: str) -> None:
        """
        Load the app data and initialise the app.

        Parameters
        ----------
        name
            Benchmark name shown in the app.
        description
            Benchmark description shown in the app.
        """
        # loaded once, the callbacks only read it
        self.datasets, self.data = load_data()

        super().__init__(
            name=name,
            description=description,
            table_path=DATA_PATH / self.part / f"{self.part}_metrics_table.json",
            info_path=DATA_PATH / self.part / "info.json",
            extra_components=[],
            docs_url=DOCS_URL,
            test_suite_ids=TEST_SUITE_ID,
            include_ml_peg=False,
        )

    def classes(self, dataset: str) -> list[str]:
        """
        Get the structure classes of a dataset.

        Parameters
        ----------
        dataset
            Dataset ID.

        Returns
        -------
        list[str]
            Structure classes, empty for an unknown dataset.
        """
        return self.datasets.get(dataset, {}).get("classes", [])

    def notice(self, dataset: str, class_name: str, excluded: list[str] | None) -> str:
        """
        Get the notice shown instead of the tables of a selection.

        Parameters
        ----------
        dataset
            Selected dataset ID.
        class_name
            Selected structure class.
        excluded
            Elements excluded in the global filter.

        Returns
        -------
        str
            Why nothing is shown, empty when the tables can be shown.
        """
        if dataset not in self.data or class_name is None:
            return "No labels in this selection."

        return filtered_selection(self.datasets[dataset], class_name, excluded)

    def missing_text(self, dataset: str) -> str:
        """
        Name the reference files missing from a dataset.

        Parameters
        ----------
        dataset
            Selected dataset ID.

        Returns
        -------
        str
            One sentence, empty when every reference file is present.
        """
        missing = self.datasets.get(dataset, {}).get("missing_references")

        if not missing:
            return ""

        return f"Missing reference files: {', '.join(missing)}. "

    def default_dataset(self) -> str | None:
        """
        Get the dataset selected when the page opens.

        Returns
        -------
        str | None
            The internal MAD-2 set when present, otherwise the first dataset.
        """
        if INTERNAL_DATASET in self.datasets:
            return INTERNAL_DATASET

        return next(iter(self.datasets), None)

    def selectors(self) -> list[Div]:
        """
        Build the dataset, property and structure selectors.

        Returns
        -------
        list[Div]
            The three labelled dropdowns.
        """
        dataset = self.default_dataset()
        classes = self.classes(dataset)
        property_options, prop = property_choices(PROPERTY_OPTIONS, classes, "forces")
        class_options, class_name = class_choices(classes, prop, "bulk")
        datasets = [{"label": d["label"], "value": k} for k, d in self.datasets.items()]

        return [
            dropdown(f"{self.name}-dataset", "Dataset", datasets, dataset),
            dropdown(f"{self.name}-property", "Property", property_options, prop),
            dropdown(f"{self.name}-class", "Structures", class_options, class_name),
        ]

    def header(self) -> list:
        """
        Get the title, description and documentation link.

        Returns
        -------
        list
            Header components.
        """
        return [
            html.H2(self.name),
            html.P(self.description),
            html.A(
                "View documentation →",
                href=self.docs_url,
                target="_blank",
                className="mlpeg-doc-link",
            ),
        ]

    def link_selectors(self) -> None:
        """Offer the properties and structures of the selected dataset."""

        @callback(
            Output(f"{self.name}-property", "options"),
            Output(f"{self.name}-property", "value"),
            Input(f"{self.name}-dataset", "value"),
            State(f"{self.name}-property", "value"),
        )
        def properties_for_dataset(dataset: str, prop: str) -> tuple[list[dict], str]:
            """
            Offer stress only for a dataset with bulk.

            Parameters
            ----------
            dataset
                Selected dataset ID.
            prop
                Selected property.

            Returns
            -------
            tuple[list[dict], str]
                The options and the selected property.
            """
            return property_choices(PROPERTY_OPTIONS, self.classes(dataset), prop)

        @callback(
            Output(f"{self.name}-class", "options"),
            Output(f"{self.name}-class", "value"),
            Input(f"{self.name}-dataset", "value"),
            Input(f"{self.name}-property", "value"),
            State(f"{self.name}-class", "value"),
        )
        def classes_for_selection(
            dataset: str, prop: str, class_name: str
        ) -> tuple[list[dict], str]:
            """
            Offer the classes of the dataset, bulk only for stress.

            Parameters
            ----------
            dataset
                Selected dataset ID.
            prop
                Selected property.
            class_name
                Selected structure class.

            Returns
            -------
            tuple[list[dict], str]
                The options and the selected class.
            """
            return class_choices(self.classes(dataset), prop, class_name)


class ErrorsApp(MadbenchApp):
    """Errors of every model against one reference and one property at a time."""

    part = "errors"

    def reference_choices(
        self, dataset: str, reference: str | None
    ) -> tuple[list[dict], str | None]:
        """
        Get the references of a dataset.

        Parameters
        ----------
        dataset
            Dataset ID.
        reference
            Selected reference key.

        Returns
        -------
        tuple[list[dict], str | None]
            The options and the selected reference, the MAD-2 reference or the first
            when the previous one is not offered.
        """
        references = self.data.get(dataset, {}).get("references", {})
        options = [{"label": name, "value": key} for key, name in references.items()]

        if reference in references:
            return options, reference

        if MAD_REFERENCE in references:
            return options, MAD_REFERENCE

        return options, next(iter(references), None)

    def build_layout(self) -> Div:
        """
        Build the selectors and the table.

        Returns
        -------
        Div
            Benchmark layout.
        """
        references, reference = self.reference_choices(
            self.default_dataset(), MAD_REFERENCE
        )
        dataset, prop, structures = self.selectors()
        selectors = [
            dataset,
            dropdown(f"{self.name}-reference", "Reference", references, reference),
            prop,
            structures,
            dropdown(f"{self.name}-mode", "Model coverage", MODE_OPTIONS, "common"),
        ]

        return Div(
            [
                *self.header(),
                Div(selectors, style=SELECTOR_STYLE),
                Div(id=f"{self.name}-summary", style=NOTE_STYLE),
                data_table(
                    f"{self.name}-mad-table", columns=[], data=[], sort_action="native"
                ),
            ]
        )

    def errors_view(
        self,
        dataset: str,
        reference: str,
        prop: str,
        class_name: str,
        mode: str,
        selected_models: list[str] | None,
    ) -> tuple[list[dict], list[dict], list[dict], list[dict], str]:
        """
        Show one property of every model for the selected reference and frames.

        Parameters
        ----------
        dataset
            Selected dataset ID.
        reference
            Selected reference key.
        prop
            Selected property, forces, energy or stress.
        class_name
            Selected structure class.
        mode
            Common frames or the frames predicted by each model.
        selected_models
            Models selected in the global model filter, None before it loads.

        Returns
        -------
        tuple[list[dict], list[dict], list[dict], list[dict], str]
            Rows, columns, tooltips, colours and the summary line.
        """
        errors = self.data[dataset]["errors"]
        key = f"{reference}|{class_name}|all|all"

        if key not in errors["summaries"]:
            return [], [], [], [], "No labels in this selection."

        summary = errors["summaries"][key]

        if prop == "stress" and not summary["stress_labels"]:
            return [], [], [], [], "No stress labels here, only bulk has stress."

        models = self.data[dataset]["models"]
        rows = [
            row for row in errors["rows"][f"{key}|{mode}"] if row["model"] in models
        ]

        if prop == "energy":
            rows = [row for row in rows if row["comparable"]]

        if selected_models is not None:
            rows = [row for row in rows if row["model"] in selected_models]

        # ranked models first, by MAE
        ranked = sorted(
            (row for row in rows if complete(row, prop)),
            key=lambda row: row[f"{prop}_mae"],
        )
        rows = ranked + [row for row in rows if not complete(row, prop)]

        _, unit, precision, _ = PROPERTIES[prop]
        empty = "-" if mode == "common" else "no prediction"
        columns = [
            {"id": "MLIP", "name": "Model"},
            {"id": "status", "name": "Status"},
            {"id": "frames", "name": "Frames", "type": "numeric"},
        ] + [
            {
                "id": stat,
                "name": f"{name} [{unit}]",
                "type": "numeric",
                "format": number(empty, precision),
            }
            for stat, name in STATISTICS.items()
        ]

        # ranked models share these frames
        shared = summary["common"][prop]["frames"]
        table = []
        tooltips = []

        for row in rows:
            ranked_row = complete(row, prop)
            scored, total = coverage(row[f"{prop}_coverage"])

            table.append(
                {
                    "id": row["model"],
                    "MLIP": models[row["model"]]["name"],
                    "status": "Ranked" if ranked_row else "Unranked",
                    "frames": shared if mode == "common" and ranked_row else scored,
                    **{stat: row[f"{prop}_{stat}"] for stat in STATISTICS},
                }
            )

            if prop == "energy":
                text = f"Scored on {scored} of {total} frames, {row['energies']}."
            else:
                text = f"Scored on {scored} of {total} labelled frames. "
                text += reasons_text(row["not_scored"])

            tooltips.append(
                {
                    "MLIP": model_tooltip(models[row["model"]]),
                    "frames": {"value": text, "type": "markdown"},
                }
            )

        colours = rank_colours(
            [
                {**line, **dict.fromkeys(STATISTICS)} if index >= len(ranked) else line
                for index, line in enumerate(table)
            ],
            list(STATISTICS),
        )
        notes = [
            self.missing_text(dataset),
            f"{summary['labels']} of {summary['benchmark_frames']} benchmark frames "
            "labelled by this reference.",
            RANK_NOTE,
            ENERGY_NOTE if prop == "energy" else "",
        ]

        return table, columns, tooltips, colours, " ".join(filter(None, notes))

    def register_callbacks(self) -> None:
        """Register the selector and table callbacks."""
        self.link_selectors()

        @callback(
            Output(f"{self.name}-reference", "options"),
            Output(f"{self.name}-reference", "value"),
            Input(f"{self.name}-dataset", "value"),
            State(f"{self.name}-reference", "value"),
        )
        def references_for_dataset(
            dataset: str, reference: str
        ) -> tuple[list[dict], str]:
            """
            Offer the references of the selected dataset.

            Parameters
            ----------
            dataset
                Selected dataset ID.
            reference
                Selected reference key.

            Returns
            -------
            tuple[list[dict], str]
                Reference options and the selected reference.
            """
            return self.reference_choices(dataset, reference)

        @callback(
            Output(f"{self.name}-mad-table", "data"),
            Output(f"{self.name}-mad-table", "columns"),
            Output(f"{self.name}-mad-table", "tooltip_data"),
            Output(f"{self.name}-mad-table", "style_data_conditional"),
            Output(f"{self.name}-summary", "children"),
            Input(f"{self.name}-dataset", "value"),
            Input(f"{self.name}-reference", "value"),
            Input(f"{self.name}-property", "value"),
            Input(f"{self.name}-class", "value"),
            Input(f"{self.name}-mode", "value"),
            Input("selected-models-store", "data"),
            Input("element-filter", "data"),
        )
        def update_table(
            dataset: str,
            reference: str,
            prop: str,
            class_name: str,
            mode: str,
            selected_models: list[str] | None,
            excluded: list[str] | None,
        ) -> tuple[list[dict], list[dict], list[dict], list[dict], str]:
            """
            Show one property of every model for the selected reference and frames.

            Parameters
            ----------
            dataset
                Selected dataset ID.
            reference
                Selected reference key.
            prop
                Selected property, forces, energy or stress.
            class_name
                Selected structure class.
            mode
                Common frames or the frames predicted by each model.
            selected_models
                Models selected in the global model filter, None before it loads.
            excluded
                Elements excluded in the global filter.

            Returns
            -------
            tuple[list[dict], list[dict], list[dict], list[dict], str]
                Rows, columns, tooltips, colours and the summary line.
            """
            message = self.notice(dataset, class_name, excluded)

            if message:
                return [], [], [], [], message

            return self.errors_view(
                dataset, reference, prop, class_name, mode, selected_models
            )


class ComparisonApp(MadbenchApp):
    """The six references compared with each other and with every model."""

    part = "comparison"

    def build_layout(self) -> Div:
        """
        Build the selectors, the reference matrix and the model table.

        Returns
        -------
        Div
            Benchmark layout.
        """
        return Div(
            [
                *self.header(),
                Div(self.selectors(), style=SELECTOR_STYLE),
                html.H3("Difference between the references"),
                Div(id=f"{self.name}-disagreement", style={"marginBottom": "24px"}),
                html.H3("Model errors against each reference"),
                Div(id=f"{self.name}-summary", style=NOTE_STYLE),
                data_table(
                    f"{self.name}-comparison-table",
                    columns=[],
                    data=[],
                    sort_action="native",
                ),
            ]
        )

    def disagreement_table(self, dataset: str, prop: str, class_name: str) -> list:
        """
        Build the mean absolute difference between every pair of references.

        Parameters
        ----------
        dataset
            Selected dataset ID.
        prop
            Selected property.
        class_name
            Selected class, or all classes.

        Returns
        -------
        list
            Frame note and matrix.
        """
        if prop == "energy":
            message = "The references are compared on forces and stress only."
            return [Div(message, style=NOTE_STYLE)]

        entry = self.data[dataset]["disagreement"].get(class_name)

        if entry is None:
            return [Div("No frames in this selection.", style=NOTE_STYLE)]

        references = self.data[dataset]["references"]
        label, unit, precision, suffix = PROPERTIES[prop]
        matrix = entry[f"{prop}_mae_{suffix}"]
        rows = [
            {
                "MLIP": name,
                **{other: matrix.get(key, {}).get(other) for other in references},
            }
            for key, name in references.items()
        ]
        columns = [{"id": "MLIP", "name": f"{label} MAE [{unit}]"}] + [
            {
                "id": key,
                "name": name,
                "type": "numeric",
                "format": number("-", precision),
            }
            for key, name in references.items()
        ]

        if prop == "forces":
            notes = [
                f"{entry['forces_frames']:,} structures with the same atoms and "
                "geometry in all six references."
            ]
            if entry["cell_differs_frames"]:
                notes.append(
                    f"For {entry['cell_differs_frames']:,} of them the MAD-2 frame "
                    "has another cell or periodicity than the VASP frames."
                )
        else:
            notes = [
                f"{entry['stress_frames']:,} bulk structures with the same cell in all "
                "six references."
            ]

        if entry["geometry_mismatch"]:
            notes.append(
                f"{len(entry['geometry_mismatch']):,} structures left out, their "
                "geometry differs between the references."
            )

        return [
            Div(" ".join(notes), style=NOTE_STYLE),
            data_table(f"{self.name}-disagreement-table", columns=columns, data=rows),
        ]

    def comparison_view(
        self,
        dataset: str,
        prop: str,
        class_name: str,
        selected_models: list[str] | None,
    ) -> tuple[list[dict], list[dict], list[dict], list[dict], str]:
        """
        Show every model against each reference on the frames labelled by all six.

        Parameters
        ----------
        dataset
            Selected dataset ID.
        prop
            Selected property, forces, energy or stress.
        class_name
            Selected structure class.
        selected_models
            Models selected in the global model filter, None before it loads.

        Returns
        -------
        tuple[list[dict], list[dict], list[dict], list[dict], str]
            Rows, columns, tooltips, colours and the summary line.
        """
        entry = self.data[dataset]["comparison"]["entries"].get(
            f"{class_name}|all|full"
        )

        if entry is None:
            return (
                [],
                [],
                [],
                [],
                "No structure is labelled by all six references here.",
            )

        references = self.data[dataset]["references"]
        models = self.data[dataset]["models"]
        _, unit, precision, suffix = PROPERTIES[prop]
        field = f"{prop}_mae_{suffix}"
        rows = []

        for model, cells in entry["models"].items():
            if model not in models:
                continue
            if selected_models is not None and model not in selected_models:
                continue

            row = {
                "id": model,
                "MLIP": models[model]["name"],
                **{key: cells["references"][key][field] for key in references},
            }
            tooltip = {"MLIP": model_tooltip(models[model])}

            # energy is ranked per reference
            if prop == "energy":
                energy = cells["energy"]

                if not any(energy[key]["frames"] for key in references):
                    continue

                ranked = {key: energy[key]["ranked"] for key in references}

                for key in references:
                    cell = energy[key]
                    text = f"Energy on {cell['frames']} of {cell['comparable']} "
                    text += "comparable frames, "
                    text += "ranked" if cell["ranked"] else "not ranked"
                    if cell["not_compared"]:
                        text += ". " + reasons_text(cell["not_compared"])
                    tooltip[key] = text
            else:
                used = cells["properties"][prop]
                row["status"] = "Ranked" if used["in_cohort"] else "Unranked"
                row["frames"] = used["frames"]
                ranked = dict.fromkeys(references, used["in_cohort"])
                tooltip["MLIP"] = model_tooltip(
                    models[model], reasons_text(cells["not_scored"])
                )

            rows.append((row, ranked, tooltip))

        # ranked models first, then by name
        rows.sort(key=lambda item: (not any(item[1].values()), item[0]["MLIP"]))

        columns = [{"id": "MLIP", "name": f"Model, MAE [{unit}]"}]

        if prop != "energy":
            columns += [
                {"id": "status", "name": "Status"},
                {"id": "frames", "name": "Frames", "type": "numeric"},
            ]

        columns += [
            {
                "id": key,
                "name": name,
                "type": "numeric",
                "format": number("no prediction", precision),
            }
            for key, name in references.items()
        ]

        colours = rank_colours(
            [
                {
                    **row,
                    **{key: row[key] if ranked[key] else None for key in references},
                }
                for row, ranked, _ in rows
            ],
            list(references),
        )
        selected = self.classes(dataset) if class_name == "all" else [class_name]
        mad_frames = dataset == INTERNAL_DATASET and any(
            name != "bulk" for name in selected
        )
        notes = [
            self.missing_text(dataset),
            RANK_NOTE,
            ENERGY_NOTE if prop == "energy" else "",
            MAD_COLUMN_NOTE if mad_frames else "",
        ]

        return (
            [row for row, _, _ in rows],
            columns,
            [tooltip for _, _, tooltip in rows],
            colours,
            " ".join(filter(None, notes)),
        )

    def register_callbacks(self) -> None:
        """Register the selector, matrix and table callbacks."""
        self.link_selectors()

        @callback(
            Output(f"{self.name}-disagreement", "children"),
            Output(f"{self.name}-comparison-table", "data"),
            Output(f"{self.name}-comparison-table", "columns"),
            Output(f"{self.name}-comparison-table", "tooltip_data"),
            Output(f"{self.name}-comparison-table", "style_data_conditional"),
            Output(f"{self.name}-summary", "children"),
            Input(f"{self.name}-dataset", "value"),
            Input(f"{self.name}-property", "value"),
            Input(f"{self.name}-class", "value"),
            Input("selected-models-store", "data"),
            Input("element-filter", "data"),
        )
        def update_page(
            dataset: str,
            prop: str,
            class_name: str,
            selected_models: list[str] | None,
            excluded: list[str] | None,
        ) -> tuple:
            """
            Show the reference matrix and the model table of the selection.

            Parameters
            ----------
            dataset
                Selected dataset ID.
            prop
                Selected property, forces, energy or stress.
            class_name
                Selected structure class.
            selected_models
                Models selected in the global model filter, None before it loads.
            excluded
                Elements excluded in the global filter.

            Returns
            -------
            tuple
                Matrix, rows, columns, tooltips, colours and the summary line.
            """
            message = self.notice(dataset, class_name, excluded)

            if message:
                return [Div(message, style=NOTE_STYLE)], [], [], [], [], message

            return (
                self.disagreement_table(dataset, prop, class_name),
                *self.comparison_view(dataset, prop, class_name, selected_models),
            )
