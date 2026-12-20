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
from ml_peg.app.utils.build_components import build_speed_badge, build_test_suite_badge
from ml_peg.app.utils.build_credits import build_benchmark_credit_components
from ml_peg.app.utils.theory import reference_category, reference_group
from ml_peg.app.utils.utils import load_model_registry_configs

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

CLASS_LABELS = {option["value"]: option["label"] for option in CLASS_OPTIONS}

# never a dataset ID
ALL_DATASETS = "*"

# PBE+U counts as PBE
REFERENCE_FUNCTIONALS = {
    "mad/r2scan": "r²SCAN",
    "matpes/r2scan": "r²SCAN",
    "matpes/pbe": "PBE",
    "omat24/static": "PBE",
    "alexandria/static": "PBE",
    "mptrj/static": "PBE",
}

OUTLINE = "inset 0 0 0 2px #d9534f"

MISMATCH_KEY = (
    "A red outline marks a different training functional for this model head. "
    "Matching functionals can still differ in spin, core treatment or other settings."
)

# MAD-2 cells differ from VASP cells here
INTERNAL_DATASET = "mad2"
MAD_REFERENCE = "mad/r2scan"

RANK_NOTE = "Colours rank complete scores on shared frames within each column."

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


def excluded_elements(
    dataset: dict, class_name: str, excluded: list[str] | None
) -> set[str]:
    """
    Get the excluded elements present in a selection.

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
    set[str]
        Excluded elements found in the selection.
    """
    if not excluded:
        return set()

    elements = dataset["elements"]

    return set(elements.get(class_name, elements["all"])).intersection(excluded)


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
    overlap = excluded_elements(dataset, class_name, excluded)

    if not overlap:
        return ""

    return (
        "This selection includes excluded elements "
        f"({', '.join(sorted(overlap))}). Clear the filter or choose another selection."
    )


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
        f"Checkpoint: {model['checkpoint']}",
        f"Training: {model['training_data']}",
    ]

    return {
        "value": "  \n".join([*lines, extra] if extra else lines),
        "type": "markdown",
    }


def training_functional(level: str | None) -> str | None:
    """
    Get the functional of a registry level of theory.

    Parameters
    ----------
    level
        Level of theory of the model in the ML-PEG registry.

    Returns
    -------
    str | None
        The functional, None when the level is missing or names several.
    """
    if not level or " and " in level or "," in level:
        return None

    method = level.split("/")[0].split("+")[0].strip()

    if method == "DFT" or reference_category(method) is None:
        return None

    return reference_group(method)


def functional_note(level: str | None, reference: str) -> tuple[bool, str]:
    """
    Compare the training functional of a model with that of a reference.

    Parameters
    ----------
    level
        Level of theory of the model in the ML-PEG registry.
    reference
        Reference key.

    Returns
    -------
    tuple[bool, str]
        Whether the functionals are known to differ, and one sentence on it.
    """
    trained = training_functional(level)
    target = REFERENCE_FUNCTIONALS.get(reference)

    if trained is None:
        return False, "Training functional unknown from the model registry."

    if target is None:
        return False, "Functional of this reference unknown."

    if trained != target:
        text = f"DFT functional mismatch, trained on {trained}, reference {target}."
        return True, text

    return False, f"Same functional ({trained}), other DFT settings may differ."


def mismatch_key() -> Div:
    """
    Build the key of the functional mismatch outline.

    Returns
    -------
    Div
        Outlined swatch and its explanation.
    """
    swatch = html.Span(
        style={
            "display": "inline-block",
            "width": "14px",
            "height": "14px",
            "marginRight": "6px",
            "verticalAlign": "middle",
            "boxShadow": OUTLINE,
        }
    )

    return Div([swatch, MISMATCH_KEY], style=NOTE_STYLE)


def value_text(value: float | None, precision: int) -> str:
    """
    Format a statistic for a tooltip.

    Parameters
    ----------
    value
        Statistic, None when missing.
    precision
        Digits after the decimal point.

    Returns
    -------
    str
        The number, or a dash when missing.
    """
    return "-" if value is None else f"{value:.{precision}f}"


def error_cell(row: dict | None, prop: str, summary: dict) -> tuple[float | None, str]:
    """
    Get the MAE of one model on one sample and the details of the same score.

    Parameters
    ----------
    row
        Error row of the model, None without a prediction.
    prop
        Selected property, forces, energy or stress.
    summary
        Frame counts of the sample and reference.

    Returns
    -------
    tuple[float | None, str]
        The MAE, None when there is none, and the markdown tooltip.
    """
    if row is None:
        return None, "No prediction for this sample."

    if prop == "energy" and not row["comparable"]:
        return None, f"Energy not compared, {row['energies']}."

    scored = row[f"{prop}_scored"]
    total = row[f"{prop}_eligible"]

    if prop == "energy":
        coverage = f"Scored on {scored} of {total} frames, {row['energies']}."
    else:
        coverage = f"Scored on {scored} of {total} labelled frames."

    # the reasons are counted for forces only
    if prop == "forces":
        coverage += " " + reasons_text(row["not_scored"])

    value = row[f"{prop}_mae"]

    if value is None:
        return None, coverage

    if row[f"{prop}_ranked"]:
        frames = summary["common_frames"][prop]
        count = f"Ranked, on the {frames} frames shared by the ranked models."
    else:
        count = f"Unranked, on its own {scored} frames."

    return value, "  \n".join([statistics_text(row, prop), count, coverage])


def statistics_text(row: dict, prop: str) -> str:
    """
    List the statistics of one error row.

    Parameters
    ----------
    row
        Error row of the model.
    prop
        Selected property, forces, energy or stress.

    Returns
    -------
    str
        MAE, RMSE, 95th percentile and maximum with the unit.
    """
    _, unit, precision, _ = PROPERTIES[prop]
    values = ", ".join(
        f"{name} {value_text(row[f'{prop}_{stat}'], precision)}"
        for stat, name in STATISTICS.items()
    )

    return f"{values} {unit}"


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


def rank_colours(
    rows: list[dict], ranked: set[tuple[str, str]], columns: list[str]
) -> list[dict]:
    """
    Colour each column by the rank of the ranked scores in it.

    Parameters
    ----------
    rows
        Table rows with the model ID under ``id``.
    ranked
        Model ID and column of every ranked score.
    columns
        Numeric columns to colour, lower is better.

    Returns
    -------
    list[dict]
        Conditional styles bound to the model, other cells stay uncoloured.
    """
    style = []

    for column in columns:
        cells = [
            row
            for row in rows
            if (row["id"], column) in ranked and row[column] is not None
        ]
        values = sorted({row[column] for row in cells})

        for row in cells:
            # best rank scores 1 as in ML-PEG
            rank = values.index(row[column])
            score = 1 - rank / (len(values) - 1) if len(values) > 1 else 1.0

            rule = get_table_style(
                [{column: row[column]}],
                scored_data=[{column: score}],
                normalized=True,
                all_cols=False,
                col_names=column,
            )[0]

            style.append(
                {
                    "if": {
                        "filter_query": "{id} = " + json.dumps(row["id"]),
                        "column_id": column,
                    },
                    "backgroundColor": rule["backgroundColor"],
                    "color": rule["color"],
                }
            )

    return style


def outlines(cells: list[tuple[str, str]]) -> list[dict]:
    """
    Outline the cells with a known functional mismatch.

    Parameters
    ----------
    cells
        Model ID and column of every outlined cell.

    Returns
    -------
    list[dict]
        Conditional styles with a thin red outline.
    """
    return [
        {
            "if": {"filter_query": "{id} = " + json.dumps(model), "column_id": column},
            "boxShadow": OUTLINE,
        }
        for model, column in cells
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

        # one registry entry per model and head
        self.levels = {
            model: config.get("level_of_theory")
            for model, config in load_model_registry_configs().items()
            if isinstance(config, dict)
        }

        # both pages read the errors table, which gives the credits of the calculation
        super().__init__(
            name=name,
            description=description,
            table_path=DATA_PATH / "errors" / "errors_metrics_table.json",
            info_path=DATA_PATH / "errors" / "info.json",
            extra_components=[],
            docs_url=DOCS_URL,
            test_suite_ids=TEST_SUITE_ID,
            include_ml_peg=False,
        )

    def dataset_ids(self, dataset: str) -> list[str]:
        """
        Get the datasets of a selection.

        Parameters
        ----------
        dataset
            Dataset ID, or all datasets.

        Returns
        -------
        list[str]
            Dataset IDs with app data.
        """
        if dataset == ALL_DATASETS:
            return list(self.data)

        return [dataset] if dataset in self.data else []

    def classes(self, dataset: str) -> list[str]:
        """
        Get the structure classes of a dataset.

        Parameters
        ----------
        dataset
            Dataset ID, or all datasets.

        Returns
        -------
        list[str]
            Structure classes, empty for an unknown dataset.
        """
        classes = []

        for key in self.dataset_ids(dataset):
            classes += [
                name for name in self.datasets[key]["classes"] if name not in classes
            ]

        return classes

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
            Selected dataset ID, or all datasets.

        Returns
        -------
        str
            One sentence per dataset, empty when every reference file is present.
        """
        sentences = []

        for key in self.dataset_ids(dataset):
            missing = self.datasets[key].get("missing_references")

            if missing:
                label = self.datasets[key]["label"]
                files = ", ".join(missing)
                sentences.append(f"{label} misses reference files {files}.")

        return " ".join(sentences)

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
        Get the title, badges, description, credits and documentation link.

        Returns
        -------
        list
            Header components, built as in the standard benchmark layout.
        """
        badges = [build_test_suite_badge(name) for name in self.test_suite_ids]
        speed = build_speed_badge(getattr(self.table, "speed", None))
        title = Div(
            [html.H2(self.name, style={"margin": "0"}), *badges],
            style={
                "display": "flex",
                "alignItems": "center",
                "flexWrap": "wrap",
                "gap": "10px",
            },
        )

        return [
            title,
            *([Div(speed, style={"margin": "8px 0 0"})] if speed else []),
            html.H3(self.description),
            build_benchmark_credit_components(
                self.credits, test_suite_ids=self.test_suite_ids, name=self.name
            ),
            html.A(
                "View documentation →",
                href=self.docs_url,
                target="_blank",
                className="mlpeg-doc-link",
            ),
        ]

    def link_properties(self) -> None:
        """Offer the properties of the selected dataset."""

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

    def link_classes(self) -> None:
        """Offer the structures of the selected dataset and property."""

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

    def reference_choices(
        self, dataset: str, reference: str | None
    ) -> tuple[list[dict], str | None]:
        """
        Get the references of a dataset.

        Parameters
        ----------
        dataset
            Dataset ID, or all datasets.
        reference
            Selected reference key.

        Returns
        -------
        tuple[list[dict], str | None]
            The options and the selected reference, the MAD-2 reference or the first
            when the previous one is not offered.
        """
        references = {}

        for key in self.dataset_ids(dataset):
            references.update(self.data[key]["references"])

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
        dataset = ALL_DATASETS if len(self.datasets) > 1 else self.default_dataset()
        references, reference = self.reference_choices(dataset, MAD_REFERENCE)
        properties, prop = property_choices(
            PROPERTY_OPTIONS, self.classes(dataset), "forces"
        )
        datasets = [{"label": d["label"], "value": k} for k, d in self.datasets.items()]

        if len(datasets) > 1:
            datasets.insert(0, {"label": "All", "value": ALL_DATASETS})

        selectors = [
            dropdown(f"{self.name}-dataset", "Dataset", datasets, dataset),
            dropdown(f"{self.name}-reference", "Reference", references, reference),
            dropdown(f"{self.name}-property", "Property", properties, prop),
        ]

        return Div(
            [
                *self.header(),
                Div(selectors, style=SELECTOR_STYLE),
                Div(id=f"{self.name}-summary", style=NOTE_STYLE),
                mismatch_key(),
                data_table(
                    f"{self.name}-mad-table", columns=[], data=[], sort_action="native"
                ),
            ]
        )

    def error_columns(
        self, dataset: str, reference: str, prop: str
    ) -> list[tuple[str, str, dict]]:
        """
        Get the samples and structure classes shown as columns.

        Parameters
        ----------
        dataset
            Selected dataset ID, or all datasets.
        reference
            Selected reference key.
        prop
            Selected property, forces, energy or stress.

        Returns
        -------
        list[tuple[str, str, dict]]
            Dataset ID, class and frame counts of each column, one column per sample
            for all datasets and one per class for one dataset, bulk only for stress.
        """
        columns = []

        for key in self.dataset_ids(dataset):
            classes = self.datasets[key]["classes"]
            summaries = self.data[key]["errors"]["summaries"]

            if prop == "stress":
                wanted = ["bulk"]
            elif len(classes) == 1:
                wanted = classes
            elif dataset == ALL_DATASETS:
                wanted = ["all"]
            else:
                wanted = ["all", *classes]

            for class_name in wanted:
                summary = summaries.get(f"{reference}|{class_name}")

                if summary is None:
                    continue
                if prop == "stress" and not summary["stress_labels"]:
                    continue

                columns.append((key, class_name, summary))

        return columns

    def errors_view(
        self,
        dataset: str,
        reference: str,
        prop: str,
        selected_models: list[str] | None,
        excluded: list[str] | None,
    ) -> tuple[list[dict], list[dict], list[dict], dict, list[dict], str]:
        """
        Show the MAE of every model on each sample, or each class of one sample.

        Parameters
        ----------
        dataset
            Selected dataset ID, or all datasets.
        reference
            Selected reference key.
        prop
            Selected property, forces, energy or stress.
        selected_models
            Models selected in the global model filter, None before it loads.
        excluded
            Elements excluded in the global filter.

        Returns
        -------
        tuple[list[dict], list[dict], list[dict], dict, list[dict], str]
            Rows, columns, cell tooltips, header tooltips, styles and the summary line.
        """
        if prop not in PROPERTIES:
            return [], [], [], {}, [], "No labels in this selection."

        _, unit, precision, _ = PROPERTIES[prop]
        columns = [{"id": "MLIP", "name": f"Model, MAE [{unit}]"}]
        headers = {}
        lookups = {}
        hidden = []
        models = {}

        for index, (key, class_name, summary) in enumerate(
            self.error_columns(dataset, reference, prop)
        ):
            label = self.datasets[key]["label"]
            class_label = CLASS_LABELS.get(class_name, class_name)
            name = label if dataset == ALL_DATASETS else class_label

            if excluded_elements(self.datasets[key], class_name, excluded):
                hidden.append(name)
                continue

            column = f"c{index}"
            columns.append(
                {
                    "id": column,
                    "name": name,
                    "type": "numeric",
                    "format": number("-", precision),
                }
            )
            labelled = summary["stress_labels" if prop == "stress" else "labels"]
            headers[column] = (
                f"{label}, {class_label}. {labelled} of "
                f"{summary['benchmark_frames']} benchmark frames have labels. "
                f"Ranked models share "
                f"{summary['common_frames'][prop]} frames."
            )

            rows = self.data[key]["errors"]["rows"]
            selection = f"{reference}|{class_name}"
            common = {r["model"]: r for r in rows[f"{selection}|common"]}
            available = {r["model"]: r for r in rows[f"{selection}|available"]}
            lookups[column] = (common, available, summary)
            models.update(self.data[key]["models"])

        notes = [
            self.missing_text(dataset),
            f"Hidden, with excluded elements: {', '.join(hidden)}." if hidden else "",
        ]

        if not lookups:
            if not hidden:
                notes.insert(0, "No labels in this selection.")
            return [], [], [], {}, [], " ".join(filter(None, notes))

        table = []
        tooltips = []
        ranked = set()
        mismatched = []
        without_energy = 0

        for model in sorted(models):
            if selected_models is not None and model not in selected_models:
                continue

            mismatch, functional = functional_note(self.levels.get(model), reference)
            line = {"id": model, "MLIP": model}
            tips = {"MLIP": model_tooltip(models[model], functional)}

            for column, (rows, available, summary) in lookups.items():
                row = rows.get(model)
                value, text = error_cell(row, prop, summary)
                line[column] = value

                if row and row[f"{prop}_ranked"]:
                    ranked.add((model, column))
                    scored = row[f"{prop}_scored"]

                    # a ranked model can have more compatible energies than its peers
                    if scored > summary["common_frames"][prop]:
                        extra = statistics_text(available[model], prop)
                        text += f"  \nOn all its {scored} eligible frames, {extra}"

                if mismatch:
                    text += "  \n" + functional
                    if value is not None:
                        mismatched.append((model, column))

                tips[column] = {"value": text, "type": "markdown"}

            # a model without any comparable energy is left out
            if prop == "energy" and not any(
                model in rows and rows[model]["comparable"]
                for rows, _, _ in lookups.values()
            ):
                without_energy += 1
                continue

            table.append(line)
            tooltips.append(tips)

        styles = rank_colours(table, ranked, list(lookups)) + outlines(mismatched)
        notes += [
            "Hover for RMSE, p95, max and frame counts. Samples are never pooled.",
            "Stress on bulk only." if prop == "stress" else "",
            f"Models without comparable absolute energies omitted ({without_energy})."
            if without_energy
            else "",
            RANK_NOTE,
            ENERGY_NOTE if prop == "energy" else "",
        ]

        return (
            table,
            columns,
            tooltips,
            headers,
            styles,
            " ".join(filter(None, notes)),
        )

    def register_callbacks(self) -> None:
        """Register the selector and table callbacks."""
        self.link_properties()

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
            Output(f"{self.name}-mad-table", "tooltip_header"),
            Output(f"{self.name}-mad-table", "style_data_conditional"),
            Output(f"{self.name}-summary", "children"),
            Input(f"{self.name}-dataset", "value"),
            Input(f"{self.name}-reference", "value"),
            Input(f"{self.name}-property", "value"),
            Input("selected-models-store", "data"),
            Input("element-filter", "data"),
        )
        def update_table(
            dataset: str,
            reference: str,
            prop: str,
            selected_models: list[str] | None,
            excluded: list[str] | None,
        ) -> tuple[list[dict], list[dict], list[dict], dict, list[dict], str]:
            """
            Show the MAE of every model on each sample, or each class of one sample.

            Parameters
            ----------
            dataset
                Selected dataset ID, or all datasets.
            reference
                Selected reference key.
            prop
                Selected property, forces, energy or stress.
            selected_models
                Models selected in the global model filter, None before it loads.
            excluded
                Elements excluded in the global filter.

            Returns
            -------
            tuple[list[dict], list[dict], list[dict], dict, list[dict], str]
                Rows, columns, cell tooltips, header tooltips, styles and the summary.
            """
            return self.errors_view(dataset, reference, prop, selected_models, excluded)


class ComparisonApp(MadbenchApp):
    """The six references compared with each other and with every model."""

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
                mismatch_key(),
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
        entry = self.data[dataset]["comparison"]["entries"].get(class_name)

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
        mismatched = []

        for model, cells in entry["models"].items():
            if model not in models:
                continue
            if selected_models is not None and model not in selected_models:
                continue

            row = {
                "id": model,
                "MLIP": model,
                **{key: cells["references"][key][field] for key in references},
            }
            tooltip = {"MLIP": model_tooltip(models[model])}

            # energy is ranked per reference
            if prop == "energy":
                energy = cells["energy"]

                if not any(energy[key]["comparable"] for key in references):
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

            # the reasons are counted for forces only
            if prop == "forces":
                tooltip["MLIP"] = model_tooltip(
                    models[model], reasons_text(cells["not_scored"])
                )

            for key in references:
                mismatch, functional = functional_note(self.levels.get(model), key)
                tooltip[key] = f"{tooltip.get(key, '')} {functional}".strip()

                if mismatch and row[key] is not None:
                    mismatched.append((model, key))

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

        cohort = {
            (row["id"], key)
            for row, ranked, _ in rows
            for key in references
            if ranked[key]
        }
        colours = rank_colours([row for row, _, _ in rows], cohort, list(references))
        colours += outlines(mismatched)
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
        self.link_properties()
        self.link_classes()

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
