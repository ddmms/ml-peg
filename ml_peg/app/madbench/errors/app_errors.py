"""Run the MADBench app, six DFT references against each other and against models."""

from __future__ import annotations

from collections.abc import Callable
import json

from dash import Input, Output, callback, dcc, html
from dash.dash_table import DataTable
from dash.dash_table.Format import Format, Scheme
from dash.html import Div
import numpy as np

from ml_peg.analysis.utils.utils import get_table_style
from ml_peg.app import APP_ROOT
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils.build_components import build_speed_badge, build_test_suite_badge
from ml_peg.app.utils.build_credits import build_benchmark_credit_components

DATA_PATH = APP_ROOT / "data" / "madbench" / "errors"
DOCS_URL = "https://ddmms.github.io/ml-peg/user_guide/benchmarks/madbench.html"
MEAN = "mean"
TRAINING_TIP = (
    "MAE against the reference the model was trained on; the mean when there are two."
)

# training data of each model head and the references it matches
TRAINING = {
    "dpa-4-plus-omat": ("OMat24", ["omat24"]),
    "mace-matpes-r2scan": ("MatPES r2SCAN", ["matpes_r2scan"]),
    "mace-mh-1-omat": ("OMat24", ["omat24"]),
    "mace-mp-0a": ("MPtrj", ["mptrj"]),
    "mace-mp-0b3": ("MPtrj", ["mptrj"]),
    "mace-mpa-0": ("MPtrj and sAlex", ["mptrj", "alexandria"]),
    "mace-omat-0": ("OMat24", ["omat24"]),
    "mattersim-5M": ("MatterSim", []),
    "nequip-oam-xl-0p2": ("MPtrj and sAlex", ["mptrj", "alexandria"]),
    "pet-oam-xl": ("MPtrj and sAlex", ["mptrj", "alexandria"]),
    "sevennet-omni-mpa": ("MPtrj and sAlex", ["mptrj", "alexandria"]),
    "uma-s-1p1-omat": ("OMat24", ["omat24"]),
    "uma-s-1p2p1-ft-r2scan": ("MAD-1.6", ["mad2_r2scan"]),
    "uma-s-1p2p1-omat": ("OMat24", ["omat24"]),
}

# name, unit and decimals
PROPERTIES = {
    "forces": ("Forces", "meV/Å", 1),
    "stress": ("Bulk stress", "meV/Å³", 2),
}


def cell(
    samples: list[dict], prop: str, pick: Callable[[dict], dict]
) -> tuple[float | None, dict]:
    """
    Get the value and tooltip of one cell over the selected samples.

    Parameters
    ----------
    samples
        Selected samples.
    prop
        Property, forces or stress.
    pick
        Gets the statistics of this cell from the property entry of a sample.

    Returns
    -------
    tuple[float | None, dict]
        The MAE, or the mean of the per-sample MAEs, and a markdown table with one
        row per sample.
    """
    decimals = PROPERTIES[prop][2]
    lines = ["| | MAE | RMSE | p95 | max | N |", "|:--|--:|--:|--:|--:|--:|"]
    maes = []

    for sample in samples:
        stats = pick(sample[prop])
        maes.append(stats.get("mae"))

        if "mae" in stats:
            numbers = " | ".join(
                f"{stats[key]:.{decimals}f}" for key in ("mae", "rmse", "p95", "max")
            )
            lines.append(f"| {sample['label']} | {numbers} | {stats['count']} |")
        else:
            total = sample[prop]["structures"]
            lines.append(
                f"| {sample['label']} | - | - | - | - | {stats['count']} of {total} |"
            )

    value = None if None in maes else float(np.mean(maes))

    return value, {"value": "\n".join(lines), "type": "markdown"}


def training_note(model: str, key: str, name: str) -> tuple[bool, str]:
    """
    Compare the training reference of a model head with one reference.

    Parameters
    ----------
    model
        Model id in the ML-PEG registry.
    key
        Reference key.
    name
        Reference name.

    Returns
    -------
    tuple[bool, str]
        Whether the cell stays uncoloured, because the model was trained on another
        reference or its training reference is unknown, and a sentence saying why.
    """
    if model not in TRAINING:
        return True, "Training reference unknown."

    trained, keys = TRAINING[model]

    if key not in keys:
        return True, f"Trained on {trained}, reference {name}."

    return False, ""


def log_scores(rows: list[dict], columns: list[str]) -> list[dict]:
    """
    Score all values of a table on one logarithmic scale, 1 for the smallest.

    Parameters
    ----------
    rows
        Table rows.
    columns
        Numeric columns.

    Returns
    -------
    list[dict]
        Scores from 0 to 1 by row, missing values left out.
    """
    logs = [
        {column: np.log(row[column]) for column in columns if row[column] is not None}
        for row in rows
    ]
    values = [value for row in logs for value in row.values()]

    if not values:
        return logs

    low, high = min(values), max(values)
    span = high - low or 1.0

    return [
        {column: 1 - (value - low) / span for column, value in row.items()}
        for row in logs
    ]


def table(identifier: str, tooltip_header: dict[str, str]) -> DataTable:
    """
    Build an empty table that the callback fills.

    Parameters
    ----------
    identifier
        Component ID.
    tooltip_header
        Tooltip of each column header that has one.

    Returns
    -------
    DataTable
        Sortable table with tooltips on hover.
    """
    # without the shared hide column the pinned model column starts at the edge
    pinned = [{"if": {"column_id": "MLIP"}, "left": 0}]

    return DataTable(
        id=identifier,
        sort_action="native",
        style_cell_conditional=pinned,
        style_header_conditional=pinned,
        style_table={"overflowX": "auto"},
        style_cell={"fontSize": "13px", "padding": "4px 10px", "textAlign": "left"},
        style_header={"fontWeight": "bold", "whiteSpace": "normal"},
        tooltip_header=tooltip_header,
        tooltip_delay=0,
        tooltip_duration=None,
    )


class MadbenchApp(BaseApp):
    """
    Page with the reference matrix and the model table of MADBench.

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
        self.data = json.loads((DATA_PATH / "madbench.json").read_text())
        super().__init__(
            name=name,
            description=description,
            table_path=DATA_PATH / "errors_metrics_table.json",
            info_path=DATA_PATH / "info.json",
            extra_components=[],
            docs_url=DOCS_URL,
        )

    def build_layout(self) -> Div:
        """
        Build the header, the selectors and the two tables.

        Returns
        -------
        Div
            Benchmark layout.
        """
        samples = [{"label": "Mean over datasets", "value": MEAN}] + [
            {"label": sample["label"], "value": key}
            for key, sample in self.data["samples"].items()
        ]
        properties = [
            {"label": name, "value": key} for key, (name, _, _) in PROPERTIES.items()
        ]
        badges = [build_test_suite_badge(name) for name in self.test_suite_ids]
        speed = build_speed_badge(getattr(self.table, "speed", None))

        return Div(
            [
                Div(
                    [html.H2(self.name, style={"margin": "0"}), *badges],
                    style={"display": "flex", "alignItems": "center", "gap": "10px"},
                ),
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
                Div(
                    [
                        dcc.Dropdown(
                            samples,
                            MEAN,
                            id=f"{self.name}-sample",
                            clearable=False,
                            style={"width": "270px"},
                        ),
                        dcc.Dropdown(
                            properties,
                            "forces",
                            id=f"{self.name}-property",
                            clearable=False,
                            style={"width": "270px"},
                        ),
                    ],
                    style={"display": "flex", "gap": "12px"},
                ),
                Div(
                    id=f"{self.name}-note",
                    style={"color": "#555555", "margin": "6px 0"},
                ),
                html.H3("Reference against reference"),
                table(f"{self.name}-references", {}),
                html.H3("Model against reference", style={"marginTop": "32px"}),
                Div(
                    "Cells are coloured only where the model is compared with the "
                    "reference it was trained on.",
                    style={"color": "#555555", "margin": "6px 0"},
                ),
                table(f"{self.name}-models", {"training": TRAINING_TIP}),
            ]
        )

    def view(
        self,
        sample: str,
        prop: str,
        selected: list[str] | None,
        excluded: list[str] | None,
    ) -> tuple:
        """
        Fill both tables for one selection.

        Parameters
        ----------
        sample
            Sample key, or the mean over samples.
        prop
            Property, forces or stress.
        selected
            Models kept by the model filter, None for all.
        excluded
            Elements excluded by the element filter.

        Returns
        -------
        tuple
            Note, then columns, rows, tooltips and styles of the reference table,
            then of the model table.
        """
        name, unit, decimals = PROPERTIES[prop]
        keys = list(self.data["samples"]) if sample == MEAN else [sample]
        samples = [
            self.data["samples"][key]
            for key in keys
            if prop in self.data["samples"][key]
        ]
        hidden = [
            entry["label"]
            for entry in samples
            if set(entry["elements"]) & set(excluded or ())
        ]

        if not samples or hidden:
            note = (
                f"Hidden, with excluded elements: {', '.join(hidden)}."
                if hidden
                else f"No {name.lower()} labels in this dataset."
            )
            return note, [], [], [], [], [], [], [], []

        references = self.data["references"]
        number = Format(precision=decimals, scheme=Scheme.fixed, nully="-")
        value_columns = [
            {"id": key, "name": label, "type": "numeric", "format": number}
            for key, label in references.items()
        ]
        reference_rows, reference_tips = [], []

        for a, label in references.items():
            # the shared styles skip the MLIP column, which holds the name
            row, tips = {"id": a, "MLIP": label, a: None}, {}

            for b in references:
                if b != a:
                    row[b], tips[b] = cell(
                        samples, prop, lambda entry, a=a, b=b: entry["references"][a][b]
                    )

            reference_rows.append(row)
            reference_tips.append(tips)

        model_rows, model_tips, uncoloured, incomplete = [], [], [], []

        for model in self.data["models"]:
            if selected is not None and model not in selected:
                continue

            row, tips = {"id": model, "MLIP": model}, {}

            for key in references:
                row[key], tips[key] = cell(
                    samples,
                    prop,
                    lambda entry, model=model, key=key: (
                        entry["models"].get(model, {}).get(key, {"count": 0})
                    ),
                )
                mismatch, text = training_note(model, key, references[key])
                tips[key]["value"] += f"\n\n{text}" if text else ""

                if mismatch and row[key] is not None:
                    uncoloured.append((model, key))

            # a model without a value in any column is named in the note instead
            if all(row[key] is None for key in references):
                incomplete.append(model)
                continue

            # the mean of the cells against the training reference
            trained_on = TRAINING.get(model, ("", []))[1]
            own = [row[key] for key in trained_on if row[key] is not None]
            row["training"] = float(np.mean(own)) if own else None

            if not trained_on:
                uncoloured.append((model, "training"))

            model_rows.append(row)
            model_tips.append(tips)

        # smallest error against the training reference first, empty last
        order = sorted(
            range(len(model_rows)),
            key=lambda index: (
                model_rows[index]["training"] is None,
                model_rows[index]["training"] or 0.0,
            ),
        )
        model_rows = [model_rows[index] for index in order]
        model_tips = [model_tips[index] for index in order]

        # only cells against the training reference are coloured, on one log scale
        coloured = [
            {
                key: None if (row["id"], key) in uncoloured else value
                for key, value in row.items()
            }
            for row in model_rows
        ]
        model_styles = get_table_style(
            coloured,
            scored_data=log_scores(coloured, ["training", *references]),
            normalized=True,
            score_rows=model_rows,
        )

        # the shared styles hatch the other cells as missing, plain white replaces that
        hatched = {(f"{{MLIP}} = '{model}'", key) for model, key in uncoloured}
        model_styles = [
            style
            for style in model_styles
            if (style["if"].get("filter_query"), style["if"].get("column_id"))
            not in hatched
        ]
        model_styles += [
            {
                "if": {"filter_query": "{id} = " + json.dumps(model), "column_id": key},
                "backgroundColor": "white",
                "color": "inherit",
            }
            for model, key in uncoloured
        ]

        # one log scale over the whole matrix
        reference_styles = get_table_style(
            reference_rows,
            scored_data=log_scores(reference_rows, list(references)),
            normalized=True,
        )

        note = (
            f"Not shown, without a prediction for every structure: "
            f"{', '.join(incomplete)}."
            if incomplete
            else ""
        )

        return (
            note,
            [{"id": "MLIP", "name": f"Reference, MAE [{unit}]"}, *value_columns],
            reference_rows,
            reference_tips,
            # the diagonal stays blank
            [style for style in reference_styles if "backgroundImage" not in style],
            [
                {"id": "MLIP", "name": f"Model, MAE [{unit}]"},
                {
                    "id": "training",
                    "name": "Training reference",
                    "type": "numeric",
                    "format": number,
                },
                *value_columns,
            ],
            model_rows,
            model_tips,
            model_styles,
        )

    def register_callbacks(self) -> None:
        """Fill both tables from the selectors and the global filters."""
        callback(
            Output(f"{self.name}-note", "children"),
            Output(f"{self.name}-references", "columns"),
            Output(f"{self.name}-references", "data"),
            Output(f"{self.name}-references", "tooltip_data"),
            Output(f"{self.name}-references", "style_data_conditional"),
            Output(f"{self.name}-models", "columns"),
            Output(f"{self.name}-models", "data"),
            Output(f"{self.name}-models", "tooltip_data"),
            Output(f"{self.name}-models", "style_data_conditional"),
            Input(f"{self.name}-sample", "value"),
            Input(f"{self.name}-property", "value"),
            Input("selected-models-store", "data"),
            Input("element-filter", "data"),
        )(self.view)


def get_app() -> MadbenchApp:
    """
    Get the MADBench app.

    Returns
    -------
    MadbenchApp
        Benchmark layout and callback registration.
    """
    return MadbenchApp(
        name="DFT references",
        description=(
            "Six DFT references against each other and against models, on the "
            "same structures from MAD-2 and six popular datasets."
        ),
    )
