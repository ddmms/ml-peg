"""Central controls backed by the existing category and benchmark weight stores."""

from __future__ import annotations

from dash.dash_table import DataTable
from dash.html import Button, Details, Div, Label, Span, Summary

from ml_peg.app.utils.build_components import build_weight_input
from ml_peg.app.utils.register_callbacks import register_weight_callbacks
from ml_peg.app.utils.utils import (
    RESERVED_TABLE_COLUMNS,
    default_weight_store_data,
)


def _weight_row(
    table: DataTable, column: str, theory_labels: list[str] | None = None
) -> Div:
    """
    Build a labelled input connected to its existing table store.

    Parameters
    ----------
    table
        Summary table owning the weight store.
    column
        Weighted column identifier.
    theory_labels
        Reference levels to display beside the benchmark name.

    Returns
    -------
    Div
        Label and numeric weight input.
    """
    prefix = f"global-{table.id}-{column}"
    defaults = default_weight_store_data(table)
    control = build_weight_input(f"{prefix}-input", defaults.get(column, 1.0))
    control.style.update(width="76px", flexShrink="0")
    label = [column.removesuffix(" Score")]
    if theory_labels:
        label.append(
            Span(
                f" References: {', '.join(theory_labels)}",
                className="mlpeg-benchmark-references",
            )
        )
    return Div(
        [
            Label(label, htmlFor=f"{prefix}-input"),
            control,
        ],
        className="mlpeg-global-weight-row",
    )


def build_global_weights(summary_table: DataTable, category_views: dict) -> Details:
    """
    Build the central category and benchmark weight editor.

    Parameters
    ----------
    summary_table
        Overall table whose weights determine category contributions.
    category_views
        Category metadata containing each benchmark summary table.

    Returns
    -------
    Details
        Collapsible controls sharing stores with the existing table inputs.
    """
    reset_id = "global-category-weights-reset"
    categories = []
    summary_columns = {col["id"] for col in summary_table.columns}
    for title, view in sorted(category_views.items()):
        column = f"{title} Score"
        if column not in summary_columns:
            continue
        table = view["summary_table"]
        benchmark_reset = f"global-{table.id}-reset"
        columns = [
            col["id"]
            for col in table.columns
            if col["id"] not in RESERVED_TABLE_COLUMNS
        ]
        levels_by_column = {
            f"{test['name']} Score": test["metric_metadata"]["theory_labels"]
            for test in view["tests"]
        }
        benchmarks = [
            _weight_row(table, col, levels_by_column.get(col)) for col in columns
        ]
        register_weight_callbacks(
            table.id,
            columns,
            [f"global-{table.id}-{col}" for col in columns],
            default_weight_store_data(table),
            benchmark_reset,
        )
        categories.append(
            Details(
                [
                    Summary(_weight_row(summary_table, column)),
                    Div(
                        [
                            *benchmarks,
                            Button(
                                "Reset benchmarks",
                                id=benchmark_reset,
                                n_clicks=0,
                                className="mlpeg-scoring-reset",
                            ),
                        ],
                        className="mlpeg-global-weight-benchmarks",
                    ),
                ],
                className="mlpeg-global-weight-category",
            )
        )
    columns = [
        f"{title} Score"
        for title in sorted(category_views)
        if f"{title} Score" in summary_columns
    ]
    register_weight_callbacks(
        summary_table.id,
        columns,
        [f"global-{summary_table.id}-{col}" for col in columns],
        default_weight_store_data(summary_table),
        reset_id,
    )
    return Details(
        [
            Summary("Category and benchmark weights"),
            Div(
                [
                    Div(
                        [
                            Div(
                                "Category weights set each category’s share of the "
                                "overall score. Benchmark weights set each benchmark’s "
                                "share of its category score. References are shown "
                                "for context. Press Enter or click away to save.",
                                className="mlpeg-global-weights-hint",
                            ),
                            Button(
                                "Reset category weights",
                                id=reset_id,
                                n_clicks=0,
                                className="mlpeg-scoring-reset",
                            ),
                        ],
                        className="mlpeg-global-weights-header",
                    ),
                    Div(categories, className="mlpeg-global-weights-categories"),
                ],
                className="mlpeg-global-weights-body",
            ),
        ],
        id="global-weights",
        className="mlpeg-global-weights",
    )
