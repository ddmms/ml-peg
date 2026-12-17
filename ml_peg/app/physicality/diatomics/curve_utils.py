"""Diatomic data and plots shared by the explorer and its downloads."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from dash.exceptions import PreventUpdate
from matplotlib.figure import Figure
import numpy as np
import plotly.graph_objects as go

from ml_peg.analysis.utils.periodic_table import PERIODIC_TABLE_COLS as COLS
from ml_peg.analysis.utils.periodic_table import PERIODIC_TABLE_POSITIONS
from ml_peg.analysis.utils.periodic_table import PERIODIC_TABLE_ROWS as ROWS
from ml_peg.app.utils.plot_export import bytes_to_data_uri, figure_to_bytes

ENERGY = "shifted_energy"
FORCE = "force_parallel"
LABELS = {ENERGY: "Energy relative to 6 Å (eV)", FORCE: "Projected force (eV/Å)"}
LIMITS = {ENERGY: (-20, 20), FORCE: (-10, 30)}
BLUE, ORANGE = "#1f77b4", "#e36c09"


def selected_curve_files(
    curve_dir: Path, model_name: str, element: str | None
) -> list[Path]:
    """
    Find the model files for one view without reading their contents.

    Parameters
    ----------
    curve_dir
        Root of the gallery data.
    model_name
        Model subdirectory.
    element
        Selected element, or None for homonuclear pairs.

    Returns
    -------
    list[Path]
        Selected pair files sorted by name.
    """
    paths = []
    for path in (curve_dir / model_name).glob("*-*.json"):
        first, second = path.stem.split("-", 1)
        if element in (first, second) or (element is None and first == second):
            paths.append(path)
    return sorted(paths)


def load_curves(
    curve_dir: Path, model_name: str, element: str | None, pair: str | None = None
) -> dict[str, dict]:
    """
    Load model and matching PBE curves, retaining each source's native grid.

    Parameters
    ----------
    curve_dir
        Root of the gallery data.
    model_name
        Model subdirectory.
    element
        Selected element, or None for the overview.
    pair
        Restrict the view to this pair when enlarged.

    Returns
    -------
    dict[str, dict]
        Per-pair model samples with optional nested PBE samples.
    """
    curves = {}
    reference = None
    for path in selected_curve_files(curve_dir, model_name, element):
        if pair and path.stem != pair:
            continue
        try:
            # Failed calculator samples are NaN in the generated files.
            curve = json.loads(path.read_text(), parse_constant=lambda _: None)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        first, second = path.stem.split("-", 1)
        curve.update(pair=path.stem, element_1=first, element_2=second)
        if first == second:
            if reference is None:
                try:
                    reference = json.loads((curve_dir / "pbe.json").read_text())
                except (FileNotFoundError, json.JSONDecodeError) as exc:
                    raise PreventUpdate(
                        "Rerun the diatomics analysis to generate pbe.json."
                    ) from exc
            if path.stem in reference:
                curve["pbe"] = reference[path.stem]

        for series in (curve, curve.get("pbe")):
            if not series:
                continue
            distances = series["distance"]
            energies = series["energy"]
            zero = (
                energies[-1]
                if distances and len(energies) == len(distances) and distances[-1] == 6
                else None
            )
            series[ENERGY] = [
                value - zero if value is not None and zero is not None else None
                for value in energies
            ]
        curves[path.stem] = curve
    if not curves:
        raise PreventUpdate(f"No curve data for {model_name} in this view.")
    return curves


def _series(curve: dict, quantity: str):
    """
    Yield drawable model and PBE lines, never a reference by itself.

    Parameters
    ----------
    curve
        Model data for one pair, optionally including PBE.
    quantity
        Shifted energy or projected force.

    Yields
    ------
    tuple
        Series label, distances, values and colour.
    """
    for label, data, color in (
        ("Model", curve, BLUE),
        ("PBE", curve.get("pbe"), ORANGE),
    ):
        if not data:
            return
        if quantity not in data:
            raise PreventUpdate(f"Rerun the diatomics analysis for {label} forces.")
        distances = np.asarray(data["distance"], dtype=float)
        values = np.asarray(data[quantity], dtype=float)
        if distances.ndim != 1 or distances.shape != values.shape:
            return
        finite = np.isfinite(distances) & np.isfinite(values)
        if not (finite[:-1] & finite[1:]).any():
            return
        yield label, distances, values, color


def _detail_limits(lines: list, quantity: str) -> tuple[float, float]:
    """
    Fit both force curves, including the short-range repulsive wall.

    Parameters
    ----------
    lines
        Drawable model and reference series.
    quantity
        Shifted energy or projected force.

    Returns
    -------
    tuple[float, float]
        Shared y limits for the interactive plot and image exports.
    """
    if quantity == ENERGY:
        return LIMITS[ENERGY]
    forces = np.concatenate(
        [
            values[np.isfinite(distances) & np.isfinite(values)]
            for _, distances, values, _ in lines
        ]
    )
    low, high = forces.min(), forces.max()
    pad = 0.05 * (high - low or abs(low) or 1)
    return low - pad, high + pad


def build_gallery(
    curves: dict[str, dict],
    model_name: str,
    element: str | None,
    quantity: str,
    pair: str | None = None,
) -> tuple[Figure, list]:
    """
    Draw a periodic table or a single pair for image export.

    Parameters
    ----------
    curves
        Selected model and PBE data.
    model_name
        Model shown in the title.
    element
        Selected element, or None for the overview.
    quantity
        Shifted energy or projected force.
    pair
        Enlarged pair, if selected.

    Returns
    -------
    tuple[Figure, list]
        Figure and matching click targets in periodic-table order.
    """
    fig = Figure(figsize=(10, 5) if pair else (30, 15))
    cells = [[None] * COLS for _ in range(ROWS)]
    legend_ax = None
    for name, curve in curves.items():
        first, second = curve["element_1"], curve["element_2"]
        other = second if element == first else first
        lines = list(_series(curve, quantity))
        if not lines or other not in PERIODIC_TABLE_POSITIONS:
            continue
        row, col = PERIODIC_TABLE_POSITIONS[other]
        cells[row][col] = name
        if pair:
            ax = fig.add_subplot()
            ax.set(
                xlabel="Distance (Å)",
                ylabel=LABELS[quantity],
                title=f"{name} · {model_name}",
            )
        else:
            # Each subplot and its title occupy one clickable grid cell.
            ax = fig.add_axes(
                [(col + 0.21) / COLS, 1 - (row + 0.83) / ROWS, 0.72 / COLS, 0.60 / ROWS]
            )
            ax.set_title(other, fontsize=20, fontweight="bold", pad=3)
            ax.set_xticks([0, 2, 4, 6])
            ax.set_yticks([LIMITS[quantity][0], 0, LIMITS[quantity][1]])
            ax.tick_params(length=2, pad=2, labelsize=9)
            if first == second == element:
                ax.spines[:].set(edgecolor="crimson", linewidth=2)
        for label, distances, values, color in lines:
            ax.plot(
                distances,
                values,
                "--" if label == "PBE" else "-",
                color=color,
                linewidth=2,
                label=label,
            )
        ax.axhline(0, color="grey", linewidth=0.5, zorder=0)
        ax.set(
            xlim=(0, 6),
            ylim=_detail_limits(lines, quantity) if pair else LIMITS[quantity],
        )
        if legend_ax is None or len(lines) == 2:
            legend_ax = ax
    if legend_ax is None:
        raise PreventUpdate(f"No drawable {LABELS[quantity].lower()} curves.")
    if pair:
        legend_ax.legend()
    else:
        title = f"Diatomics with {element}" if element else "Homonuclear diatomics"
        fig.suptitle(
            f"{title} · {model_name}", x=0.40, y=0.96, fontsize=27, fontweight="bold"
        )
        fig.legend(
            *legend_ax.get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=(0.40, 0.91),
            ncols=2,
            fontsize=20,
            frameon=False,
            title=f"{LABELS[quantity]} vs distance (Å)",
            title_fontsize=19,
        )
    return fig, cells


def _preview_png(curve_dir: Path, model_name: str, element: str | None, quantity: str):
    """
    Reuse a preview until its model or reference files change.

    Parameters
    ----------
    curve_dir
        Root of the gallery data.
    model_name
        Selected model.
    element
        Selected element, or None for the overview.
    quantity
        Shifted energy or projected force.

    Returns
    -------
    tuple
        PNG bytes and the corresponding pair names.
    """
    files = selected_curve_files(curve_dir, model_name, element)
    version = []
    for path in [*files, curve_dir / "pbe.json"]:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        version.append((path.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return _cached_preview_png(curve_dir, model_name, element, quantity, tuple(version))


@lru_cache(maxsize=16)
def _cached_preview_png(
    curve_dir: Path, model_name: str, element: str | None, quantity: str, version: tuple
):
    """
    Cache only the rendered bytes and click targets, never Matplotlib figures.

    Parameters
    ----------
    curve_dir
        Root of the gallery data.
    model_name
        Selected model.
    element
        Selected element, or None for the overview.
    quantity
        Shifted energy or projected force.
    version
        File metadata for cache invalidation.

    Returns
    -------
    tuple
        PNG bytes and pair names.
    """
    curves = load_curves(curve_dir, model_name, element)
    fig, cells = build_gallery(curves, model_name, element, quantity)
    return figure_to_bytes(fig, "png", dpi=200), cells


def curve_figure(
    curve_dir: Path,
    model_name: str,
    element: str | None,
    quantity: str,
    pair: str | None,
) -> go.Figure:
    """
    Show a clickable gallery or an interactive comparison for one pair.

    Parameters
    ----------
    curve_dir
        Root of the gallery data.
    model_name
        Selected model.
    element
        Selected element, or None for the overview.
    quantity
        Shifted energy or projected force.
    pair
        Pair to enlarge, or None for the gallery.

    Returns
    -------
    go.Figure
        Plotly figure for the current selection.
    """
    fig = go.Figure()
    if pair:
        curve = load_curves(curve_dir, model_name, element, pair)[pair]
        lines = list(_series(curve, quantity))
        for label, distances, values, color in lines:
            fig.add_scatter(
                x=distances,
                y=values,
                mode="lines",
                name=model_name if label == "Model" else label,
                line={
                    "color": color,
                    "width": 3,
                    "dash": "dash" if label == "PBE" else "solid",
                },
                hovertemplate="%{x:.3f} Å · %{y:.3f}<extra>%{fullData.name}</extra>",
            )
        if not fig.data:
            raise PreventUpdate(
                f"No drawable {LABELS[quantity].lower()} curve for {pair}."
            )
        fig.update_layout(
            title=pair,
            template="plotly_white",
            xaxis_title="Distance (Å)",
            yaxis_title=LABELS[quantity],
            xaxis_range=[0, 6],
            yaxis_range=_detail_limits(lines, quantity),
            legend_orientation="h",
            margin={"t": 60, "b": 40, "l": 65, "r": 25},
        )
        return fig

    png, cells = _preview_png(curve_dir, model_name, element, quantity)
    # A transparent heatmap keeps the click targets aligned through zoom and resize.
    fig.add_heatmap(
        z=[[1 if name else None for name in row] for row in reversed(cells)],
        customdata=cells[::-1],
        opacity=0,
        showscale=False,
        hoverongaps=False,
        hovertemplate="Enlarge %{customdata}<extra></extra>",
    )
    fig.add_layout_image(
        source=bytes_to_data_uri(png, "image/png"),
        xref="x",
        yref="y",
        x=-0.5,
        y=ROWS - 0.5,
        sizex=COLS,
        sizey=ROWS,
        sizing="stretch",
        layer="below",
    )
    fig.update_layout(
        xaxis={"visible": False, "range": [-0.5, COLS - 0.5], "constrain": "domain"},
        yaxis={
            "visible": False,
            "range": [-0.5, ROWS - 0.5],
            "scaleanchor": "x",
            "scaleratio": COLS / (2 * ROWS),
        },
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        dragmode="pan",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
