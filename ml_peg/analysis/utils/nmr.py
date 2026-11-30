"""Shared analysis helpers for the NMR shielding benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.io import read, write
import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import pytest

from ml_peg.calcs.utils.utils import download_s3_data

# Plotly's default trace colours. ml-peg's parity plots leave trace colours unset,
# so Plotly takes them from this list in plotting order (the models, then DFT),
# starting again after the last one. The NMR figures drawn here follow the same
# rule, so each method keeps one colour across the page.
TRACE_COLOURS = pc.qualitative.Plotly


def trace_colour(position: int) -> str:
    """
    Get the colour Plotly gives the trace at a position in plotting order.

    Parameters
    ----------
    position
        Position of the method among those plotted (models first, then DFT).

    Returns
    -------
    str
        Colour, from ``TRACE_COLOURS``, repeating after the last one.
    """
    return TRACE_COLOURS[position % len(TRACE_COLOURS)]


def load_inputs_or_skip(
    filename: str, key: str, folder: str, csv_name: str
) -> tuple[Path, pd.DataFrame]:
    """
    Get a benchmark's input data and experimental table, or skip the module.

    Called at module level, so a download or read failure must skip the analysis
    rather than raise during pytest collection.

    Parameters
    ----------
    filename
        Name of the input zip in the local cache.
    key
        Key of the input zip in the S3 bucket.
    folder
        Folder inside the zip that holds the data.
    csv_name
        Experimental table in that folder.

    Returns
    -------
    tuple[Path, pd.DataFrame]
        Data folder and the experimental table.
    """
    try:
        data_path = download_s3_data(filename=filename, key=key) / folder
        return data_path, pd.read_csv(data_path / csv_name)
    except Exception as exc:
        pytest.skip(
            f"Cannot read input {key} ({folder}/{csv_name}): {exc}",
            allow_module_level=True,
        )


def read_references_or_skip(paths: dict[Any, Path], needed: list) -> dict[Any, Atoms]:
    """
    Read the input structures a benchmark needs, or skip the module.

    The input structures hold the GIPAW-PBE reference and come from the input zip,
    as the experimental table does. Called at module level, so a missing or
    unreadable structure skips the analysis rather than raise during pytest
    collection (see ``load_inputs_or_skip``).

    Parameters
    ----------
    paths
        Input structure file per key, as found in the input zip.
    needed
        Keys of the structures the experimental table uses.

    Returns
    -------
    dict[Any, Atoms]
        Structure per needed key, in the order of ``paths``.
    """
    missing = [key for key in needed if key not in paths]
    if missing:
        pytest.skip(
            f"Input structures missing: {', '.join(map(str, missing))}",
            allow_module_level=True,
        )
    structures = {}
    for key, path in paths.items():
        if key not in needed:
            continue
        try:
            structures[key] = read(path)
        except Exception as exc:
            pytest.skip(
                f"Cannot read input structure {path}: {exc}", allow_module_level=True
            )
    return structures


def read_prediction(path: Path, array: str) -> np.ndarray | None:
    """
    Read one predicted per-atom array from a calculation output file.

    A missing, unreadable (e.g. truncated) or incomplete file gives None, which
    the analyses score as NaN, so one bad file cannot stop the analysis.

    Parameters
    ----------
    path
        Calculation output (extxyz).
    array
        Name of the per-atom array to read.

    Returns
    -------
    np.ndarray | None
        The array, or None if the file is missing or cannot be read.
    """
    if not path.exists():
        return None
    try:
        return np.asarray(read(path).arrays[array], dtype=float)
    except Exception as exc:
        warn(f"Cannot read {array} from {path}: {exc}", stacklevel=2)
        return None


def weighted_fit(
    sigma: np.ndarray, delta: np.ndarray, w: np.ndarray
) -> tuple[float, float, float]:
    """
    Fit delta = a * sigma + b by weighted least squares.

    Parameters
    ----------
    sigma, delta, w
        Shieldings, experimental shifts and weights.

    Returns
    -------
    tuple[float, float, float]
        Slope, intercept and weighted RMS residual.
    """
    a, b = np.polyfit(sigma, delta, 1, w=np.sqrt(w))
    rmse = float(np.sqrt(np.sum(w * (delta - (a * sigma + b)) ** 2) / np.sum(w)))
    return float(a), float(b), rmse


def weighted_mae(sigma: np.ndarray, delta: np.ndarray, w: np.ndarray) -> float:
    """
    Weighted mean absolute residual about the weighted least-squares line.

    Uses the same line as ``weighted_fit``, so RMSE and MAE describe one fit.

    Parameters
    ----------
    sigma, delta, w
        Shieldings, experimental shifts and weights.

    Returns
    -------
    float
        Weighted MAE (ppm).
    """
    a, b, _ = weighted_fit(sigma, delta, w)
    return float(np.sum(w * np.abs(delta - (a * sigma + b))) / np.sum(w))


def label_model_column(table_file: Path) -> None:
    """
    Display "Model" rather than ml-peg's default "MLIP" table header.

    These are not interatomic potentials. Only the column's display name
    changes; its id ("MLIP"), which the app uses as a lookup key, is untouched.

    Parameters
    ----------
    table_file
        Metrics-table JSON written by ``build_table``.
    """
    table = json.loads(table_file.read_text())
    for column in table["columns"]:
        if column["id"] == "MLIP":
            column["name"] = "Model"
    table_file.write_text(json.dumps(table))


def plot_shielding_fit(
    sigma: dict[str, np.ndarray],
    delta: np.ndarray,
    weights: np.ndarray,
    title: str,
    x_label: str,
    hoverdata: dict[str, list],
    slope: float | None = None,
    order: list[str] | None = None,
) -> go.Figure:
    """
    Plot predicted shieldings against experimental shifts with each fitted line.

    The paper-style view of the parity plot (Kellner et al. 2025, Fig. 2): the
    x-axis is the predicted shielding, and each method's least-squares line
    delta = a * sigma + b, the conversion the table's errors are measured
    about, is drawn with its slope and intercept. The errors are the vertical
    scatter about the line, so they equal the table's RMSE and MAE.

    Parameters
    ----------
    sigma
        Method name to predicted shieldings, one per point (methods with
        missing values are skipped).
    delta
        Experimental shifts, one per point.
    weights
        Regression weights, one per point.
    title
        Figure title.
    x_label
        Label of the x-axis.
    hoverdata
        Hover label name to one value per point.
    slope
        Fixed slope, with only the intercept fitted. Default is None, which fits
        both.
    order
        Every method that can appear, in plotting order (all models in the models
        file, then DFT). Each method's colour and text line follow its place here,
        so they do not change when a run analyses only some models and the other
        models' traces are kept from the saved figure (``merge_saved_traces``).
        Default is None, which uses the order of ``sigma``.

    Returns
    -------
    go.Figure
        Scatter of each method with its fitted line and slope/intercept text,
        all three toggled together from the legend.
    """
    customdata = list(zip(*hoverdata.values(), strict=True))
    hovertemplate = "<b>σ: </b>%{x}<br><b>δ expt: </b>%{y}<br>" + "".join(
        f"<b>{key}: </b>%{{customdata[{i}]}}<br>" for i, key in enumerate(hoverdata)
    )
    fig = go.Figure()
    # Colours by position among the methods plotted, as in the parity plots.
    order = list(sigma) if order is None else list(order)
    shown = {
        name: (order.index(name), s)
        for name, s in sigma.items()
        if not np.isnan(s).any()
    }
    # Slope/intercept text sits in the empty lower-left corner (the slope is
    # negative), one line per method, as text traces in the method's legend
    # group so that hiding a method from the legend hides its text too.
    x_all = np.concatenate([s for _, s in shown.values()])
    x_text = x_all.min()
    y_step = 0.065 * (delta.max() - delta.min())
    for name, (position, s) in shown.items():
        colour = trace_colour(position)
        y = delta.min() + y_step * (len(order) - position)
        if slope is None:
            a, b, _ = weighted_fit(s, delta, weights)
        else:
            a = slope
            b = np.average(delta - a * s, weights=weights)
        fig.add_trace(
            go.Scatter(
                x=np.round(s, 3),
                y=delta,
                name=name,
                legendgroup=name,
                mode="markers",
                marker={"color": colour},
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )
        ends = np.array([s.min(), s.max()])
        for trace in (
            go.Scatter(x=ends, y=a * ends + b, mode="lines", line={"color": colour}),
            go.Scatter(
                x=[x_text],
                y=[y],
                mode="text",
                text=[f"<b>{name}</b>: slope {a:.4f}, intercept {b:.2f}"],
                textposition="middle right",
                textfont={"color": colour},
            ),
        ):
            # Named after the method, so that it is kept with the method's points.
            trace.update(
                name=name, legendgroup=name, showlegend=False, hoverinfo="skip"
            )
            fig.add_trace(trace)
    fig.add_annotation(
        text=(
            "Linear regression, δ = slope × σ + intercept"
            if slope is None
            else f"δ = slope × σ + intercept, slope fixed at {slope:g}"
        ),
        x=x_text,
        y=delta.min() + y_step * (len(order) + 1),
        xanchor="left",
        showarrow=False,
    )
    fig.update_layout(
        title={"text": title},
        xaxis={"title": {"text": x_label}},
        yaxis={"title": {"text": "Experimental shift / ppm"}},
    )
    return fig


def write_structures(
    structure_files: dict[str, Path], out_dir: Path, url_prefix: str
) -> dict[str, str]:
    """
    Save light copies of structures for the app's structure viewer.

    Only species, positions and cell are kept, so the files stay small.

    Parameters
    ----------
    structure_files
        Name to the input structure file (e.g. ``.magres``).
    out_dir
        App data directory to write ``<name>.xyz`` files into.
    url_prefix
        URL of ``out_dir`` as served by the app (``/assets/...``).

    Returns
    -------
    dict[str, str]
        Name to the URL of its saved structure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    urls = {}
    for name, path in structure_files.items():
        atoms = read(path)
        bare = Atoms(
            atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=True
        )
        write(out_dir / f"{name}.xyz", bare, format="extxyz")
        urls[name] = f"{url_prefix}/{name}.xyz"
    return urls


# Benchmark-specific calculations, kept here rather than in their analysis modules
# so that they can be unit-tested: the analysis modules download their input data
# when imported, these functions need none.


def principal(tensors: np.ndarray) -> np.ndarray:
    """
    Get principal shieldings of flattened 3 x 3 tensors.

    Parameters
    ----------
    tensors
        Array of shape (n, 9), row-major.

    Returns
    -------
    np.ndarray
        Eigenvalues of the symmetric parts, ascending, shape (n, 3); NaN for
        tensors with missing values (failed predictions).
    """
    t = tensors.reshape(-1, 3, 3)
    values = np.full((len(t), 3), np.nan)
    ok = np.isfinite(t).all(axis=(1, 2))
    values[ok] = np.linalg.eigvalsh((t[ok] + t[ok].transpose(0, 2, 1)) / 2)
    return values


def csa_params(delta: np.ndarray, zz: np.ndarray | None = None) -> dict:
    """
    Get CSA parameters of shift tensors from their principal components.

    Haeberlen ordering takes as dzz the component farthest from diso, which is
    always d11 or d33; dyy is always d22, and dxx is the remaining one.

    Parameters
    ----------
    delta
        Principal shifts, shape (sites, 3), any order.
    zz
        Which component to use as dzz per site, as an index in descending order
        (0 = d11, 2 = d33). Default is each tensor's own Haeberlen choice.

    Returns
    -------
    dict[str, np.ndarray]
        ``iso`` (ppm), ``zeta`` (ppm), ``eta``, ``span`` (ppm), ``skew`` and
        ``zz`` (the dzz index used), one value per site. ``eta`` =
        (dyy - dxx)/zeta, where dxx is the end component that is not dzz; it lies
        in [0, 1] with each tensor's own ordering.
    """
    d = -np.sort(-np.asarray(delta, dtype=float), axis=1)  # d11 >= d22 >= d33
    iso = d.mean(axis=1)
    if zz is None:
        # The farther of d11 and d33 from diso (d11 on an exact tie).
        zz = np.where(d[:, 0] - iso >= iso - d[:, 2], 0, 2)
    rows = np.arange(len(d))
    zeta = d[rows, zz] - iso
    xx = d[rows, 2 - zz]  # the other end component
    span = d[:, 0] - d[:, 2]
    return {
        "iso": iso,
        "zeta": zeta,
        "eta": np.divide(d[:, 1] - xx, zeta, out=np.zeros_like(zeta), where=zeta != 0),
        "span": span,
        "skew": np.divide(
            3 * (d[:, 1] - iso), span, out=np.zeros_like(span), where=span != 0
        ),
        "zz": zz,
    }


def identification(rmse: np.ndarray, correct: int) -> tuple[int, float]:
    """
    Rank of the correct structure and its identification margin.

    Parameters
    ----------
    rmse
        RMSE against experiment for every candidate.
    correct
        Index of the correct candidate.

    Returns
    -------
    tuple[int, float]
        Rank (1 = lowest RMSE) and margin (best wrong candidate's RMSE minus the
        correct structure's; NaN if any candidate failed).
    """
    if np.isnan(rmse).any():
        return np.nan, np.nan
    rank = int(np.flatnonzero(np.argsort(rmse) == correct)[0]) + 1
    wrong = np.delete(rmse, correct)
    return rank, float(wrong.min() - rmse[correct])
