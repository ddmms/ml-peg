"""Downloads for the currently displayed diatomic selection."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from dash import dcc
from dash.exceptions import PreventUpdate

from ml_peg.app.physicality.diatomics.curve_utils import (
    ENERGY,
    FORCE,
    build_gallery,
    load_curves,
)
from ml_peg.app.utils.plot_export import figure_to_bytes


def download_curves(
    curve_dir: Path,
    model_name: str,
    element: str | None,
    quantity: str,
    pair: str | None,
    fmt: str,
) -> dict:
    """
    Export the selected plot or all its samples on their original distance grids.

    Parameters
    ----------
    curve_dir
        Root of the gallery data.
    model_name
        Selected model.
    element
        Selected element, or None for the overview.
    quantity
        Shifted energy or projected force for image exports.
    pair
        Enlarged pair, or None for a whole table.
    fmt
        One of csv, json, png or svg.

    Returns
    -------
    dict
        Dash download payload.
    """
    curves = load_curves(curve_dir, model_name, element, pair)
    stem = f"{model_name}_diatomics_{pair or element or 'homonuclear'}"
    stem = "".join(char if char.isalnum() or char in "-_." else "_" for char in stem)
    if fmt in {"png", "svg"}:
        fig, _ = build_gallery(curves, model_name, element, quantity, pair)
        image = figure_to_bytes(fig, fmt, dpi=300)
        mime = "image/png" if fmt == "png" else "image/svg+xml"
        return dcc.send_bytes(image, f"{stem}_{quantity}.{fmt}", type=mime)

    for curve in curves.values():
        curve["view"] = (
            "homonuclear"
            if curve["element_1"] == curve["element_2"]
            else "heteronuclear"
        )
        for series in (curve, curve.get("pbe")):
            if series and any(
                len(series.get(key, ())) != len(series["distance"])
                for key in ("energy", FORCE)
            ):
                raise PreventUpdate("Incomplete curves. Rerun the diatomics analysis.")

    if fmt == "json":
        views = {curve["view"] for curve in curves.values()}
        data = {
            "model": model_name,
            "view": views.pop() if len(views) == 1 else "mixed",
            "selected_element": element,
            "pairs": list(curves.values()),
        }
        return dcc.send_string(
            json.dumps(data, allow_nan=False), f"{stem}.json", type="application/json"
        )

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "model",
            "view",
            "selected_element",
            "pair",
            "element_1",
            "element_2",
            "distance",
            "energy",
            ENERGY,
            FORCE,
        ]
    )
    for name, curve in curves.items():
        for source, data in ((model_name, curve), ("PBE", curve.get("pbe"))):
            if not data:
                continue
            prefix = (
                source,
                curve["view"],
                element,
                name,
                curve["element_1"],
                curve["element_2"],
            )
            samples = zip(
                data["distance"], data["energy"], data[ENERGY], data[FORCE], strict=True
            )
            writer.writerows((*prefix, *sample) for sample in samples)
    return dcc.send_string(buffer.getvalue(), f"{stem}.csv", type="text/csv")
