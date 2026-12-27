"""Analyse extreme compression and tension equation-of-state benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from ase.io import read
import numpy as np
import plotly.graph_objects as go
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_periodic_table
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "bulk_crystal" / "equation_of_state_extreme" / "outputs"
OUT_PATH = APP_ROOT / "data" / "bulk_crystal" / "equation_of_state_extreme"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

CONFIGURATIONS = ("BCC", "FCC", "SC", "Diamond")
PERIODIC_TABLES = {
    "Compression P MAE (PBE)": "p_mae_pbe_periodic_table",
    "Compression P MAE (r2SCAN)": "p_mae_r2scan_periodic_table",
    "Unphysical Turning Points": "turning_points_periodic_table",
}
PERIODIC_TABLE_FORMATS = {
    "Compression P MAE (PBE)": ".1f",
    "Compression P MAE (r2SCAN)": ".1f",
    "Unphysical Turning Points": ".0f",
}


def compute_curve_metrics(
    v_fracs: np.ndarray,
    p_model: np.ndarray,
    p_ref: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute compression MAE, non-monotonic turning-point count, and tensile error.

    Parameters
    ----------
    v_fracs
        Volume fractions ``V / V0``.
    p_model
        Model hydrostatic pressures in GPa.
    p_ref
        Optional DFT reference pressures in GPa on the same volume grid.

    Returns
    -------
    dict[str, float]
        Per-structure extreme-EOS diagnostic metrics.
    """
    order = np.argsort(v_fracs)
    vf = np.asarray(v_fracs, dtype=float)[order]
    pm = np.asarray(p_model, dtype=float)[order]

    comp_side = vf <= 1.00
    valid_comp = comp_side & np.isfinite(pm)
    if np.sum(valid_comp) >= 2:
        turning_points = int(np.sum(np.diff(pm[valid_comp]) > 0.0))
    else:
        turning_points = 0

    comp_mae = float("nan")
    tensile_p_err = float("nan")
    if p_ref is not None:
        pr = np.asarray(p_ref, dtype=float)[order]
        comp_mask = (vf <= 0.90) & np.isfinite(pm) & np.isfinite(pr)
        if np.any(comp_mask):
            comp_mae = float(np.mean(np.abs(pm[comp_mask] - pr[comp_mask])))

        exp_mask = (vf >= 1.00) & np.isfinite(pm) & np.isfinite(pr)
        if np.any(exp_mask):
            exp_pm = pm[exp_mask]
            exp_pr = pr[exp_mask]
            tensile_p_err = float(abs(np.min(exp_pm) - np.min(exp_pr)))

    return {
        "compression_p_mae_gpa": comp_mae,
        "compression_turning_points": float(turning_points),
        "tensile_limit_p_err_gpa": tensile_p_err,
        "failed": float(not np.all(np.isfinite(pm))),
    }


def load_reference(xc: str = "PBE") -> dict[str, dict[str, np.ndarray]]:
    """
    Load extreme-EOS DFT reference P(V) curves for a given functional.

    Parameters
    ----------
    xc
        Exchange-correlation functional tag (e.g., ``"PBE"`` or ``"R2SCAN"``).

    Returns
    -------
    dict[str, dict[str, np.ndarray]]
        Mapping from structure label to ``v_fracs`` and ``pressures`` arrays.
    """
    path = CALC_PATH / "mock" / "reference.json"
    if not path.exists():
        path = Path(__file__).parent / "reference_data" / "extreme_eos_reference.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf8"))
    xc_data = data.get(xc, {})
    return {
        label: {
            "v_fracs": np.asarray(entry["v_fracs"], dtype=float),
            "pressures": np.asarray(entry["pressures_gpa"], dtype=float),
        }
        for label, entry in xc_data.items()
    }


def load_curves(model_name: str) -> dict[str, dict[str, np.ndarray]] | None:
    """
    Load computed P(V) extreme-EOS curves for a single model.

    Parameters
    ----------
    model_name
        Model identifier matching the output folder name.

    Returns
    -------
    dict[str, dict[str, np.ndarray]] | None
        Mapping from structure label to ``v_fracs`` and ``pressures`` arrays, or
        ``None`` if no output file exists for ``model_name``.
    """
    path = CALC_PATH / model_name / "unaries_extreme.extxyz"
    if not path.exists():
        return None
    grouped: dict[str, list[tuple[float, float]]] = {}
    for atoms in read(path, index=":"):
        label = str(atoms.info["label"])
        grouped.setdefault(label, []).append(
            (
                float(atoms.info["volume_scale"]),
                float(atoms.info.get("mlip_pressure_gpa", np.nan)),
            )
        )
    curves: dict[str, dict[str, np.ndarray]] = {}
    for label, points in grouped.items():
        points.sort(key=lambda pair: pair[0])
        curves[label] = {
            "v_fracs": np.asarray([p[0] for p in points], dtype=float),
            "pressures": np.asarray([p[1] for p in points], dtype=float),
        }
    return curves


def compare_model(
    model_curves: dict[str, dict[str, np.ndarray]] | None,
    ref_pbe: dict[str, dict[str, np.ndarray]],
    ref_r2scan: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, float]] | None:
    """
    Evaluate extreme-EOS metrics across all structures of a model.

    Parameters
    ----------
    model_curves
        Computed P(V) curves for the model, or ``None`` if unavailable.
    ref_pbe
        DFT PBE reference P(V) curves keyed by structure label.
    ref_r2scan
        DFT r2SCAN reference P(V) curves keyed by structure label.

    Returns
    -------
    dict[str, dict[str, float]] | None
        Per-structure extreme-EOS metric values, or ``None`` if ``model_curves`` is
        ``None``.
    """
    if model_curves is None:
        return None
    comparison: dict[str, dict[str, float]] = {}
    labels = sorted(set(model_curves) | set(ref_pbe) | set(ref_r2scan))
    for label in labels:
        curve = model_curves.get(label)
        if curve is None:
            comparison[label] = {
                "Compression P MAE (PBE)": float("nan"),
                "Compression P MAE (r2SCAN)": float("nan"),
                "Unphysical Turning Points": 1.0,
                "Tensile Limit Error (PBE)": float("nan"),
                "Tensile Limit Error (r2SCAN)": float("nan"),
            }
            continue

        vf = curve["v_fracs"]
        pm = curve["pressures"]
        base_m = compute_curve_metrics(vf, pm, p_ref=None)

        pbe_m = (
            compute_curve_metrics(
                vf,
                pm,
                np.interp(vf, ref_pbe[label]["v_fracs"], ref_pbe[label]["pressures"]),
            )
            if label in ref_pbe
            else {}
        )
        r2_m = (
            compute_curve_metrics(
                vf,
                pm,
                np.interp(
                    vf, ref_r2scan[label]["v_fracs"], ref_r2scan[label]["pressures"]
                ),
            )
            if label in ref_r2scan
            else {}
        )
        comparison[label] = {
            "Compression P MAE (PBE)": pbe_m.get("compression_p_mae_gpa", float("nan")),
            "Compression P MAE (r2SCAN)": r2_m.get(
                "compression_p_mae_gpa", float("nan")
            ),
            "Unphysical Turning Points": float(
                base_m["compression_turning_points"] > 0 or base_m["failed"] > 0
            ),
            "Tensile Limit Error (PBE)": pbe_m.get(
                "tensile_limit_p_err_gpa", float("nan")
            ),
            "Tensile Limit Error (r2SCAN)": r2_m.get(
                "tensile_limit_p_err_gpa", float("nan")
            ),
        }
    return comparison


@pytest.fixture
def comparisons() -> dict[str, dict[str, dict[str, float]] | None]:
    """
    Compare all models against PBE and r2SCAN references.

    Returns
    -------
    dict[str, dict[str, dict[str, float]] | None]
        Per-model structure comparisons against both DFT functionals.
    """
    ref_pbe = load_reference("PBE")
    ref_r2 = load_reference("R2SCAN")
    return {
        model: compare_model(load_curves(model), ref_pbe, ref_r2) for model in MODELS
    }


@pytest.fixture
@build_table(
    filename=OUT_PATH / "eos_extreme_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    comparisons: dict[str, dict[str, dict[str, float]] | None],
) -> dict[str, dict[str, float | None]]:
    """
    Aggregate extreme-EOS metrics for all models.

    Parameters
    ----------
    comparisons
        Per-model extreme-EOS structure comparison dictionaries.

    Returns
    -------
    dict[str, dict[str, float | None]]
        Aggregated metric values keyed by metric name and model name.
    """
    table: dict[str, dict[str, float | None]] = {
        name: {} for name in DEFAULT_THRESHOLDS
    }
    for model_name, comp in comparisons.items():
        if comp is None:
            for name in table:
                table[name][model_name] = None
            continue
        for name in (
            "Compression P MAE (PBE)",
            "Compression P MAE (r2SCAN)",
            "Tensile Limit Error (PBE)",
            "Tensile Limit Error (r2SCAN)",
        ):
            vals = [row[name] for row in comp.values() if np.isfinite(row[name])]
            table[name][model_name] = float(np.median(vals)) if vals else None
        tp_vals = [row["Unphysical Turning Points"] for row in comp.values()]
        table["Unphysical Turning Points"][model_name] = (
            100.0 * float(np.mean(tp_vals)) if tp_vals else None
        )
    return table


def _element_values(
    comparison: dict[str, dict[str, float]], measure: str
) -> dict[str, float]:
    """
    Reduce per-structure metric values to per-element summary values.

    Parameters
    ----------
    comparison
        Per-structure metric dictionary for a single model.
    measure
        Name of the metric column to aggregate.

    Returns
    -------
    dict[str, float]
        Aggregated metric values keyed by chemical symbol.
    """
    by_elem: dict[str, list[float]] = {}
    for label, vals in comparison.items():
        elem = label.split("-")[0]
        by_elem.setdefault(elem, []).append(vals[measure])
    out: dict[str, float] = {}
    for elem, scores in by_elem.items():
        finite = [s for s in scores if np.isfinite(s)]
        if measure == "Unphysical Turning Points":
            out[elem] = 100.0 * float(np.mean(scores))
        elif finite:
            out[elem] = float(np.median(finite))
        else:
            out[elem] = float(DEFAULT_THRESHOLDS[measure]["bad"])
    return out


@pytest.fixture
def periodic_tables(
    comparisons: dict[str, dict[str, dict[str, float]] | None],
) -> None:
    """
    Write periodic-table heatmaps for each extreme-EOS metric.

    Parameters
    ----------
    comparisons
        Per-model extreme-EOS structure comparison dictionaries.
    """
    for model_name, comp in comparisons.items():
        if comp is None:
            continue
        hoverdata = {cfg: {} for cfg in CONFIGURATIONS}
        for label, vals in comp.items():
            elem, cfg = label.split("-")
            if cfg in hoverdata:
                flag = "yes" if vals["Unphysical Turning Points"] else "no"
                hoverdata[cfg][elem] = f"Turning point: {flag}"
        for measure, stem in PERIODIC_TABLES.items():
            unit = DEFAULT_THRESHOLDS[measure]["unit"]
            title = f"{measure} ({unit})" if unit else measure
            plot_periodic_table(
                title=f"{title} - {model_name}",
                colorbar_title=title,
                hoverdata=hoverdata,
                filename=str(OUT_PATH / model_name / f"{stem}.json"),
                zmin=DEFAULT_THRESHOLDS[measure]["good"],
                zmax=DEFAULT_THRESHOLDS[measure]["bad"],
                colorscale="Viridis_r",
                value_format=PERIODIC_TABLE_FORMATS[measure],
            )(_element_values)(comp, measure)


@pytest.fixture
def pressure_figures() -> None:
    """Write per-element P(V) plots for the Dash app."""
    ref_pbe = load_reference("PBE")
    ref_r2 = load_reference("R2SCAN")
    for model_name in MODELS:
        curves = load_curves(model_name)
        if curves is None:
            continue
        out_dir = OUT_PATH / model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        elements = sorted({label.split("-")[0] for label in curves})
        for elem in elements:
            fig = go.Figure()
            for cfg in CONFIGURATIONS:
                label = f"{elem}-{cfg}"
                if label in curves:
                    fig.add_scatter(
                        x=curves[label]["v_fracs"],
                        y=curves[label]["pressures"],
                        mode="lines+markers",
                        name=f"{cfg} ({model_name})",
                    )
                if label in ref_pbe:
                    fig.add_scatter(
                        x=ref_pbe[label]["v_fracs"],
                        y=ref_pbe[label]["pressures"],
                        mode="lines",
                        line={"dash": "dot"},
                        name=f"{cfg} (PBE)",
                    )
                if label in ref_r2:
                    fig.add_scatter(
                        x=ref_r2[label]["v_fracs"],
                        y=ref_r2[label]["pressures"],
                        mode="lines",
                        line={"dash": "dash"},
                        name=f"{cfg} (r2SCAN)",
                    )
            fig.update_layout(
                title=f"{elem}: P(V) (0.70-1.30 V0) - {model_name}",
                xaxis_title="V / V0",
                yaxis_title="Hydrostatic Pressure (GPa)",
                height=500,
            )
            fig.write_json(out_dir / f"{elem}_eos_extreme_figure.json")


def test_equation_of_state_extreme(
    metrics: dict[str, dict[str, float | None]],
    periodic_tables: None,
    pressure_figures: None,
) -> None:
    """
    Run extreme compression and tension EOS analysis.

    Parameters
    ----------
    metrics
        Aggregated extreme-EOS metric values for all models.
    periodic_tables
        Per-model periodic-table heatmaps (side effect only).
    pressure_figures
        Per-model and per-element P(V) figures (side effect only).
    """
    if not CALC_PATH.exists():
        pytest.skip(f"Calculation outputs not found: {CALC_PATH}")
    get_struct_info(
        calc_path=CALC_PATH,
        glob_pattern="unaries_extreme.extxyz",
        index="::9",
        info_keys=["label"],
        write_structs=False,
        out_path=OUT_PATH,
    )
