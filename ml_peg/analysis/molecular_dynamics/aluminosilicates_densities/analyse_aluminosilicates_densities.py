"""
Analysis script for the aluminosilicates_densities benchmark.

Compares melt-quench glass densities from MD simulations against
experimental values from:
    Taylor, M. & Brown, G.E. (1979), Structure of mineral glasses -- I.
    The feldspar glasses NaAlSi3O8, KAlSi3O8, CaAl2Si2O8.
    Geochim. Cosmochim. Acta, doi:10.1016/0016-7037(79)90047-4

Experimental densities at room temperature (g/cm3):
    Albite    (NaAlSi3O8):  2.382
    Anorthite (CaAl2Si2O8): 2.691
    Sanidine  (KAlSi3O8):   2.366

Note: MD densities are expected to be systematically lower (~5-10%) than
experimental values due to the much faster quench rate in MD simulations
(5 K/ps vs K/min-K/h experimentally). This is a known and documented
artefact of melt-quench MD, common across all MLIP and classical MD studies.

Metrics are reported separately for each composition (albite, anorthite,
sanidine) to highlight composition-dependent model behaviour, e.g. models
that fail specifically for anorthite (Ca-rich, high Al/Si ratio) vs alkali
feldspars (Na/K, low Al/Si ratio).

MAE and MAPE are computed as the mean of per-replica errors (not the error
on the mean density).

Density extraction: the density of each replica is the mean over the 21
snapshots of the 300 K production trajectory (replica{N}_03_hold_cold.extxyz:
one frame per ps for 20 ps, plus the first frame), computed here from the saved
frames. A replica is valid only if its final structure replica{N}_quenched.xyz
exists, is readable and is not marked as failed, and its trajectory has exactly
21 frames; otherwise its density is NaN. A per-composition metric is NaN if any
of its replicas is NaN, and the mean over compositions is NaN if any
composition is NaN.
"""

from __future__ import annotations

from functools import cache
import os
from pathlib import Path
import shutil

from ase.io import read, write
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config, mae
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CALC_PATH = Path(
    os.environ.get(
        "MLPEG_OUT_PATH",
        str(
            CALCS_ROOT / "molecular_dynamics" / "aluminosilicates_densities" / "outputs"
        ),
    )
)

OUT_PATH = APP_ROOT / "data" / "molecular_dynamics" / "aluminosilicates_densities"

INPUT_KEY = (
    "inputs/molecular_dynamics/aluminosilicates_densities/"
    "aluminosilicates_densities.zip"
)

MODELS = get_model_names(current_models)

COMPOSITIONS = ["albite", "anorthite", "sanidine"]
N_REPLICAS = 3

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

# ---------------------------------------------------------------------------
# Experimental reference densities (g/cm3, room temperature)
# Source: Taylor & Brown (1979), GCA doi:10.1016/0016-7037(79)90047-4
# ---------------------------------------------------------------------------
EXP_DENSITY = {
    "albite": 2.382,
    "anorthite": 2.691,
    "sanidine": 2.366,
}
AMU_G = 1.66054e-24  # grams per atomic mass unit
# Production-run snapshots: one every 1 ps for 20 ps, plus the first frame
N_FRAMES = 21


def write_element_info() -> None:
    """
    Write the element information used by the app filters.

    The starting structures are used, as they are part of the repository and
    contain all the elements of the benchmark. This does not depend on any
    calculation output.

    Returns
    -------
    None
        This function does not return a value.
    """
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    data_dir = (
        download_s3_data(key=INPUT_KEY, filename="aluminosilicates_densities.zip")
        / "aluminosilicates_densities"
    )
    get_struct_info(
        calc_path=data_dir.parent,
        model_name=data_dir.name,
        glob_pattern="*_start_seed0.xyz",
        write_info=True,
        write_structs=False,
        out_path=OUT_PATH,
    )


@cache
def get_replica_densities(model_name: str, composition: str) -> tuple[float, ...]:
    """
    Mean density of each replica over the production run, from its trajectory.

    Parameters
    ----------
    model_name
        Name of the MLIP model.
    composition
        Mineral composition ('albite', 'anorthite', 'sanidine').

    Returns
    -------
    tuple[float, ...]
        One mean density per replica (g/cm3), in replica order. NaN for a
        replica that is missing, failed, unreadable or has an incomplete
        production trajectory.
    """
    run_dir = CALC_PATH / model_name / composition
    densities = []
    for replica in range(N_REPLICAS):
        density = float("nan")
        final = run_dir / f"replica{replica}_quenched.xyz"
        traj = run_dir / f"replica{replica}_03_hold_cold.extxyz"
        if final.exists() and traj.exists():
            try:
                if not read(final).info.get("failed", False):
                    frames = read(traj, index=":")
                    if len(frames) == N_FRAMES:
                        density = float(
                            np.mean(
                                [
                                    sum(a.get_masses())
                                    * AMU_G
                                    / (a.get_volume() * 1e-24)
                                    for a in frames
                                ]
                            )
                        )
            except Exception:  # noqa: BLE001
                density = float("nan")
        densities.append(density if np.isfinite(density) else float("nan"))
    return tuple(densities)


def compute_mae(model_name: str, composition: str) -> float:
    """
    MAE between simulated and experimental density for one model/composition.

    Computed as the mean of the absolute errors of the individual replicas.
    Returns NaN if any replica is missing, so incomplete models are not scored
    on the replicas that survived.

    Parameters
    ----------
    model_name
        Name of the MLIP model.
    composition
        Mineral composition ('albite', 'anorthite', 'sanidine').

    Returns
    -------
    float
        MAE in g/cm3, or NaN if any replica is missing.
    """
    values = np.array(get_replica_densities(model_name, composition))
    if np.isnan(values).any():
        return float("nan")
    ref = np.full(len(values), EXP_DENSITY[composition])
    return float(mae(ref, values))


def compute_mape(model_name: str, composition: str) -> float:
    """
    MAPE between simulated and experimental density for one model/composition.

    Computed as the mean of the absolute percentage errors of the individual
    replicas. Returns NaN if any replica is missing.

    Parameters
    ----------
    model_name
        Name of the MLIP model.
    composition
        Mineral composition ('albite', 'anorthite', 'sanidine').

    Returns
    -------
    float
        MAPE in %, or NaN if any replica is missing.
    """
    return compute_mae(model_name, composition) / EXP_DENSITY[composition] * 100


def _mean_over_compositions(
    per_comp: dict[str, dict[str, float]],
    model_name: str,
) -> float:
    """
    Mean of a metric over all compositions.

    Parameters
    ----------
    per_comp : dict[str, dict[str, float]]
        Mapping of composition names to model metric dictionaries.
    model_name : str
        Name or identifier of the target model.

    Returns
    -------
    float
        Mean metric value across all compositions, or NaN if the metric is NaN
        for any composition.
    """
    vals = [per_comp[comp][model_name] for comp in COMPOSITIONS]
    return float("nan") if any(np.isnan(vals)) else float(np.mean(vals))


def copy_all_structures() -> None:
    """
    Wrap and save .xyz structures to the app output folder.

    The folder of each model is emptied first, so no structure from an earlier
    analysis stays in the app data. Unreadable final files and failed runs are
    skipped.

    Returns
    -------
    None
        This function does not return a value.
    """
    for model_name in MODELS:
        shutil.rmtree(OUT_PATH / model_name, ignore_errors=True)
        for comp in COMPOSITIONS:
            for replica in range(N_REPLICAS):
                src = CALC_PATH / model_name / comp / f"replica{replica}_quenched.xyz"
                if not src.exists():
                    continue
                try:
                    atoms = read(str(src))
                except Exception:  # noqa: BLE001
                    continue  # unreadable final file: skip it
                if atoms.info.get("failed", False):
                    continue  # failed runs have no structure to show
                atoms.wrap()
                filename = f"{model_name}_{comp}_replica{replica}_quenched.xyz"
                dst = OUT_PATH / model_name / comp / filename
                dst.parent.mkdir(parents=True, exist_ok=True)
                write(str(dst), atoms)


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_density_parity.json",
    title="Glass density: MD melt-quench vs experimental",
    x_label="Simulated density / g cm\u207b\u00b3",
    y_label="Experimental density / g cm\u207b\u00b3",
    hoverdata={"Composition": COMPOSITIONS},
)
def densities() -> dict[str, list]:
    """
    Collect simulated and experimental densities for the parity plot.

    Returns one value per composition per model (mean over replicas),
    used for display only. Metrics are computed from per-replica values.

    Returns
    -------
    dict[str, list]
        Reference and mean predicted densities.
    """
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    ref = [EXP_DENSITY[comp] for comp in COMPOSITIONS]
    results = {"ref": ref}
    for model_name in MODELS:
        model_densities = []
        for comp in COMPOSITIONS:
            values = get_replica_densities(model_name, comp)
            rho = float(np.mean(values)) if values else float("nan")
            model_densities.append(rho)
        results[model_name] = model_densities
    return results


@pytest.fixture
def density_mae_albite() -> dict[str, float]:
    """
    MAE of simulated vs experimental density for albite (g/cm3).

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to density MAE values.
    """
    return {m: compute_mae(m, "albite") for m in MODELS}


@pytest.fixture
def density_mae_anorthite() -> dict[str, float]:
    """
    MAE of simulated vs experimental density for anorthite (g/cm3).

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to density MAE values.
    """
    return {m: compute_mae(m, "anorthite") for m in MODELS}


@pytest.fixture
def density_mae_sanidine() -> dict[str, float]:
    """
    MAE of simulated vs experimental density for sanidine (g/cm3).

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to density MAE values.
    """
    return {m: compute_mae(m, "sanidine") for m in MODELS}


@pytest.fixture
def density_mae_mean(
    density_mae_albite: dict[str, float],
    density_mae_anorthite: dict[str, float],
    density_mae_sanidine: dict[str, float],
) -> dict[str, float]:
    """
    Mean MAE across all three compositions (g/cm3).

    Parameters
    ----------
    density_mae_albite : dict[str, float]
        Density MAE values for albite per model.
    density_mae_anorthite : dict[str, float]
        Density MAE values for anorthite per model.
    density_mae_sanidine : dict[str, float]
        Density MAE values for sanidine per model.

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to mean MAE values across all compositions.
    """
    per_comp = {
        "albite": density_mae_albite,
        "anorthite": density_mae_anorthite,
        "sanidine": density_mae_sanidine,
    }
    return {m: _mean_over_compositions(per_comp, m) for m in MODELS}


@pytest.fixture
def density_mape_albite() -> dict[str, float]:
    """
    MAPE of simulated vs experimental density for albite (%).

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to density MAPE values.
    """
    return {m: compute_mape(m, "albite") for m in MODELS}


@pytest.fixture
def density_mape_anorthite() -> dict[str, float]:
    """
    MAPE of simulated vs experimental density for anorthite (%).

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to density MAPE values.
    """
    return {m: compute_mape(m, "anorthite") for m in MODELS}


@pytest.fixture
def density_mape_sanidine() -> dict[str, float]:
    """
    MAPE of simulated vs experimental density for sanidine (%).

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to density MAPE values.
    """
    return {m: compute_mape(m, "sanidine") for m in MODELS}


@pytest.fixture
def density_mape_mean(
    density_mape_albite: dict[str, float],
    density_mape_anorthite: dict[str, float],
    density_mape_sanidine: dict[str, float],
) -> dict[str, float]:
    """
    Mean MAPE across all three compositions (%).

    Parameters
    ----------
    density_mape_albite : dict[str, float]
        Density MAPE values for albite per model.
    density_mape_anorthite : dict[str, float]
        Density MAPE values for anorthite per model.
    density_mape_sanidine : dict[str, float]
        Density MAPE values for sanidine per model.

    Returns
    -------
    dict[str, float]
        Dictionary mapping model names to mean MAPE values across all compositions.
    """
    per_comp = {
        "albite": density_mape_albite,
        "anorthite": density_mape_anorthite,
        "sanidine": density_mape_sanidine,
    }
    return {m: _mean_over_compositions(per_comp, m) for m in MODELS}


@pytest.fixture
@build_table(
    filename=OUT_PATH / "aluminosilicates_densities_metrics_table.json",
    thresholds=DEFAULT_THRESHOLDS,
    metric_tooltips=DEFAULT_TOOLTIPS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    density_mae_albite: dict[str, float],
    density_mae_anorthite: dict[str, float],
    density_mae_sanidine: dict[str, float],
    density_mae_mean: dict[str, float],
    density_mape_albite: dict[str, float],
    density_mape_anorthite: dict[str, float],
    density_mape_sanidine: dict[str, float],
    density_mape_mean: dict[str, float],
) -> dict[str, dict]:
    """
    Collect all benchmark metrics for the summary table.

    Parameters
    ----------
    density_mae_albite : dict[str, float]
        Density MAE values for albite.
    density_mae_anorthite : dict[str, float]
        Density MAE values for anorthite.
    density_mae_sanidine : dict[str, float]
        Density MAE values for sanidine.
    density_mae_mean : dict[str, float]
        Mean density MAE values across all compositions.
    density_mape_albite : dict[str, float]
        Density MAPE values for albite.
    density_mape_anorthite : dict[str, float]
        Density MAPE values for anorthite.
    density_mape_sanidine : dict[str, float]
        Density MAPE values for sanidine.
    density_mape_mean : dict[str, float]
        Mean density MAPE values across all compositions.

    Returns
    -------
    dict[str, dict]
        Dictionary containing all benchmark metrics mapped by metric name.
    """
    copy_all_structures()
    return {
        "Density MAE (albite)": density_mae_albite,
        "Density MAE (anorthite)": density_mae_anorthite,
        "Density MAE (sanidine)": density_mae_sanidine,
        "Density MAE (mean)": density_mae_mean,
        "Density MAPE (albite)": density_mape_albite,
        "Density MAPE (anorthite)": density_mape_anorthite,
        "Density MAPE (sanidine)": density_mape_sanidine,
        "Density MAPE (mean)": density_mape_mean,
    }


def test_aluminosilicates_densities_analysis(
    metrics: dict[str, dict],
    densities: dict[str, list],
) -> None:
    """
    Run aluminosilicates density benchmark analysis.

    Parameters
    ----------
    metrics : dict[str, dict]
        Dictionary containing all benchmark summary metrics per model.
    densities : dict[str, list]
        Dictionary containing simulated and experimental density distributions.

    Returns
    -------
    None
        This test function does not return a value.
    """
    write_element_info()
    return
