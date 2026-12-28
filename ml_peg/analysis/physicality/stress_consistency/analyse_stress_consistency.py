"""
Analyse stress consistency benchmark.

Write the energy as E(strain), with the deformation gradient F = I + strain
applied to cell and atoms together. Then, exactly and at any (not necessarily
relaxed) configuration:

- dE/d(strain_m) = V sigma_m at zero strain (Voigt components, shear components
  as engineering strains), so central differences of the energy reconstruct the
  stress (stress-energy consistency).
- g_m(strain) = (V sigma F^-1) : S_m, with S_m the unit strain tensor of Voigt
  component m, is dE/d(strain_m) at any strain, so its strain Jacobian is the
  Hessian of E in strain and must be symmetric (strain-strain symmetry).

The F^-1 term vanishes at a relaxed, stress-free configuration, where these
reduce to the identities in the reference-free certification of Hänseroth and
Dreßler. Keeping it makes the identities exact on the strained and rattled
structures used here, so no model-dependent relaxation is needed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import read, write
from ase.stress import voigt_6_to_full_3x3_stress
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_scatter
from ml_peg.analysis.utils.run_log import completed_models
from ml_peg.analysis.utils.utils import load_metrics_config, write_element_info
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.physicality.stress_consistency.calc_stress_consistency import (
    STRAIN_STENCIL,
    STRAIN_STEP,
    STRUCTURES_FILENAME,
    read_structures,
)
from ml_peg.calcs.physicality.stress_consistency.generate_water_boxes import (
    STRUCTURE_NAMES,
)
from ml_peg.calcs.utils.strain import voigt_strain_matrix
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "physicality" / "stress_consistency" / "outputs"
OUT_PATH = APP_ROOT / "data" / "physicality" / "stress_consistency"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, _ = load_metrics_config(METRICS_CONFIG_PATH)

# Smallest responses accepted as the denominators of the relative deviations:
# stress in eV/Å^3 and the strain-strain block in eV. On the strained, rattled
# water boxes, MACE-MP-0b3 gives stress norms of at least 5e-2 eV/Å^3 and block
# norms of at least 1e3 eV, so a response below these floors only comes from a
# degenerate model (for example, constant energy and zero stress, which is
# trivially consistent). Such a response is given `DEGENERATE_DEVIATION`, which
# scores 0, rather than a vanishing deviation.
STRESS_FLOOR = 1e-4
STRAIN_STRAIN_FLOOR = 1e-3
DEGENERATE_DEVIATION = 1.0

# Must match the metric names in metrics.yml and the column names in
# app_stress_consistency.
STRESS_ENERGY = "Stress-energy deviation"
STRAIN_STRAIN = "Strain-strain asymmetry"
METRIC_NAMES = (STRESS_ENERGY, STRAIN_STRAIN)

# Largest difference in Å between a model's unstrained frame and the stored
# structure for the frame to count as the same structure. The calculation copies
# the stored positions, so only outputs of other structures (for example, from
# before the boxes were stored) exceed it.
GEOMETRY_TOLERANCE = 1e-5


@dataclass(frozen=True)
class StressDeviations:
    """Relative deviations from the two stress identities for one structure."""

    stress_energy: float
    strain_strain: float

    def by_metric(self) -> dict[str, float]:
        """
        Get the deviations keyed by metric name.

        Returns
        -------
        dict[str, float]
            Deviations keyed by the names in `METRIC_NAMES`.
        """
        return {STRESS_ENERGY: self.stress_energy, STRAIN_STRAIN: self.strain_strain}


FAILED = StressDeviations(np.nan, np.nan)


def relative_deviation(
    difference: np.ndarray, reference: np.ndarray, floor: float
) -> float:
    """
    Get the norm of a difference relative to the norm of a reference response.

    Parameters
    ----------
    difference
        Deviation from the identity.
    reference
        Response the deviation is measured against.
    floor
        Smallest reference norm accepted. Below it, the response is degenerate.

    Returns
    -------
    float
        Relative deviation, or `DEGENERATE_DEVIATION` if the reference norm is
        below `floor`.
    """
    reference_norm = np.linalg.norm(reference)
    if reference_norm < floor:
        return DEGENERATE_DEVIATION
    return float(np.linalg.norm(difference) / reference_norm)


def is_evaluated(frame: Atoms) -> bool:
    """
    Check that a frame holds a finite energy and all six stress components.

    Parameters
    ----------
    frame
        Frame written by the calculation.

    Returns
    -------
    bool
        Whether energy and stress are present and finite.
    """
    try:
        energy = frame.get_potential_energy()
        stress = frame.get_stress(voigt=True)
    except Exception:
        return False
    return (
        bool(np.isfinite(energy))
        and np.shape(stress) == (6,)
        and bool(np.isfinite(stress).all())
    )


def strain_gradient(frame: Atoms, deformation: np.ndarray) -> np.ndarray:
    """
    Get the energy gradient with respect to the six Voigt strains of a frame.

    Parameters
    ----------
    frame
        Frame with a stress, deformed by `deformation` from the reference cell.
    deformation
        Symmetric deformation gradient of `frame` relative to the reference cell.

    Returns
    -------
    np.ndarray
        Derivative dE/d(strain_m) for the six Voigt components m, in eV.
    """
    stress = voigt_6_to_full_3x3_stress(frame.get_stress(voigt=True))
    gradient = frame.get_volume() * stress @ np.linalg.inv(deformation)
    return np.array(
        [
            np.sum(gradient * voigt_strain_matrix(component, 1.0))
            for component in range(6)
        ]
    )


def compute_deviations(frames: list[Atoms]) -> StressDeviations:
    """
    Get the deviations from the two stress identities for one structure.

    Parameters
    ----------
    frames
        Reference and strained frames written by the calculation.

    Returns
    -------
    StressDeviations
        Relative stress-energy deviation and strain-strain asymmetry. NaN for
        both if any required frame is missing, or lacks a finite energy or stress.
    """
    reference = next((f for f in frames if f.info["step"] == 0), None)
    strained = {(f.info["component"], f.info["step"]): f for f in frames}
    expected = [
        (m, sign * k) for m in range(6) for k in STRAIN_STENCIL for sign in (1, -1)
    ]
    if reference is None or any(key not in strained for key in expected):
        return FAILED
    if not all(
        is_evaluated(frame)
        for frame in [reference, *(strained[key] for key in expected)]
    ):
        return FAILED

    def strain_derivative(
        quantity: Callable[[Atoms, np.ndarray], np.ndarray | float], component: int
    ) -> np.ndarray:
        """
        Differentiate a quantity of the strained frames along one Voigt strain.

        Parameters
        ----------
        quantity
            Quantity of a strained frame, given the frame and its deformation
            gradient relative to the reference cell.
        component
            Voigt strain component to differentiate along.

        Returns
        -------
        np.ndarray
            Central-difference derivative of `quantity` with respect to the
            strain component.
        """

        def value_at(step: int) -> np.ndarray:
            """
            Get the quantity of the frame strained by a multiple of the step.

            Parameters
            ----------
            step
                Signed multiple of `STRAIN_STEP`.

            Returns
            -------
            np.ndarray
                Quantity of the strained frame.
            """
            deformation = np.eye(3) + voigt_strain_matrix(component, step * STRAIN_STEP)
            return np.asarray(quantity(strained[component, step], deformation))

        return (
            sum(
                weight * (value_at(k) - value_at(-k))
                for k, weight in STRAIN_STENCIL.items()
            )
            / STRAIN_STEP
        )

    # Stress-energy consistency: dE/d(strain_m) = V sigma_m
    stress_from_energy = (
        np.array(
            [
                strain_derivative(lambda frame, _: frame.get_potential_energy(), m)
                for m in range(6)
            ]
        )
        / reference.get_volume()
    )
    stress_predicted = voigt_6_to_full_3x3_stress(reference.get_stress(voigt=True))
    stress_reconstructed = voigt_6_to_full_3x3_stress(stress_from_energy)
    stress_energy = relative_deviation(
        stress_predicted - stress_reconstructed, stress_reconstructed, STRESS_FLOOR
    )

    # Strain-strain symmetry: column n is d g / d(strain_n)
    strain_strain_block = np.column_stack(
        [strain_derivative(strain_gradient, n) for n in range(6)]
    )
    strain_strain = relative_deviation(
        strain_strain_block - strain_strain_block.T,
        strain_strain_block,
        STRAIN_STRAIN_FLOOR,
    )

    return StressDeviations(stress_energy=stress_energy, strain_strain=strain_strain)


def matches_structure(frame: Atoms, struct: Atoms) -> bool:
    """
    Check that a frame holds the same atoms, cell and positions as a structure.

    Parameters
    ----------
    frame
        Unstrained frame written by the calculation.
    struct
        Structure the calculation should have evaluated.

    Returns
    -------
    bool
        Whether the frame matches `struct` within `GEOMETRY_TOLERANCE`.
    """
    return (
        np.array_equal(frame.numbers, struct.numbers)
        and np.allclose(frame.cell[:], struct.cell[:], rtol=0, atol=GEOMETRY_TOLERANCE)
        and np.allclose(
            frame.positions, struct.positions, rtol=0, atol=GEOMETRY_TOLERANCE
        )
    )


def get_deviations(
    model_name: str, struct_name: str, struct: Atoms
) -> StressDeviations | None:
    """
    Get the stress identity deviations for one model/structure pair.

    Parameters
    ----------
    model_name
        Name of model to compute deviations for.
    struct_name
        Name of structure to compute deviations for.
    struct
        Stored structure the outputs must be of.

    Returns
    -------
    StressDeviations | None
        Deviations, or None if outputs are missing. NaN deviations if any
        evaluation failed, if the outputs are unreadable or incomplete, or if
        they are of a different structure.
    """
    xyz_path = CALC_PATH / model_name / f"{struct_name}.xyz"
    if not xyz_path.exists():
        return None

    # Unreadable, truncated or incomplete outputs are a failed datum (NaN), so
    # the model is blanked rather than the whole analysis aborting
    try:
        frames = read(xyz_path, index=":")
        frames = frames if isinstance(frames, list) else [frames]
        reference = next((f for f in frames if f.info["step"] == 0), None)
        if reference is not None and not matches_structure(reference, struct):
            warn(
                f"Stress consistency outputs for model {model_name}, structure "
                f"{struct_name} are of a different structure. Please rerun the "
                "calculation.",
                category=RuntimeWarning,
                stacklevel=2,
            )
            return FAILED
        return compute_deviations(frames)
    except Exception as exc:
        warn(
            f"Failed to read stress consistency outputs for model {model_name}, "
            f"structure {struct_name}: {exc}",
            category=RuntimeWarning,
            stacklevel=2,
        )
        return FAILED


@pytest.fixture
def structures() -> dict[str, Atoms]:
    """
    Get the water boxes every calculation evaluates.

    They are read from the copy the calculation writes to its outputs, so the
    analysis downloads nothing.

    Returns
    -------
    dict[str, Atoms]
        Water boxes keyed by name.

    Raises
    ------
    FileNotFoundError
        If no calculation has written the water boxes.
    """
    structures_path = CALC_PATH / STRUCTURES_FILENAME
    if not structures_path.exists():
        raise FileNotFoundError(
            f"Water boxes not found at {structures_path}. Please run the stress "
            "consistency calculation, which writes them."
        )
    return read_structures(structures_path)


@pytest.fixture
def deviations_by_structure(
    structures: dict[str, Atoms],
) -> dict[str, dict[str, StressDeviations]]:
    """
    Get stress identity deviations for every (model, structure) pair.

    Models whose latest calculation failed or was interrupted are left out, so
    they are not scored from the outputs of an earlier run.

    Parameters
    ----------
    structures
        Stored water boxes keyed by name.

    Returns
    -------
    dict[str, dict[str, StressDeviations]]
        Deviations for all structures, for all completed models.
    """
    results: dict[str, dict[str, StressDeviations]] = {}
    for model_name in completed_models(CALC_PATH, MODELS):
        results[model_name] = {}
        for struct_name in STRUCTURE_NAMES:
            deviations = get_deviations(
                model_name, struct_name, structures[struct_name]
            )
            if deviations is not None:
                results[model_name][struct_name] = deviations
    return results


@pytest.fixture
def stress_metrics(
    deviations_by_structure: dict[str, dict[str, StressDeviations]],
) -> dict[str, dict[str, float | None]]:
    """
    Get the mean deviations over all structures, for all models.

    A model must evaluate every structure successfully to be scored: an
    incomplete set or a failed (NaN) structure gives None, which renders as a
    blank table cell rather than a score over a subset.

    Parameters
    ----------
    deviations_by_structure
        Deviations for all structures, for all models.

    Returns
    -------
    dict[str, dict[str, float | None]]
        Mean deviation for each metric name, for all models.
    """
    results: dict[str, dict[str, float | None]] = {name: {} for name in METRIC_NAMES}
    for model_name, per_struct in deviations_by_structure.items():
        for metric_name in METRIC_NAMES:
            values = [
                per_struct[name].by_metric()[metric_name]
                for name in STRUCTURE_NAMES
                if name in per_struct
            ]
            # A model only receives scores if every structure was evaluated
            # successfully, rather than being scored on the structures that survived
            complete = (
                len(values) == len(STRUCTURE_NAMES) and not np.isnan(values).any()
            )
            results[metric_name][model_name] = (
                float(np.mean(values)) if complete else None
            )
    return results


def plot_structure_breakdown(
    model_name: str, per_struct: dict[str, StressDeviations]
) -> None:
    """
    Plot per-structure deviations for one model.

    Parameters
    ----------
    model_name
        Name of model to plot deviations for.
    per_struct
        Deviations for all structures, for this model.
    """
    names = sorted(per_struct)

    @plot_scatter(
        filename=OUT_PATH / f"{model_name}_deviations_by_structure.json",
        title=f"<b>{model_name}</b> stress identity deviations by structure",
        x_label="Structure",
        y_label="Relative deviation",
        show_line=False,
        show_markers=True,
    )
    def plot_deviations() -> dict[str, tuple[list[str], list[float]]]:
        """
        Plot per-structure deviations for this model.

        Returns
        -------
        dict[str, tuple[list[str], list[float]]]
            Structure names and deviations, for each identity.
        """
        return {
            metric_name: (
                names,
                [per_struct[name].by_metric()[metric_name] for name in names],
            )
            for metric_name in METRIC_NAMES
        }

    plot_deviations()


@pytest.fixture
def structure_files(structures: dict[str, Atoms]) -> None:
    """
    Write the structures and their elements for the app.

    They are written from the stored structures every calculation reads, rather
    than from any model's outputs, so the app shows them whatever state the
    calculations are in.

    Parameters
    ----------
    structures
        Stored water boxes keyed by name.
    """
    (OUT_PATH / "structures").mkdir(parents=True, exist_ok=True)
    for struct_name, struct in structures.items():
        write(OUT_PATH / "structures" / f"{struct_name}.xyz", struct)
    write_element_info(
        [sorted(set(struct.get_chemical_symbols())) for struct in structures.values()],
        OUT_PATH,
    )


@pytest.fixture
def structure_breakdown(
    deviations_by_structure: dict[str, dict[str, StressDeviations]],
) -> None:
    """
    Write per-structure deviation plots for all models.

    Parameters
    ----------
    deviations_by_structure
        Deviations for all structures, for all models.
    """
    for model_name, per_struct in deviations_by_structure.items():
        if per_struct:
            plot_structure_breakdown(model_name, per_struct)


@pytest.fixture
@build_table(
    filename=OUT_PATH / "stress_consistency_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
)
def metrics(
    stress_metrics: dict[str, dict[str, float | None]],
) -> dict[str, dict]:
    """
    Get all stress consistency metrics.

    Parameters
    ----------
    stress_metrics
        Mean deviation for each metric name, for all models.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return stress_metrics


def test_stress_consistency(
    metrics: dict[str, dict],
    structure_breakdown: None,
    structure_files: None,
) -> None:
    """
    Run stress consistency analysis.

    Parameters
    ----------
    metrics
        All stress consistency metrics.
    structure_breakdown
        Triggers per-structure deviation plot generation.
    structure_files
        Triggers writing the structures for the app.
    """
    return
