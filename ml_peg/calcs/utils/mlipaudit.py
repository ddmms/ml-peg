"""Adapters for using mlipaudit benchmarks with ml-peg's ASE calculators."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any
from unittest.mock import patch
from warnings import warn
from zipfile import ZipFile

from ase import Atoms
from mlip.simulation import SimulationState
from mlipaudit.benchmark import Benchmark, ModelOutput
from mlipaudit.benchmarks import (
    BondLengthDistributionBenchmark,
    ConformerSelectionBenchmark,
    FoldingStabilityBenchmark,
    InferenceSpeedBenchmark,
    NVEEnergyConservationBenchmark,
    ReactivityBenchmark,
    ReferenceGeometryStabilityBenchmark,
    RingPlanarityBenchmark,
    StabilityBenchmark,
    TautomersBenchmark,
)
from mlipaudit.benchmarks.nudged_elastic_band.nudged_elastic_band import (
    NudgedElasticBandBenchmark,
)
from mlipaudit.benchmarks.nve_energy_conservation import nve_energy_conservation
from mlipaudit.benchmarks.reference_geometry_stability import (
    reference_geometry_stability as rgs,
)
from mlipaudit.io import MODEL_OUTPUT_JSON_FILENAME, MODEL_OUTPUT_ZIP_FILENAME
from mlipaudit.utils import run_simulation
from mlipaudit.utils.simulation import get_simulation_engine


def load_model_output(
    model_outputs_dir: Path, benchmark_class: type[Benchmark]
) -> ModelOutput:
    """
    Load a model output zip written by mlipaudit.

    Replaces ``mlipaudit.io.load_model_output_from_disk``, which cannot rebuild an
    output whose JSON nests a list directly inside a list, as the NVE benchmark's
    per-system energies do. Such an output has no arrays to pull out of the zip's
    npz, so its JSON is the whole output and can be validated on its own.

    Parameters
    ----------
    model_outputs_dir
        Directory holding the benchmark's model output directory.
    benchmark_class
        Benchmark the model output belongs to.

    Returns
    -------
    ModelOutput
        Model output loaded from disk.
    """
    zip_path = model_outputs_dir / benchmark_class.name / MODEL_OUTPUT_ZIP_FILENAME
    with ZipFile(zip_path) as archive:
        raw = archive.read(MODEL_OUTPUT_JSON_FILENAME)

    return benchmark_class.model_output_class.model_validate_json(raw)


def _run_simulation_or_none(*args: Any, **kwargs: Any) -> Any:
    """
    Run an mlipaudit simulation, returning ``None`` if it raises.

    ``run_simulation`` catches failures from the run itself, but builds the engine
    outside its own ``try``, so setup errors still escape it. ``run_model`` treats
    ``None`` as a failed system, so the remaining systems still run.

    Parameters
    ----------
    *args
        Positional arguments for ``run_simulation``.
    **kwargs
        Keyword arguments for ``run_simulation``.

    Returns
    -------
    Any
        Final simulation state, or ``None`` if the simulation raised.
    """
    try:
        return run_simulation(*args, **kwargs)
    except Exception as exc:
        warn(f"Simulation failed: {exc}", stacklevel=2)
        return None


class MlPegAuditBenchmark:
    """
    Mixin wiring up mlipaudit benchmarks for ml-peg's ASE calculators.

    ``skip_if_elements_missing`` is disabled because ml-peg's ASE ``Calculator``
    objects do not expose the set of elements the underlying model supports, so
    the benchmark cannot decide up front whether to skip. Missing element errors
    are instead handled at runtime.
    """

    skip_if_elements_missing = False


class MlPegBondLengthDistributionBenchmark(
    MlPegAuditBenchmark, BondLengthDistributionBenchmark
):
    """``BondLengthDistributionBenchmark`` wired up for ml-peg."""


class MlPegConformerSelectionBenchmark(
    MlPegAuditBenchmark, ConformerSelectionBenchmark
):
    """``ConformerSelectionBenchmark`` wired up for ml-peg."""


class MlPegFoldingStabilityBenchmark(MlPegAuditBenchmark, FoldingStabilityBenchmark):
    """``FoldingStabilityBenchmark`` wired up for ml-peg."""


class MlPegGrambowBarrierHeightsBenchmark(MlPegAuditBenchmark, ReactivityBenchmark):
    """``ReactivityBenchmark`` wired up for ml-peg."""


class MlPegInferenceSpeedBenchmark(MlPegAuditBenchmark, InferenceSpeedBenchmark):
    """
    ``InferenceSpeedBenchmark`` wired up for ml-peg.

    The MD runs are disabled, as ml-peg only reports forward-pass timings and the
    MD runs would otherwise dominate the benchmark's runtime.
    """

    @functools.cached_property
    def _md_backends(self) -> list[str]:
        """
        Get the MD backends to run.

        Returns
        -------
        list[str]
            No backends, so that only the forward pass is timed.
        """
        return []


class MlPegRingPlanarityBenchmark(MlPegAuditBenchmark, RingPlanarityBenchmark):
    """``RingPlanarityBenchmark`` wired up for ml-peg."""


class MlPegTautomersBenchmark(MlPegAuditBenchmark, TautomersBenchmark):
    """``TautomersBenchmark`` wired up for ml-peg."""


class MlPegStabilityBenchmark(MlPegAuditBenchmark, StabilityBenchmark):
    """``StabilityBenchmark`` wired up for ml-peg."""


class MlPegGrambowOrganicsBenchmark(MlPegAuditBenchmark, NudgedElasticBandBenchmark):
    """``NudgedElasticBandBenchmark`` wired up for ml-peg."""


class MlPegNVEEnergyConservationBenchmark(
    MlPegAuditBenchmark, NVEEnergyConservationBenchmark
):
    """
    ``NVEEnergyConservationBenchmark`` wired up for ml-peg.

    ``run_model`` is patched to avoid two upstream bugs: ``skip_unallowed_elements``
    raises for ASE ``Calculator`` objects, and an unguarded ``run_simulation`` lets
    one failing system discard the systems already simulated. It also sets the charge
    and spin that upstream leaves unset, which models trained on molecules require.
    """

    def run_model(self) -> None:
        """Run the benchmark, tolerating per-system simulation failures."""
        # All four systems are neutral singlets, including the counter-ion one
        for atoms in self._systems.values():
            atoms.info.setdefault("charge", 0)
            atoms.info.setdefault("spin", 1)

        with (
            patch.object(
                nve_energy_conservation,
                "skip_unallowed_elements",
                lambda force_field, structure_tuples: [],
            ),
            patch.object(
                nve_energy_conservation,
                "run_simulation",
                _run_simulation_or_none,
            ),
        ):
            super().run_model()


def run_simulation_saving_final_frame(
    atoms: Atoms, force_field: Any, **kwargs: Any
) -> SimulationState | None:
    """
    Run a simulation through mlip, saving the frame it finished on.

    Replaces ``mlipaudit.utils.run_simulation``. mlip copies recorded frames into the
    simulation state only every ``log_interval`` steps, so a minimization that
    converges before the final step never saves its relaxed geometry.

    Parameters
    ----------
    atoms
        Structure to simulate.
    force_field
        Calculator or force field to run the simulation with.
    **kwargs
        Simulation configuration options.

    Returns
    -------
    SimulationState | None
        Final simulation state, or `None` if the simulation failed.
    """
    engine = get_simulation_engine(atoms=atoms, force_field=force_field, **kwargs)

    try:
        engine.run()
        # Record the frame the simulation finished on, then flush the interval.
        engine._update_temporary_state()
        engine._update_state(engine.state.step, 0.0)
    except Exception as exc:
        warn(f"Error running simulation on system {atoms}: {exc}", stacklevel=2)
        return None

    return engine.state


class MlPegReferenceGeometryStabilityBenchmark(
    MlPegAuditBenchmark, ReferenceGeometryStabilityBenchmark
):
    """``ReferenceGeometryStabilityBenchmark`` wired up for ml-peg."""

    def run_model(self) -> None:
        """Minimize each molecule, saving the geometry it converged to."""
        with patch.object(rgs, "run_simulation", run_simulation_saving_final_frame):
            super().run_model()
