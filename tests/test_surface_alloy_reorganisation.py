"""Tests for the surface alloy reorganisation benchmark."""

from __future__ import annotations

from collections.abc import Iterator
import importlib
import json
from pathlib import Path
from shutil import rmtree
import sys
from types import ModuleType

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
import numpy as np
import pytest

from ml_peg.calcs.surfaces.surface_alloy_reorganisation import reactions as rxn

ANALYSIS_MODULE = (
    "ml_peg.analysis.surfaces.surface_alloy_reorganisation."
    "analyse_surface_alloy_reorganisation"
)

# Two scored reactions and one excluded by the self-dopant symmetry rule
SCORED_A = rxn.Reaction("Ag", "step_lift_in", "Pd", True)
SCORED_B = rxn.Reaction("Cu", "step_lift_in", "Rh", True)
SYMMETRIC = rxn.Reaction("Ag", "terrace_pop_in", "Ag", False)
TEST_REACTIONS = [SCORED_A, SYMMETRIC, SCORED_B]

# Reference energies in eV, per reaction, as (initial, transition, final)
REF_ENERGIES = {
    SCORED_A: (-10.0, -9.5, -10.2),
    SCORED_B: (-20.0, -19.0, -20.5),
    # Identical initial and final states, so a reaction energy of exactly zero
    SYMMETRIC: (-5.0, -4.0, -5.0),
}

# Offsets in eV added to each state's reference energy to build a biased model
BIAS = (0.0, 0.1, 0.2)


def _state_energies(reaction: rxn.Reaction, offsets: tuple[float, float, float]):
    """
    Get a reaction's per-state energies, shifted by per-state offsets.

    Parameters
    ----------
    reaction
        Reaction to get energies for.
    offsets
        Offsets added to the initial, transition and final state energies.

    Returns
    -------
    dict[str, float]
        Energy in eV for each state.
    """
    refs = REF_ENERGIES[reaction]
    return {
        state: ref + offset
        for state, ref, offset in zip(
            ("initial_state", "transition_state", "final_state"),
            refs,
            offsets,
            strict=True,
        )
    }


def _write_outputs(
    model_dir: Path,
    offsets: tuple[float, float, float],
    omit: tuple[rxn.Reaction, str] | None = None,
) -> None:
    """
    Write one model's output structures for every reaction and state.

    Parameters
    ----------
    model_dir
        Directory to write the model's outputs to.
    offsets
        Offsets added to the initial, transition and final reference energies.
    omit
        Optional reaction and state to leave unwritten, simulating a failure.
    """
    if model_dir.exists():
        rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for reaction in TEST_REACTIONS:
        energies = _state_energies(reaction, offsets)
        refs = _state_energies(reaction, (0.0, 0.0, 0.0))
        for state, energy in energies.items():
            if omit == (reaction, state):
                continue
            atoms = Atoms(reaction.host, positions=[[0.0, 0.0, 0.0]])
            atoms.info["ref"] = refs[state]
            atoms.info["system"] = (
                f"{reaction.host}_{reaction.mechanism}_{reaction.element}"
            )
            atoms.calc = SinglePointCalculator(atoms, energy=energy)
            stem = f"{reaction.host}_{reaction.mechanism}_{state}_{reaction.element}"
            write(model_dir / f"{stem}.xyz", atoms, format="extxyz")


def _load_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    omit: tuple[rxn.Reaction, str] | None = None,
) -> ModuleType:
    """
    Import the analysis module with its input and output paths in `tmp_path`.

    The module builds its reaction list, reference data and masks at import, and
    skips at import if the mock outputs are absent, so the real outputs must not
    be relied on.

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.
    monkeypatch
        Pytest monkeypatch fixture.
    omit
        Optional reaction and state to leave out of the mock outputs, making that
        reference value unavailable.

    Returns
    -------
    ModuleType
        Freshly imported analysis module, reading from and writing to `tmp_path`.
    """
    # The analysis module builds its paths and reaction list from these at import
    monkeypatch.setattr("ml_peg.calcs.CALCS_ROOT", tmp_path / "calcs")
    monkeypatch.setattr("ml_peg.app.APP_ROOT", tmp_path / "app")
    monkeypatch.setattr(rxn, "get_reactions", lambda: list(TEST_REACTIONS))

    outputs = (
        tmp_path / "calcs" / "surfaces" / "surface_alloy_reorganisation" / "outputs"
    )
    # Reference data is read from the mock outputs
    _write_outputs(outputs / "mock", (0.0, 0.0, 0.0), omit=omit)
    _write_outputs(outputs / "exact", (0.0, 0.0, 0.0))
    _write_outputs(outputs / "biased", BIAS)

    monkeypatch.delitem(sys.modules, ANALYSIS_MODULE, raising=False)
    module = importlib.import_module(ANALYSIS_MODULE)
    monkeypatch.setattr(module, "MODELS", ["exact", "biased"])
    return module


@pytest.fixture
def analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """
    Provide the analysis module backed by a complete mock dataset.

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.
    monkeypatch
        Pytest monkeypatch fixture.

    Yields
    ------
    ModuleType
        Freshly imported analysis module.
    """
    yield _load_analysis(tmp_path, monkeypatch)
    # Do not leave the module (with tmp_path paths) cached for other tests
    sys.modules.pop(ANALYSIS_MODULE, None)


def test_reaction_counts() -> None:
    """Test the dataset splits into the expected scored and excluded reactions."""
    reactions = rxn.get_reactions()
    systems = rxn.get_systems()

    assert len(reactions) == 96
    assert sum(reaction.energy_evaluated for reaction in reactions) == 72
    assert sum(not reaction.energy_evaluated for reaction in reactions) == 24

    # One structure per state, and fewer than 2 hosts x 5 mechanisms x 10 dopants,
    # so the restricted dopant lists are applied
    assert len(systems) == 3 * len(reactions)
    assert len(set(systems)) == len(systems)
    assert len(reactions) < len(rxn.HOSTS) * len(rxn.MECHANISMS) * len(rxn.ALL_ELEMENTS)


def test_symmetry_exclusion_rule() -> None:
    """Test only reactions with symmetry-equivalent end states are excluded."""
    excluded = [r for r in rxn.get_reactions() if not r.energy_evaluated]

    # Always symmetric, for every dopant
    vacancy = [r for r in excluded if r.mechanism == "vacancy_mediated_diffusion"]
    assert len(vacancy) == 20

    # Symmetric only when the dopant is the host
    self_doped = [r for r in excluded if r.mechanism != "vacancy_mediated_diffusion"]
    assert len(self_doped) == 4
    assert all(r.element == r.host for r in self_doped)
    assert all(r.mechanism in rxn.SELF_DOPANT_SYMMETRIC_MECHANISMS for r in self_doped)

    for host in rxn.HOSTS:
        other = next(el for el in rxn.ALL_ELEMENTS if el != host)
        for mechanism in rxn.SELF_DOPANT_SYMMETRIC_MECHANISMS:
            assert not rxn.is_energy_evaluated(host, mechanism, host)
            assert rxn.is_energy_evaluated(host, mechanism, other)
        # Distinct end states regardless of dopant
        for mechanism in ("diffusion_over_step", "step_lift_in"):
            assert rxn.is_energy_evaluated(host, mechanism, host)


def test_energy_and_ref_fallbacks(analysis) -> None:
    """Test energies fall back to info, and bad values become NaN."""
    assert np.isnan(analysis._get_energy(None))
    assert np.isnan(analysis._get_ref(None, Path("unused.xyz")))

    bare = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    assert np.isnan(analysis._get_energy(bare))
    assert np.isnan(analysis._get_ref(bare, Path("unused.xyz")))

    from_info = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    from_info.info["energy"] = 1.5
    from_info.info["ref"] = -2.0
    assert analysis._get_energy(from_info) == pytest.approx(1.5)
    assert analysis._get_ref(from_info, Path("unused.xyz")) == pytest.approx(-2.0)

    non_finite = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    non_finite.info["energy"] = np.inf
    non_finite.info["ref"] = -np.inf
    assert np.isnan(analysis._get_energy(non_finite))
    assert np.isnan(analysis._get_ref(non_finite, Path("unused.xyz")))

    calculated = Atoms("Cu", positions=[[0.0, 0.0, 0.0]])
    calculated.calc = SinglePointCalculator(calculated, energy=-3.25)
    assert analysis._get_energy(calculated) == pytest.approx(-3.25)


def test_reference_values_and_masks(analysis) -> None:
    """Test references come from the mock outputs and symmetric reactions are cut."""
    assert analysis.ENERGY_REF_COMPLETE
    assert analysis.BARRIER_REF_COMPLETE

    refs = dict(zip(analysis.INFO["system"], analysis.REF_ENERGIES_EV, strict=True))
    barriers = dict(zip(analysis.INFO["system"], analysis.REF_BARRIERS_EV, strict=True))
    assert refs["Ag_step_lift_in_Pd"] == pytest.approx(-0.2)
    assert refs["Cu_step_lift_in_Rh"] == pytest.approx(-0.5)
    assert refs["Ag_terrace_pop_in_Ag"] == pytest.approx(0.0)
    assert barriers["Ag_step_lift_in_Pd"] == pytest.approx(0.5)
    assert barriers["Ag_terrace_pop_in_Ag"] == pytest.approx(1.0)

    # The symmetric reaction is dropped from the energy metric but keeps its barrier
    assert set(analysis.ENERGY_SYSTEMS) == {"Ag_step_lift_in_Pd", "Cu_step_lift_in_Rh"}
    assert set(analysis.BARRIER_SYSTEMS) == set(analysis.INFO["system"])


def test_metrics_for_exact_and_biased_models(analysis) -> None:
    """Test each metric isolates the error it is meant to measure."""
    predictions = analysis.model_energies.__wrapped__()
    energies = analysis.reaction_energies.__wrapped__(predictions)
    barriers = analysis.reaction_barriers.__wrapped__(predictions)

    assert len(energies["ref"]) == 2
    assert len(barriers["ref"]) == 3

    energy_mae = analysis.reaction_energy_errors.__wrapped__(energies)
    barrier_mae = analysis.reaction_barrier_errors.__wrapped__(barriers)
    assert energy_mae["exact"] == pytest.approx(0.0)
    assert barrier_mae["exact"] == pytest.approx(0.0)

    # The bias shifts the final state by 0.2 eV and the transition state by 0.1 eV
    to_kj = analysis.EV_TO_KJ_PER_MOL
    assert to_kj == pytest.approx(96.485, abs=0.01)
    assert energy_mae["biased"] == pytest.approx(0.2 * to_kj)
    assert barrier_mae["biased"] == pytest.approx(0.1 * to_kj)

    metrics = analysis.metrics.__wrapped__(energy_mae, barrier_mae)
    assert set(metrics) == {"MAE_energies", "MAE_barriers"}
    for values in metrics.values():
        assert set(values) == {"exact", "biased"}


def test_model_failures_give_nan(analysis) -> None:
    """Test absent, missing and unreadable model outputs all propagate to NaN."""
    analysis.MODELS.append("never_run")
    (analysis.CALC_PATH / "biased" / "Cu_step_lift_in_final_state_Rh.xyz").unlink()
    corrupt = analysis.CALC_PATH / "biased" / "Ag_step_lift_in_initial_state_Pd.xyz"
    corrupt.write_text("not a valid xyz file\n", encoding="utf8")

    with pytest.warns(UserWarning):
        predictions = analysis.model_energies.__wrapped__()

    # A model that was never run is kept, as NaN, rather than dropped
    assert all(np.isnan(value) for value in predictions["never_run"]["energies"])
    # Failed reactions keep their place in the list
    assert len(predictions["biased"]["energies"]) == len(TEST_REACTIONS)

    energies = analysis.reaction_energies.__wrapped__(predictions)
    barriers = analysis.reaction_barriers.__wrapped__(predictions)
    energy_mae = analysis.reaction_energy_errors.__wrapped__(energies)
    barrier_mae = analysis.reaction_barrier_errors.__wrapped__(barriers)

    # Voided rather than averaged over the reactions that happened to succeed
    assert np.isnan(energy_mae["biased"])
    assert np.isnan(energy_mae["never_run"])
    assert np.isnan(barrier_mae["biased"])
    # One model's failure does not affect another's score
    assert energy_mae["exact"] == pytest.approx(0.0)


def test_missing_reference_voids_only_its_own_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test an absent reference final state NaNs the energy MAE, not the barrier."""
    with pytest.warns(UserWarning, match="Missing reference reaction energies"):
        module = _load_analysis(tmp_path, monkeypatch, omit=(SCORED_A, "final_state"))
    try:
        assert not module.ENERGY_REF_COMPLETE
        assert module.BARRIER_REF_COMPLETE

        predictions = module.model_energies.__wrapped__()
        energies = module.reaction_energies.__wrapped__(predictions)
        barriers = module.reaction_barriers.__wrapped__(predictions)

        errors = module.reaction_energy_errors.__wrapped__(energies)
        assert all(np.isnan(value) for value in errors.values())

        barrier_errors = module.reaction_barrier_errors.__wrapped__(barriers)
        assert barrier_errors["exact"] == pytest.approx(0.0)
        assert barrier_errors["biased"] == pytest.approx(0.1 * module.EV_TO_KJ_PER_MOL)
    finally:
        sys.modules.pop(ANALYSIS_MODULE, None)


def test_app_files_written_for_every_reaction(analysis) -> None:
    """Test the app receives element info and one trajectory per reaction."""
    analysis.app_files.__wrapped__()

    info = json.loads((analysis.OUT_PATH / "info.json").read_text(encoding="utf8"))
    assert info["system"] == analysis.INFO["system"]
    index = analysis.INFO["system"].index("Ag_step_lift_in_Pd")
    assert sorted(info["elements"][index]) == ["Ag", "Pd"]

    # Trajectories are named by reaction identifier, matching the app's template
    for system in analysis.INFO["system"]:
        assert (analysis.OUT_PATH / "mock" / f"{system}.xyz").exists()
