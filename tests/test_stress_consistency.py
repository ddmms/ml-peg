"""Tests for the stress consistency benchmark calculation and analysis."""

from __future__ import annotations

from collections.abc import Iterator
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.neighborlist import neighbor_list
from ase.stress import full_3x3_to_voigt_6_stress
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ml_peg.calcs.physicality.stress_consistency import (
    calc_stress_consistency as calc_module,
)
from ml_peg.calcs.physicality.stress_consistency.calc_stress_consistency import (
    evaluate,
    strained_structures,
)
from ml_peg.calcs.physicality.stress_consistency.generate_water_boxes import (
    N_WATER_BOXES,
    STRUCTURE_NAMES,
    WATER_BOXES_PATH,
    prepared,
    water_boxes,
)
from ml_peg.calcs.utils.run_log import end_run, start_run
from ml_peg.models.mock import MockErrorCalculator

ANALYSIS_MODULE = (
    "ml_peg.analysis.physicality.stress_consistency.analyse_stress_consistency"
)

# Exact consistency is limited only by finite-difference truncation.
CONSISTENT_TOLERANCE = 1e-4


class GaussianPairCalculator(Calculator):
    """
    Exactly conservative oracle: a sum of Gaussian pair terms.

    The pair energy, repulsion * exp(-(r / repulsion_width)^2) minus
    attraction * exp(-(r / attraction_width)^2), is infinitely differentiable, so
    finite differences of any order are limited only by truncation and round-off.
    (A Lennard-Jones potential with a polynomial switching function has
    discontinuous curvature where the switch starts, which spoils second
    derivatives for crystals with a neighbour shell there.) At the cutoff the
    pair energy is below 1e-8 eV.
    """

    implemented_properties = ["energy", "forces", "stress"]
    repulsion = 10.0
    repulsion_width = 1.5
    attraction = 2.0
    attraction_width = 2.0
    cutoff = 9.0

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
        **kwargs,
    ) -> None:
        """
        Calculate energy, forces and stress.

        Parameters
        ----------
        atoms
            Atoms object to calculate properties for.
        properties
            List of properties to calculate.
        system_changes
            List of system changes to consider for calculation.
        **kwargs
            Any additional keyword arguments.
        """
        super().calculate(atoms, properties, system_changes, **kwargs)
        atoms = self.atoms
        assert atoms is not None
        first, second, distances, vectors = neighbor_list("ijdD", atoms, self.cutoff)
        repulsive = self.repulsion * np.exp(-((distances / self.repulsion_width) ** 2))
        attractive = self.attraction * np.exp(
            -((distances / self.attraction_width) ** 2)
        )
        # Each pair appears twice, as (i, j) and (j, i)
        energy = 0.5 * np.sum(repulsive - attractive)
        pair_derivative = (
            -2 * distances / self.repulsion_width**2 * repulsive
            + 2 * distances / self.attraction_width**2 * attractive
        )
        # vectors point from atom i to atom j, so a positive derivative pulls i
        # towards j
        pair_forces = (pair_derivative / distances)[:, None] * vectors
        forces = np.zeros((len(atoms), 3))
        np.add.at(forces, first, pair_forces)
        np.add.at(forces, second, -pair_forces)
        forces *= 0.5
        stress = 0.5 * np.einsum(
            "p,pa,pb->ab", pair_derivative / distances, vectors, vectors
        )
        self.results["energy"] = energy
        self.results["forces"] = forces
        self.results["stress"] = full_3x3_to_voigt_6_stress(stress / atoms.get_volume())


def exact_pair_potential() -> GaussianPairCalculator:
    """
    Get the exactly conservative oracle calculator.

    Returns
    -------
    GaussianPairCalculator
        Smooth pair-potential calculator with energy, forces and stress.
    """
    return GaussianPairCalculator()


class ModifiedStressCalculator(Calculator):
    """
    Oracle energy and forces with a stress that is not its strain derivative.

    The stress is the true stress times `scale`, plus `asymmetric_coupling` times
    the yz element of the cell matrix added to the xx stress only. A scaled
    stress is still the strain derivative of a (scaled) energy, so its
    strain-strain block stays symmetric while the stress-energy identity fails.
    The coupling makes d(sigma_xx)/d(strain_yz) non-zero while
    d(sigma_yz)/d(strain_xx) is unchanged, so the strain-strain block becomes
    asymmetric.
    """

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, scale: float = 1.0, asymmetric_coupling: float = 0.0) -> None:
        """
        Initialise calculator.

        Parameters
        ----------
        scale
            Factor multiplying the true stress.
        asymmetric_coupling
            Coefficient, in eV/Å^4, of the cell yz element in the xx stress.
        """
        super().__init__()
        self.scale = scale
        self.asymmetric_coupling = asymmetric_coupling
        self.oracle = exact_pair_potential()

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
        **kwargs,
    ) -> None:
        """
        Calculate energy, forces and modified stress.

        Parameters
        ----------
        atoms
            Atoms object to calculate properties for.
        properties
            List of properties to calculate.
        system_changes
            List of system changes to consider for calculation.
        **kwargs
            Any additional keyword arguments.
        """
        super().calculate(atoms, properties, system_changes, **kwargs)
        atoms = self.atoms
        assert atoms is not None
        self.oracle.calculate(atoms, ["energy", "forces", "stress"], all_changes)
        stress = self.scale * self.oracle.results["stress"].copy()
        stress[0] += self.asymmetric_coupling * atoms.cell[1, 2]
        self.results["energy"] = self.oracle.results["energy"]
        self.results["forces"] = self.oracle.results["forces"]
        self.results["stress"] = stress


class NoStressCalculator(Calculator):
    """Oracle energy and forces, without a stress, like a molecular model."""

    implemented_properties = ["energy", "forces"]

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
        **kwargs,
    ) -> None:
        """
        Calculate energy and forces.

        Parameters
        ----------
        atoms
            Atoms object to calculate properties for.
        properties
            List of properties to calculate.
        system_changes
            List of system changes to consider for calculation.
        **kwargs
            Any additional keyword arguments.
        """
        super().calculate(atoms, properties, system_changes, **kwargs)
        oracle = exact_pair_potential()
        oracle.calculate(self.atoms, ["energy", "forces"], all_changes)
        self.results["energy"] = oracle.results["energy"]
        self.results["forces"] = oracle.results["forces"]


TOY_MODELS = {
    "mock": exact_pair_potential,
    "scaled_stress": lambda: ModifiedStressCalculator(scale=1.1),
    "asymmetric_stress": lambda: ModifiedStressCalculator(asymmetric_coupling=1.0),
    "no_stress": NoStressCalculator,
}


def calc_outputs_path(tmp_path: Path) -> Path:
    """
    Get the calculation outputs directory used by the analysis module.

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.

    Returns
    -------
    Path
        Outputs directory, matching the analysis module's `CALC_PATH` once
        `ml_peg.calcs.CALCS_ROOT` is patched to `tmp_path / "calcs"`.
    """
    return tmp_path / "calcs" / "physicality" / "stress_consistency" / "outputs"


@pytest.fixture(scope="module", autouse=True)
def stored_boxes(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, Atoms]]:
    """
    Stand in for the S3 download of the water boxes with a local file.

    The boxes are packed locally, so may differ from the stored ones across
    packmol versions, which no test depends on.

    Parameters
    ----------
    tmp_path_factory
        Pytest temporary path factory.

    Yields
    ------
    dict[str, Atoms]
        Water boxes keyed by name, as the calculation loads them.
    """
    root = tmp_path_factory.mktemp("stored_boxes")
    (root / WATER_BOXES_PATH).parent.mkdir()
    write(root / WATER_BOXES_PATH, water_boxes())
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(calc_module, "download_s3_data", lambda key, filename: root)
        yield calc_module.load_structures()


@pytest.fixture(scope="module")
def outputs_root(
    tmp_path_factory: pytest.TempPathFactory, stored_boxes: dict[str, Atoms]
) -> Path:
    """
    Run the benchmark calculation once for every toy model.

    Parameters
    ----------
    tmp_path_factory
        Pytest temporary path factory.
    stored_boxes
        Water boxes the calculation evaluates.

    Returns
    -------
    Path
        Root directory standing in for `tmp_path` in `calc_outputs_path`.
    """
    root = tmp_path_factory.mktemp("stress_consistency")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(calc_module, "OUT_PATH", calc_outputs_path(root))
        for model_name, make_calculator in TOY_MODELS.items():
            calculator = make_calculator()
            model = SimpleNamespace(get_calculator=lambda precision, c=calculator: c)
            if model_name == "no_stress":
                with pytest.warns(RuntimeWarning):
                    calc_module.test_stress_consistency((model_name, model))
            else:
                calc_module.test_stress_consistency((model_name, model))
    return root


@pytest.fixture
def analysis_module(
    outputs_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ModuleType]:
    """
    Import the analysis module reading the toy model outputs.

    Parameters
    ----------
    outputs_root
        Root of the calculation outputs of the toy models.
    tmp_path
        Temporary directory provided by pytest, for app data.
    monkeypatch
        Pytest monkeypatch fixture.

    Yields
    ------
    ModuleType
        Freshly imported analysis module.
    """
    monkeypatch.setattr("ml_peg.calcs.CALCS_ROOT", outputs_root / "calcs")
    monkeypatch.setattr("ml_peg.app.APP_ROOT", tmp_path / "app")
    monkeypatch.delitem(sys.modules, ANALYSIS_MODULE, raising=False)
    module = importlib.import_module(ANALYSIS_MODULE)
    monkeypatch.setattr(module, "MODELS", list(TOY_MODELS))
    yield module
    sys.modules.pop(ANALYSIS_MODULE, None)


def test_prepared_is_deterministic_and_generic():
    """Test preparation is seeded and leaves no cell angle at 90 degrees."""
    crystal = bulk("C", "diamond", a=3.567, cubic=True)
    first = prepared(crystal, seed=1)
    second = prepared(crystal, seed=1)
    assert np.allclose(first.positions, second.positions)
    assert np.allclose(first.cell[:], second.cell[:])
    assert not np.any(np.isclose(first.cell.angles(), 90.0))


def test_stored_water_boxes_are_named_and_triclinic(stored_boxes):
    """Test the stored boxes are the six prepared boxes of 81 atoms."""
    assert sorted(stored_boxes) == [f"water_box_{i}" for i in range(N_WATER_BOXES)]
    for name, struct in stored_boxes.items():
        assert len(struct) == 81, name
        assert not np.any(np.isclose(struct.cell.angles(), 90.0)), name


def test_structures_are_periodic_with_stress(stored_boxes):
    """Test every structure is periodic and carries a sizeable stress."""
    for name, struct in stored_boxes.items():
        assert struct.pbc.all(), name
        struct = struct.copy()
        struct.calc = exact_pair_potential()
        assert np.abs(struct.get_stress()).max() > 1e-4, name


def test_strained_structures_cover_every_finite_difference(stored_boxes):
    """Test four distinct strained frames per Voigt component."""
    frames = strained_structures(stored_boxes["water_box_0"])
    keys = {(f.info["component"], f.info["step"]) for f in frames}
    assert len(frames) == 24
    assert len(keys) == len(frames)
    assert 0 not in {step for _, step in keys}


def test_evaluate_failure_stores_nan(stored_boxes):
    """Test a failed evaluation warns and stores NaN energy and stress."""
    struct = stored_boxes["water_box_0"].copy()
    with pytest.warns(RuntimeWarning):
        result = evaluate(MockErrorCalculator(), struct, "mock_error", "water_box_0")
    assert np.isnan(result.info["energy"])
    assert np.isnan(result.info["stress"]).all()
    assert result.calc is None


def test_stress_roundtrips_through_output_file(outputs_root):
    """Test the written stress is read back, up to the rounding of positions."""
    frames = read(
        calc_outputs_path(outputs_root) / "mock" / "water_box_0.xyz", index=":"
    )
    calculator = exact_pair_potential()
    for frame in frames[:3]:
        expected = calculator.get_stress(frame)
        assert np.allclose(frame.get_stress(), expected, rtol=1e-6, atol=1e-10)


def test_consistent_model_has_vanishing_deviations(analysis_module, stored_boxes):
    """Test an exactly conservative model passes both identities."""
    for struct_name in stored_boxes:
        deviations = analysis_module.get_deviations(
            "mock", struct_name, stored_boxes[struct_name]
        )
        assert deviations is not None
        for metric_name, value in deviations.by_metric().items():
            assert value < CONSISTENT_TOLERANCE, (struct_name, metric_name)


def test_scaled_stress_fails_only_stress_energy(analysis_module, stored_boxes):
    """Test a 10% scaled stress breaks stress-energy but keeps strain symmetry."""
    for struct_name in stored_boxes:
        deviations = analysis_module.get_deviations(
            "scaled_stress", struct_name, stored_boxes[struct_name]
        )
        assert deviations.stress_energy == pytest.approx(0.1, rel=1e-3)
        assert deviations.strain_strain < CONSISTENT_TOLERANCE


def test_asymmetric_stress_breaks_strain_strain_symmetry(analysis_module, stored_boxes):
    """Test a non-integrable stress coupling gives an asymmetric strain block."""
    for struct_name in stored_boxes:
        deviations = analysis_module.get_deviations(
            "asymmetric_stress", struct_name, stored_boxes[struct_name]
        )
        assert deviations.strain_strain > 1e-3


def test_model_without_stress_is_not_scored(analysis_module, stored_boxes):
    """Test a model without stress gives NaN deviations and no score."""
    deviations = analysis_module.get_deviations(
        "no_stress", "water_box_0", stored_boxes["water_box_0"]
    )
    assert np.isnan(deviations.stress_energy)
    per_structure = analysis_module.deviations_by_structure.__wrapped__(stored_boxes)
    scores = analysis_module.stress_metrics.__wrapped__(per_structure)
    for metric in scores.values():
        assert metric["no_stress"] is None
        assert metric["mock"] < CONSISTENT_TOLERANCE


def test_missing_model_gives_no_scores(analysis_module, monkeypatch, stored_boxes):
    """Test a model with no outputs is given None for every metric."""
    monkeypatch.setattr(analysis_module, "MODELS", ["mock", "missing_model"])
    per_structure = analysis_module.deviations_by_structure.__wrapped__(stored_boxes)
    scores = analysis_module.stress_metrics.__wrapped__(per_structure)
    for metric in scores.values():
        assert metric.get("missing_model") is None


def test_unreadable_file_gives_nan(analysis_module, outputs_root, stored_boxes):
    """Test an unreadable output file gives a failed (NaN) datum, not an error."""
    bad_path = calc_outputs_path(outputs_root) / "mock" / "truncated.xyz"
    bad_path.write_text("3\nnot a valid extxyz comment line\nH 0.0\n")
    try:
        with pytest.warns(RuntimeWarning):
            deviations = analysis_module.get_deviations(
                "mock", "truncated", stored_boxes["water_box_0"]
            )
    finally:
        bad_path.unlink()
    assert np.isnan(deviations.stress_energy)


def test_analysis_writes_table(analysis_module, tmp_path, stored_boxes):
    """Test the full analysis writes the metrics table and per-model plots."""
    per_structure = analysis_module.deviations_by_structure.__wrapped__(stored_boxes)
    scores = analysis_module.stress_metrics.__wrapped__(per_structure)
    analysis_module.metrics.__wrapped__(scores)
    analysis_module.structure_breakdown.__wrapped__(per_structure)
    data_path = tmp_path / "app" / "data" / "physicality" / "stress_consistency"
    assert (data_path / "stress_consistency_metrics_table.json").exists()
    assert (data_path / "mock_deviations_by_structure.json").exists()


def test_water_boxes_hold_intact_molecules(stored_boxes):
    """Test every water box splits into 27 whole H2O molecules at bond length."""
    for name, struct in stored_boxes.items():
        first, second = neighbor_list("ij", struct, 1.45)
        bonds = coo_matrix(
            (np.ones(len(first)), (first, second)), shape=(len(struct),) * 2
        )
        n_components, labels = connected_components(bonds, directed=False)
        assert n_components == 27, name
        for label in range(n_components):
            assert struct[labels == label].get_chemical_formula() == "H2O", name


def copy_model_outputs(
    outputs_root: Path, source: str, target: str, modify=None
) -> Path:
    """
    Copy a toy model's outputs under a new model name, optionally modifying frames.

    Parameters
    ----------
    outputs_root
        Root of the calculation outputs of the toy models.
    source
        Model whose outputs are copied.
    target
        Model name to copy the outputs to.
    modify
        Function applied to the frames of each structure before writing. Default
        is `None`, copying them unchanged.

    Returns
    -------
    Path
        Calculation output directory holding the copy.
    """
    calc_path = calc_outputs_path(outputs_root)
    (calc_path / target).mkdir(exist_ok=True)
    for struct_name in STRUCTURE_NAMES:
        frames = read(calc_path / source / f"{struct_name}.xyz", index=":")
        if modify is not None:
            frames = modify(struct_name, frames)
        write(calc_path / target / f"{struct_name}.xyz", frames)
    return calc_path


@pytest.mark.parametrize("final_status", ["failed", None])
def test_failed_or_interrupted_rerun_is_not_scored(
    analysis_module, outputs_root, monkeypatch, final_status, stored_boxes
):
    """Test a rerun that failed or was interrupted hides the earlier outputs."""
    model_name = f"rerun_{final_status or 'interrupted'}"
    calc_path = copy_model_outputs(outputs_root, "mock", model_name)
    run = start_run(calc_path, model_name)
    if final_status is not None:
        end_run(*run, final_status)
    monkeypatch.setattr(analysis_module, "MODELS", ["mock", model_name])

    per_structure = analysis_module.deviations_by_structure.__wrapped__(stored_boxes)
    scores = analysis_module.stress_metrics.__wrapped__(per_structure)

    assert model_name not in per_structure
    for metric in scores.values():
        assert metric.get(model_name) is None
        assert metric["mock"] < CONSISTENT_TOLERANCE


def test_single_nan_stress_component_blanks_both_metrics(
    analysis_module, outputs_root, monkeypatch, stored_boxes
):
    """Test one non-finite stress component leaves the model unscored."""

    def poison_one_frame(struct_name: str, frames: list[Atoms]) -> list[Atoms]:
        if struct_name == "water_box_0":
            frame = next(f for f in frames if f.info["step"] != 0)
            stress = frame.get_stress(voigt=True).copy()
            stress[3] = np.nan
            frame.calc = SinglePointCalculator(
                frame, energy=frame.get_potential_energy(), stress=stress
            )
        return frames

    copy_model_outputs(outputs_root, "mock", "nan_stress", poison_one_frame)
    monkeypatch.setattr(analysis_module, "MODELS", ["mock", "nan_stress"])

    deviations = analysis_module.get_deviations(
        "nan_stress", "water_box_0", stored_boxes["water_box_0"]
    )
    assert np.isnan(deviations.stress_energy)
    assert np.isnan(deviations.strain_strain)

    per_structure = analysis_module.deviations_by_structure.__wrapped__(stored_boxes)
    scores = analysis_module.stress_metrics.__wrapped__(per_structure)
    for metric in scores.values():
        assert metric["nan_stress"] is None


def test_constant_energy_zero_stress_model_scores_zero(analysis_module, outputs_root):
    """Test a trivially consistent constant model is penalised, not given 0."""
    frames = read(
        calc_outputs_path(outputs_root) / "mock" / "water_box_0.xyz", index=":"
    )
    for frame in frames:
        frame.calc = SinglePointCalculator(frame, energy=-1.0, stress=np.zeros(6))

    deviations = analysis_module.compute_deviations(frames)

    assert deviations.stress_energy == analysis_module.DEGENERATE_DEVIATION
    assert deviations.strain_strain == analysis_module.DEGENERATE_DEVIATION
    thresholds = analysis_module.DEFAULT_THRESHOLDS
    for metric_name, value in deviations.by_metric().items():
        assert value >= thresholds[metric_name]["bad"]


def test_outputs_of_different_structure_are_not_scored(
    analysis_module, outputs_root, monkeypatch, stored_boxes
):
    """Test outputs of another box geometry, as from another packmol, are blanked."""

    def shift_atom(struct_name: str, frames: list[Atoms]) -> list[Atoms]:
        if struct_name == "water_box_0":
            for frame in frames:
                frame.positions[0] += 0.1
        return frames

    copy_model_outputs(outputs_root, "mock", "other_box", shift_atom)
    monkeypatch.setattr(analysis_module, "MODELS", ["mock", "other_box"])

    with pytest.warns(RuntimeWarning, match="different structure"):
        deviations = analysis_module.get_deviations(
            "other_box", "water_box_0", stored_boxes["water_box_0"]
        )
    assert np.isnan(deviations.stress_energy)
    assert np.isnan(deviations.strain_strain)

    with pytest.warns(RuntimeWarning, match="different structure"):
        per_structure = analysis_module.deviations_by_structure.__wrapped__(
            stored_boxes
        )
    scores = analysis_module.stress_metrics.__wrapped__(per_structure)
    for metric in scores.values():
        assert metric["other_box"] is None
        assert metric["mock"] < CONSISTENT_TOLERANCE


def test_analysis_reads_water_boxes_without_downloading(
    analysis_module, monkeypatch, stored_boxes
):
    """Test the analysis takes the boxes from the calculation outputs."""

    def fail_download(key: str, filename: str) -> Path:
        raise AssertionError("The analysis must not download the water boxes")

    monkeypatch.setattr(calc_module, "download_s3_data", fail_download)
    structures = analysis_module.structures.__wrapped__()
    assert list(structures) == list(stored_boxes)
    for name, struct in stored_boxes.items():
        assert analysis_module.matches_structure(structures[name], struct)


def test_analysis_without_saved_water_boxes_asks_for_calculation(
    analysis_module, monkeypatch, tmp_path
):
    """Test missing boxes give an error naming the calculation to run."""
    monkeypatch.setattr(analysis_module, "CALC_PATH", tmp_path / "no_outputs")
    with pytest.raises(FileNotFoundError, match="run the stress consistency"):
        analysis_module.structures.__wrapped__()


def test_structure_files_are_written_from_stored_boxes(
    analysis_module, tmp_path, stored_boxes
):
    """Test the app structures and elements come from the stored boxes."""
    analysis_module.structure_files.__wrapped__(stored_boxes)

    data_path = tmp_path / "app" / "data" / "physicality" / "stress_consistency"
    for name, struct in stored_boxes.items():
        written = read(data_path / "structures" / f"{name}.xyz")
        assert np.allclose(written.positions, struct.positions)
        assert np.allclose(written.cell[:], struct.cell[:])
    info = json.loads((data_path / "info.json").read_text())
    assert info["elements"] == [["H", "O"]] * N_WATER_BOXES


@pytest.mark.parametrize(
    ("shift", "matches"), [(5e-6, True), (5e-5, False), (0.1, False)]
)
def test_geometry_check_uses_absolute_tolerance(
    analysis_module, stored_boxes, shift, matches
):
    """Test a position shift above the absolute tolerance is rejected anywhere."""
    struct = stored_boxes["water_box_0"]
    frame = struct.copy()
    # The atom furthest from the origin, where a relative tolerance would be loosest
    furthest = int(np.argmax(np.abs(frame.positions).max(axis=1)))
    frame.positions[furthest] += shift
    assert analysis_module.matches_structure(frame, struct) is matches
