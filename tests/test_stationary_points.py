"""Unit tests for the Landscape17 stationary points metrics and output reading."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ase import Atoms
from ase.io import write
import numpy as np
import pytest

from ml_peg.analysis.landscapes.stationary_points.hessian_metrics import (
    REACTION_MODE,
    SETTLED_FORCE,
    compare_hessians,
    has_reaction_mode,
    hessian_failed,
    internal_basis,
    internal_curvatures,
    is_first_order,
    is_minimum,
    match_modes,
    ratio_agreement,
    reaction_curvature,
    reaction_overlap,
    saddle_agreements,
    soft_mode_error,
    stiffness_vs_dft,
)
from ml_peg.analysis.landscapes.stationary_points.records import (
    CONNECTIVITY,
    LANDSCAPE17_MINIMA,
    LANDSCAPE17_TRANSITION_STATES,
    RELAXATION,
    SAME_STRUCTURE,
    SEARCH,
    check_reference_counts,
    complete_records,
    connectivity_fraction,
    converged_fraction,
    drift_metric,
    drift_summary,
    raised,
    read_by_id,
)

# DFT eigenvalues spanning soft to stiff modes, in eV/Å^2.
REFERENCE_EIGENVALUES = (0.1, 1.0, 10.0)


def _structure(reference: list[float], model: list[float]) -> Atoms:
    """
    Build a structure carrying paired DFT and model eigenvalues.

    Parameters
    ----------
    reference
        DFT eigenvalues, in eV/Å^2.
    model
        The model's eigenvalues on the same modes, in eV/Å^2.

    Returns
    -------
    ase.atoms.Atoms
        A one-atom stand-in; only its info is read.
    """
    atoms = Atoms("H")
    atoms.info["reference_eigenvalues"] = list(reference)
    atoms.info["model_eigenvalues"] = list(model)
    return atoms


@pytest.mark.parametrize("ratio", [2.0, 0.5])
def test_too_sharp_scores_like_too_flat_by_the_same_factor(ratio: float) -> None:
    """
    A barrier top twice too sharp is as wrong as one twice too flat.

    Parameters
    ----------
    ratio
        Model curvature over DFT's: twice and half.
    """
    assert ratio_agreement(ratio) == pytest.approx(0.5)


def test_exact_agreement_scores_one() -> None:
    """A ratio of 1 is full agreement."""
    assert ratio_agreement(1.0) == pytest.approx(1.0)


def test_missing_ratio_stays_missing() -> None:
    """A saddle the model has no barrier at stays out of the summary."""
    assert np.isnan(ratio_agreement(np.nan))


@pytest.mark.parametrize(("factor", "percent"), [(0.9, -10.0), (1.1, 10.0)])
def test_stiffness_is_signed_percent(factor: float, percent: float) -> None:
    """
    A model uniformly 10% softer than DFT reads -10, and 10% stiffer +10.

    Parameters
    ----------
    factor
        The model's eigenvalues over DFT's, on every mode.
    percent
        The stiffness that factor should read as.
    """
    model = [factor * value for value in REFERENCE_EIGENVALUES]
    stiffness = stiffness_vs_dft(_structure(REFERENCE_EIGENVALUES, model))
    assert stiffness == pytest.approx(percent)


def test_stiffness_ignores_the_reaction_mode() -> None:
    """A saddle's negative mode has its own metric, so it does not count here."""
    reference = (-1.0, *REFERENCE_EIGENVALUES)
    model = (-5.0, *REFERENCE_EIGENVALUES)
    assert stiffness_vs_dft(_structure(reference, model)) == pytest.approx(0.0)


def _failed_structure() -> Atoms:
    """
    Build a saddle as the calculation records one whose model Hessian failed.

    Labels and NaN overlaps with no eigenvalues at all, as written by
    ``calc_stationary_points.py``.

    Returns
    -------
    ase.atoms.Atoms
        A one-atom stand-in; only its info is read.
    """
    failed = Atoms("H")
    failed.info.update(
        molecule="ethanol",
        kind="transition_state",
        label="ts0_1_0",
        mode_overlap_median=np.nan,
        reaction_coordinate_overlap=np.nan,
    )
    return failed


def test_a_structure_without_eigenvalues_counts_as_failed() -> None:
    """A failed record is flagged, and one carrying eigenvalues is not."""
    assert hessian_failed(_failed_structure())
    assert not hessian_failed(_structure(REFERENCE_EIGENVALUES, REFERENCE_EIGENVALUES))


def test_a_failure_the_calculation_recorded_wins_over_eigenvalues() -> None:
    """
    A structure recorded as failed counts as failed, whatever it carries.

    Matrices from an earlier run can still be on disk beside a record that says
    this run failed there, and comparing them would score the earlier run.
    """
    atoms = _structure(REFERENCE_EIGENVALUES, REFERENCE_EIGENVALUES)
    atoms.info["failure"] = "RuntimeError"
    assert hessian_failed(atoms)
    atoms.info["failure"] = "none"
    assert not hessian_failed(atoms)


@pytest.mark.parametrize(
    "metric", [stiffness_vs_dft, soft_mode_error, reaction_curvature, reaction_overlap]
)
def test_failed_hessian_gives_nan_not_an_error(
    metric: Callable[[Atoms], float],
) -> None:
    """
    A failed Hessian gives a missing value rather than stopping the analysis.

    Parameters
    ----------
    metric
        One of the per-structure Hessian metrics.
    """
    assert np.isnan(metric(_failed_structure()))


def _saddle(model: tuple[float, ...], reaction: float = -1.0) -> Atoms:
    """
    Build a transition state carrying the model's eigenvalues on the DFT modes.

    Parameters
    ----------
    model
        The model's eigenvalues on the DFT modes, reaction mode first, in eV/Å^2.
    reaction
        DFT's eigenvalue along its reaction mode, in eV/Å^2.

    Returns
    -------
    ase.atoms.Atoms
        A one-atom stand-in; only its info is read.
    """
    atoms = _structure((reaction, *REFERENCE_EIGENVALUES), model)
    atoms.info.update(kind="transition_state", reaction_coordinate_overlap=0.9)
    return atoms


@pytest.mark.parametrize(
    "model",
    [
        pytest.param((-0.5, *REFERENCE_EIGENVALUES), id="one downhill direction"),
        pytest.param((-0.5, -0.005, 1.0, 10.0), id="second a hundredth as steep"),
        pytest.param((-0.4588, -0.00117, 1.0, 10.0), id="second 392 times flatter"),
    ],
)
def test_a_flat_second_downhill_direction_keeps_the_reaction_mode(
    model: tuple[float, ...],
) -> None:
    """
    Downhill along DFT's reaction mode, nowhere else over a hundredth as steep.

    Parameters
    ----------
    model
        The model's eigenvalues on the DFT modes.
    """
    assert has_reaction_mode(_saddle(model))


@pytest.mark.parametrize(
    "model",
    [
        pytest.param((0.5, *REFERENCE_EIGENVALUES), id="uphill along it"),
        pytest.param((-0.5, -0.006, 1.0, 10.0), id="second over a hundredth as steep"),
        pytest.param((-0.01, -2.0, 1.0, 10.0), id="steeply downhill elsewhere"),
    ],
)
def test_downhill_along_the_matched_mode_alone_is_not_the_reaction_mode(
    model: tuple[float, ...],
) -> None:
    """
    A surface curving downhill in several directions has no single reaction mode.

    Parameters
    ----------
    model
        The model's eigenvalues on the DFT modes.
    """
    assert not has_reaction_mode(_saddle(model))


def test_no_reaction_mode_at_a_minimum_a_failed_hessian_or_without_dft_one() -> None:
    """Only a saddle with a DFT reaction mode and a model Hessian can have one."""
    minimum = _saddle((-0.5, *REFERENCE_EIGENVALUES))
    minimum.info["kind"] = "minimum"
    assert not has_reaction_mode(minimum)
    assert not has_reaction_mode(_failed_structure())
    assert not has_reaction_mode(_saddle((-0.5, *REFERENCE_EIGENVALUES), reaction=1.0))


@pytest.mark.parametrize(
    "model",
    [
        (-0.5, *REFERENCE_EIGENVALUES),
        (-0.5, -0.006, 1.0, 10.0),
        (0.5, *REFERENCE_EIGENVALUES),
    ],
)
def test_reaction_metrics_are_taken_where_the_model_has_the_reaction_mode(
    model: tuple[float, ...],
) -> None:
    """
    The overlap and curvature describe exactly the saddles with the reaction mode.

    Parameters
    ----------
    model
        The model's eigenvalues on the DFT modes.
    """
    saddle = _saddle(model)
    expected = has_reaction_mode(saddle)
    assert np.isfinite(reaction_overlap(saddle)) == expected
    assert np.isfinite(reaction_curvature(saddle)) == expected


def test_tied_softest_modes_still_give_a_soft_mode_error() -> None:
    """
    Ties at the bottom must not empty the softest third.

    With the four softest modes tied, the 33rd percentile falls on their value,
    so a strict comparison selects nothing.
    """
    reference = (1.0, 1.0, 1.0, 1.0, 2.0, 3.0)
    model = tuple(value + 0.1 for value in reference)
    assert soft_mode_error(_structure(reference, model)) == pytest.approx(0.1)


def _tetrahedron() -> Atoms:
    """
    Build four atoms at the corners of a tetrahedron, with unequal masses.

    Returns
    -------
    ase.atoms.Atoms
        A non-linear structure with no symmetry-related zero rotations.
    """
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    atoms = Atoms("HCNO", positions=0.8 * corners + [0.1, -0.2, 0.3])
    atoms.info["kind"] = "minimum"
    return atoms


def _random_hessian(size: int) -> np.ndarray:
    """
    Build a random symmetric positive definite matrix.

    Parameters
    ----------
    size
        Matrix dimension.

    Returns
    -------
    numpy.ndarray
        A stand-in Hessian, in eV/Å^2.
    """
    random = np.random.default_rng(1).normal(size=(size, size))
    return random @ random.T + size * np.eye(size)


def _rigid_motions(atoms: Atoms, centre: np.ndarray) -> list[np.ndarray]:
    """
    Build the three translations and three rotations of a structure.

    Parameters
    ----------
    atoms
        The structure.
    centre
        The point the rotations turn about, in Å.

    Returns
    -------
    list[numpy.ndarray]
        Six Cartesian displacements, each flattened to length 3N.
    """
    centred = atoms.get_positions() - centre
    translations = [np.tile(axis, len(atoms)) for axis in np.eye(3)]
    rotations = [np.cross(axis, centred).ravel() for axis in np.eye(3)]
    return translations + rotations


@pytest.mark.parametrize(
    ("curvatures", "first_order"),
    [
        ([-1.0, 0.5, 2.0], True),
        # A second downhill direction a twentieth as steep is not a second
        # reaction, and one exactly at the ratio is still allowed.
        ([-1.0, -0.05, 2.0], True),
        ([-1.0, -0.1, 2.0], True),
        ([-1.0, -0.2, 2.0], False),
        # Too flat to be a reaction mode, down to the floor itself.
        ([-5e-4, 0.5, 2.0], False),
        ([-1e-3, 0.5, 2.0], False),
        ([0.1, 0.5, 2.0], False),
    ],
)
def test_first_order_rule(curvatures: list[float], first_order: bool) -> None:
    """
    A saddle is first order with one clear downhill direction and no second.

    Parameters
    ----------
    curvatures
        Internal curvatures, ascending, in eV/A^2.
    first_order
        The expected verdict.
    """
    assert is_first_order(np.array(curvatures)) is first_order


@pytest.mark.parametrize(
    ("max_force", "curvatures", "held"),
    [
        (1e-3, [0.01, 0.5, 30.0], True),
        (SETTLED_FORCE, [0.01, 0.5, 30.0], True),
        # A direction this flat is noise, not a way down.
        (1e-3, [-REACTION_MODE, 0.5, 30.0], True),
        # A downhill direction: a second-order point, not a minimum.
        (1e-3, [-0.2, 0.5, 30.0], False),
        # Force left over, as on an atom L-BFGS-B holds at a coordinate bound.
        (1.0, [0.01, 0.5, 30.0], False),
        # Flat in every direction, as ml-peg's mock model is everywhere.
        (0.0, [0.0, 0.0, 0.0], False),
        (0.0, [0.0, 0.0, REACTION_MODE], False),
        # The model could not be evaluated there.
        (np.nan, [0.01, 0.5, 30.0], False),
    ],
)
def test_minimum_rule(max_force: float, curvatures: list[float], held: bool) -> None:
    """
    A minimum has no force left, no way down, and curves somewhere.

    Parameters
    ----------
    max_force
        Largest force on any atom, in eV/A.
    curvatures
        Internal curvatures, ascending, in eV/A^2.
    held
        The expected verdict.
    """
    assert is_minimum(max_force, np.array(curvatures)) is held


def test_a_structure_without_curvatures_is_no_minimum() -> None:
    """A Hessian the model could not give means no verdict of a minimum."""
    assert is_minimum(0.0, None) is False


def test_internal_curvatures_leave_out_rigid_body_motion() -> None:
    """A Hessian made only of translation and rotation curves nowhere internally."""
    atoms = _tetrahedron()
    rigid = np.array(_rigid_motions(atoms, np.zeros(3))).T
    curvatures = internal_curvatures(5.0 * rigid @ rigid.T, atoms)
    assert curvatures.shape == (3 * len(atoms) - 6,)
    np.testing.assert_allclose(curvatures, 0.0, atol=1e-10)


def test_internal_curvatures_are_those_of_the_internal_motion() -> None:
    """Curvatures put on internal modes come back, ascending."""
    atoms = _tetrahedron()
    basis = internal_basis(atoms)
    wanted = np.array([-0.2, 0.5, 1.0, 2.0, 3.0, 30.0])
    curvatures = internal_curvatures(basis @ np.diag(wanted[::-1]) @ basis.T, atoms)
    np.testing.assert_allclose(curvatures, wanted, atol=1e-10)


def test_a_hessian_with_a_nan_has_no_curvatures() -> None:
    """The model failing to give a Hessian leaves nothing to judge by."""
    atoms = _tetrahedron()
    hessian = _random_hessian(3 * len(atoms))
    hessian[0, 0] = np.nan
    assert internal_curvatures(hessian, atoms) is None


def test_internal_basis_excludes_rigid_body_motion() -> None:
    """Internal motion: 3N-6 orthonormal directions, none moving the whole molecule."""
    atoms = _tetrahedron()
    basis = internal_basis(atoms)
    assert basis.shape == (12, 6)
    assert np.allclose(basis.T @ basis, np.eye(6))
    for motion in _rigid_motions(atoms, atoms.get_center_of_mass()):
        assert np.allclose(basis.T @ motion, 0.0, atol=1e-10)


def test_match_modes_recovers_shuffled_flipped_modes() -> None:
    """Each reference mode pairs with the model mode pointing its way, sign aside."""
    reference, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(6, 6)))
    order = [2, 0, 1, 5, 3, 4]
    overlap, partner = match_modes(reference, -reference[:, order])
    assert np.allclose(overlap, 1.0)
    assert list(partner) == [order.index(i) for i in range(6)]


def test_compare_hessians_of_identical_hessians() -> None:
    """The same Hessian twice gives full overlap and the same eigenvalues."""
    atoms = _tetrahedron()
    hessian = _random_hessian(12)
    comparison = compare_hessians(hessian, hessian, atoms)
    assert comparison["mode_overlap_median"] == pytest.approx(1.0)
    assert np.allclose(
        comparison["model_eigenvalues"], comparison["reference_eigenvalues"]
    )
    assert np.isnan(comparison["reaction_coordinate_overlap"])
    atoms.info["kind"] = "transition_state"
    comparison = compare_hessians(hessian, hessian, atoms)
    assert comparison["reaction_coordinate_overlap"] == pytest.approx(1.0)


def test_an_already_projected_hessian_compares_as_the_raw_one() -> None:
    """
    Projecting out rigid-body motion before the comparison changes nothing.

    The reference Hessians arrive with translation and rotation already
    projected out. Rotations about any centre span the same motion once
    translations are included, so a Hessian projected about the centroid
    compares exactly as the raw one.
    """
    atoms = _tetrahedron()
    hessian = _random_hessian(12)
    rigid = _rigid_motions(atoms, atoms.get_positions().mean(axis=0))
    rigid_basis, _ = np.linalg.qr(np.array(rigid).T)
    projector = np.eye(12) - rigid_basis @ rigid_basis.T
    raw = compare_hessians(hessian, hessian, atoms)
    projected = compare_hessians(projector @ hessian @ projector, hessian, atoms)
    assert np.allclose(projected["reference_eigenvalues"], raw["reference_eigenvalues"])
    assert projected["mode_overlap_median"] == pytest.approx(1.0)


def test_compare_hessians_feeds_the_stiffness() -> None:
    """A model Hessian 6% softer everywhere reads -6% stiffness."""
    atoms = _tetrahedron()
    hessian = _random_hessian(12)
    atoms.info.update(compare_hessians(hessian, 0.94 * hessian, atoms))
    assert not hessian_failed(atoms)
    assert stiffness_vs_dft(atoms) == pytest.approx(-6.0)


def test_compare_hessians_pairs_eigenvalues_by_mode() -> None:
    """A model that swaps two modes' stiffness is compared mode by mode, not sorted."""
    atoms = _tetrahedron()
    basis = internal_basis(atoms)
    modes, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(6, 6)))
    stiffness = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    swapped = stiffness[[0, 1, 4, 3, 2, 5]]
    reference = basis @ modes @ np.diag(stiffness) @ modes.T @ basis.T
    model = basis @ modes @ np.diag(swapped) @ modes.T @ basis.T
    comparison = compare_hessians(reference, model, atoms)
    assert np.allclose(comparison["reference_eigenvalues"], stiffness)
    assert np.allclose(comparison["model_eigenvalues"], swapped)


def _write_records(path: Path, molecule: str, labels: list[str]) -> None:
    """
    Write one-atom records as the calculation labels them.

    Parameters
    ----------
    path
        File to write.
    molecule
        Molecule key every record carries.
    labels
        One label per record.
    """
    frames = [
        Atoms("H", info={"molecule": molecule, "label": label}) for label in labels
    ]
    write(path, frames)


def test_records_are_read_by_structure_id(tmp_path: Path) -> None:
    """
    Records are keyed by molecule and label, in file order.

    Parameters
    ----------
    tmp_path
        Directory standing in for a model's outputs.
    """
    _write_records(tmp_path / "b_points.extxyz", "b", ["min00"])
    _write_records(tmp_path / "a_points.extxyz", "a", ["min00", "ts0_1_0"])
    records = read_by_id(tmp_path, "*_points.extxyz")
    assert list(records) == ["a_min00", "a_ts0_1_0", "b_min00"]


def test_truncated_file_gives_none_not_an_error(tmp_path: Path) -> None:
    """
    A file cut off mid-record leaves the model's records unread, with a warning.

    Parameters
    ----------
    tmp_path
        Directory standing in for a model's outputs.
    """
    path = tmp_path / "a_points.extxyz"
    _write_records(path, "a", ["min00", "min01"])
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]))
    with pytest.warns(UserWarning, match="Could not read"):
        assert read_by_id(tmp_path, "*_points.extxyz") is None


def test_a_repeated_structure_gives_none_not_an_error(tmp_path: Path) -> None:
    """
    A structure written twice, here across two files, leaves the records unread.

    Parameters
    ----------
    tmp_path
        Directory standing in for a model's outputs.
    """
    _write_records(tmp_path / "a_points.extxyz", "a", ["min00"])
    _write_records(tmp_path / "b_points.extxyz", "a", ["min00"])
    with pytest.warns(UserWarning, match="appears twice"):
        assert read_by_id(tmp_path, "*_points.extxyz") is None


def test_complete_records_follow_the_reference_order() -> None:
    """The model's records come back in the reference's order, not file order."""
    hydrogen, helium = Atoms("H"), Atoms("He")
    found = {"b_min00": hydrogen, "a_min00": helium}
    records = complete_records(found, ["a_min00", "b_min00"], "model")
    assert len(records) == 2
    assert records[0] is helium
    assert records[1] is hydrogen


def test_a_structure_outside_the_reference_voids_the_records() -> None:
    """A record the reference lacks means the reference is short, so nothing scores."""
    found = {"a_min00": Atoms("H"), "a_min01": Atoms("H")}
    with pytest.warns(UserWarning, match="1 not in the reference"):
        assert complete_records(found, ["a_min00"], "model") is None


def test_a_missing_structure_voids_the_records() -> None:
    """One structure absent means no records, so nothing is scored on the rest."""
    found = {"a_min00": Atoms("H")}
    with pytest.warns(UserWarning, match="1 of 2 structures missing"):
        assert complete_records(found, ["a_min00", "a_min01"], "model") is None


def test_a_record_without_a_field_its_metrics_read_voids_the_records() -> None:
    """
    A field missing from a record leaves the model's records missing, not raising.

    Otherwise one model's outputs from an older protocol would stop the analysis
    for every model.
    """
    complete, partial = Atoms("H", info={"drift": 0.1}), Atoms("H")
    found = {"a_min00": complete, "a_min01": partial}
    with pytest.warns(UserWarning, match="a_min01 lacks drift"):
        assert (
            complete_records(found, ["a_min00", "a_min01"], "model", ("drift",)) is None
        )
    assert complete_records({"a_min00": complete}, ["a_min00"], "model", ("drift",))


def test_an_infinite_value_its_metrics_read_voids_the_records(tmp_path: Path) -> None:
    """
    One infinite force component leaves that model's records missing, not raising.

    The shared RMSE raises on an infinite value, which would stop the analysis
    for every model. NaN stays allowed: it is how a failure is recorded.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    points = []
    for label, broken in (("min00", False), ("min01", True)):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms.info.update(molecule="a", label=label, mlip_energy_ev=-1.0)
        forces = np.zeros((2, 3))
        forces[0, 0] = np.inf if broken else np.nan
        atoms.arrays["mlip_forces"] = forces
        points.append(atoms)
    write(tmp_path / "a_points.extxyz", points)
    found = read_by_id(tmp_path, "*_points.extxyz")
    required = ("mlip_energy_ev", "mlip_forces")

    with pytest.warns(UserWarning, match="a_min01 has an infinite mlip_forces"):
        assert (
            complete_records(found, ["a_min00", "a_min01"], "model", required) is None
        )
    assert complete_records(
        {"a_min00": found["a_min00"]}, ["a_min00"], "model", required
    )


def test_a_required_array_counts_as_present() -> None:
    """Forces are stored per atom, as an array rather than in the info."""
    atoms = Atoms("H")
    atoms.arrays["mlip_forces"] = np.zeros((1, 3))
    records = complete_records(
        {"a_min00": atoms}, ["a_min00"], "model", ("mlip_forces",)
    )
    assert records == (atoms,)


def test_raised_names_the_stages_the_model_raised_in() -> None:
    """Only an error in one of the stages asked about counts."""
    records = [
        Atoms("H", info={"error": "none"}),
        Atoms("H", info={"error": CONNECTIVITY}),
    ]
    assert raised(records, (SEARCH, CONNECTIVITY))
    assert not raised(records, (SEARCH,))


def test_unread_records_stay_unread() -> None:
    """Records that could not be read are passed on as missing."""
    assert complete_records(None, ["a_min00"], "model") is None


def test_a_missing_output_directory_voids_the_records(tmp_path: Path) -> None:
    """
    A model that wrote no outputs at all has no records, rather than an error.

    Parameters
    ----------
    tmp_path
        Parent of the absent directory.
    """
    found = read_by_id(tmp_path / "absent", "*_points.extxyz")
    with pytest.warns(UserWarning, match="2 of 2 structures missing"):
        assert complete_records(found, ["a_min00", "a_min01"], "model") is None


def test_a_complete_reference_passes_the_count_check(tmp_path: Path) -> None:
    """
    A reference holding every structure of every molecule passes.

    Parameters
    ----------
    tmp_path
        Directory standing in for the mock's outputs.
    """
    _write_records(tmp_path / "a_points.extxyz", "a", ["min00", "ts0_1_0"])
    _write_records(tmp_path / "b_points.extxyz", "b", ["min00"])
    records = read_by_id(tmp_path, "*_points.extxyz")
    check_reference_counts(records, {"a": 2, "b": 1}, "The points")


@pytest.mark.parametrize(
    ("molecules", "message"),
    [
        ({"a": ["min00", "ts0_1_0"]}, "b has 0 of 1"),
        ({"a": ["min00"], "b": ["min00"]}, "a has 1 of 2"),
        ({"a": ["min00", "min01", "ts0_1_0"], "b": ["min00"]}, "a has 3 of 2"),
        ({"a": ["min00", "ts0_1_0"], "b": ["min00"], "c": ["min00"]}, "c is not"),
    ],
)
def test_a_reference_with_the_wrong_counts_raises(
    tmp_path: Path, molecules: dict[str, list[str]], message: str
) -> None:
    """
    A reference short of a molecule or a structure, or with extra ones, raises.

    Parameters
    ----------
    tmp_path
        Directory standing in for the mock's outputs.
    molecules
        Labels written for each molecule.
    message
        What the error must say.
    """
    for molecule, labels in molecules.items():
        _write_records(tmp_path / f"{molecule}_points.extxyz", molecule, labels)
    records = read_by_id(tmp_path, "*_points.extxyz")
    with pytest.raises(RuntimeError, match=message):
        check_reference_counts(records, {"a": 2, "b": 1}, "The points")


def test_landscape17_counts_add_up() -> None:
    """The six molecules hold 29 minima and 67 transition states."""
    assert sum(LANDSCAPE17_MINIMA.values()) == 29
    assert sum(LANDSCAPE17_TRANSITION_STATES.values()) == 67
    molecules = set(LANDSCAPE17_MINIMA)
    assert len(molecules) == 6
    assert set(LANDSCAPE17_TRANSITION_STATES) == molecules


# The drift metrics' bad threshold, and what a relaxation that failed counts as.
CAP, FAILED = 0.34, 0.5


def _p90(values: np.ndarray) -> float:
    """
    Get the 90th percentile, as the analysis takes it.

    Parameters
    ----------
    values
        Per-structure values.

    Returns
    -------
    float
        The 90th percentile.
    """
    return float(np.percentile(values, 90))


def test_a_failed_relaxation_counts_beyond_the_cap() -> None:
    """A drift past the cap reads as the cap, and a failure as more."""
    drifts = [0.01, 0.6, np.nan]
    assert drift_summary(drifts, np.max, CAP, FAILED) == FAILED
    assert drift_summary(drifts, np.median, CAP, FAILED) == CAP


def test_every_relaxation_failing_gives_the_failure_value() -> None:
    """A model that converges nothing still gets a drift, so still gets a Score."""
    assert drift_summary([np.nan] * 29, np.median, CAP, FAILED) == FAILED


@pytest.mark.parametrize("statistic", [np.median, _p90], ids=["median", "p90"])
def test_failing_a_structure_never_improves_the_drift(
    statistic: Callable[[np.ndarray], float],
) -> None:
    """
    Whichever structure fails, the summary does not go down.

    Parameters
    ----------
    statistic
        The summary the analysis takes.
    """
    rng = np.random.default_rng(0)
    for _ in range(200):
        # Mostly below the cap, so the 90th percentile moves rather than sitting
        # at it, and a few above it, so the cap is exercised too.
        drifts = rng.uniform(0.0, 0.36, size=29)
        before = drift_summary(drifts, statistic, CAP, FAILED)
        for index in range(29):
            failed = drifts.copy()
            failed[index] = np.nan
            assert drift_summary(failed, statistic, CAP, FAILED) >= before


def _reconverged(drift: float, error: str = "none") -> Atoms:
    """
    Build a reconverged structure's record.

    Parameters
    ----------
    drift
        How far it moved, in Å; NaN if the protocol did not reach it.
    error
        The stage the model raised in, "none" if it did not.

    Returns
    -------
    Atoms
        A one-atom stand-in with the record's info.
    """
    return Atoms("H", info={"drift": drift, "error": error})


def test_converged_counts_what_the_protocol_reached() -> None:
    """Every structure counts, one not reached against the model."""
    records = [_reconverged(0.01), _reconverged(np.nan), _reconverged(0.2)]
    assert converged_fraction(records, RELAXATION) == 2 / 3


@pytest.mark.parametrize(
    ("stage", "error", "voided"),
    [
        (RELAXATION, RELAXATION, True),
        (SEARCH, SEARCH, True),
        # A saddle whose descents raised was still reached.
        (SEARCH, CONNECTIVITY, False),
    ],
)
def test_an_error_voids_coverage_and_drift_only_from_its_own_stage(
    stage: str, error: str, voided: bool
) -> None:
    """
    A structure the model raised at is no result, rather than one not reached.

    Parameters
    ----------
    stage
        The stage the metrics depend on.
    error
        The stage the model raised in.
    voided
        Whether the metrics should be NaN.
    """
    records = [_reconverged(0.01), _reconverged(0.05, error=error)]
    fraction = converged_fraction(records, stage)
    drift = drift_metric(records, stage, np.median, CAP, FAILED)
    assert bool(np.isnan(fraction)) is voided
    assert bool(np.isnan(drift)) is voided
    if not voided:
        assert (fraction, drift) == (1.0, pytest.approx(0.03))


def test_drift_metric_counts_a_structure_not_reached_as_failed() -> None:
    """The drift metric is ``drift_summary`` of the records' drifts."""
    records = [_reconverged(0.01), _reconverged(np.nan), _reconverged(0.6)]
    assert drift_metric(records, RELAXATION, np.max, CAP, FAILED) == FAILED
    assert drift_metric(records, RELAXATION, np.median, CAP, FAILED) == CAP


def test_a_failure_value_at_or_below_the_cap_is_refused() -> None:
    """A failure must read as worse than any drift, or failing could pay."""
    with pytest.raises(ValueError, match="above the cap"):
        drift_summary([0.1], np.median, CAP, CAP)


def _saddle_record(
    molecule: str,
    label: str,
    preserved: bool,
    drift: float = 0.0,
    error: str = "none",
) -> Atoms:
    """
    Build a saddle record carrying whether its connection was preserved.

    Parameters
    ----------
    molecule
        The molecule's key.
    label
        The saddle's label.
    preserved
        Whether the model's saddle joins the reference's two minima.
    drift
        How far the saddle moved from the reference's, in Å.
    error
        The stage the model raised in, "none" if it did not.

    Returns
    -------
    Atoms
        A one-atom stand-in with the record's info.
    """
    atoms = Atoms("H")
    atoms.info.update(
        molecule=molecule,
        label=label,
        connectivity_preserved=preserved,
        drift=drift,
        error=error,
    )
    return atoms


def test_an_excluded_saddle_counts_neither_way_in_connectivity() -> None:
    """Only the excluded molecule's saddle drops out, not a namesake elsewhere."""
    records = [
        _saddle_record("azobenzene", "ts0_1_0", True),
        _saddle_record("azobenzene", "ts0_0_0", False),
        _saddle_record("aspirin", "ts0_1_0", True),
    ]
    excluded = frozenset({("azobenzene", "ts0_1_0")})
    assert connectivity_fraction(records, excluded) == 0.5
    assert connectivity_fraction(records, frozenset()) == 2 / 3


def test_a_saddle_that_moved_off_the_reference_preserves_no_connection() -> None:
    """Joining the right minima counts only from a saddle at the reference's."""
    records = [
        _saddle_record("aspirin", "ts0_1_0", True, drift=0.05),
        # mace-mp-0a's on Landscape17 v3: its descents reach 6 and 7, but from
        # a saddle 0.509 Å away, which is another structure.
        _saddle_record("aspirin", "ts6_7_1", True, drift=0.509),
        _saddle_record("aspirin", "ts1_2_0", True, drift=SAME_STRUCTURE),
    ]
    assert connectivity_fraction(records, frozenset()) == 1 / 3


@pytest.mark.parametrize("stage", [SEARCH, CONNECTIVITY])
def test_a_connection_the_model_raised_on_voids_connectivity(stage: str) -> None:
    """
    An error in the search or at its endpoints leaves connectivity unknown.

    Parameters
    ----------
    stage
        Where the model raised.
    """
    records = [
        _saddle_record("aspirin", "ts0_1_0", True),
        _saddle_record("aspirin", "ts1_2_0", False, error=stage),
    ]
    assert np.isnan(connectivity_fraction(records, frozenset()))


def test_an_excluded_saddle_raising_leaves_connectivity_alone() -> None:
    """A saddle that counts neither way cannot void the others either."""
    records = [
        _saddle_record("aspirin", "ts0_1_0", True),
        _saddle_record("azobenzene", "ts0_1_0", False, error=SEARCH),
    ]
    excluded = frozenset({("azobenzene", "ts0_1_0")})
    assert connectivity_fraction(records, excluded) == 1.0


def test_a_saddle_without_the_reaction_mode_counts_as_no_agreement() -> None:
    """Minima drop out, and a saddle the model has no barrier top at scores 0."""
    ratios = [np.nan, 2.0, 0.5, np.nan]
    kinds = ["minimum", "transition_state", "transition_state", "transition_state"]
    assert list(saddle_agreements(ratios, kinds)) == [0.5, 0.5, 0.0]
