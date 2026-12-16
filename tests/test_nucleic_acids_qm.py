"""Tests for the nucleic-acid QM benchmark calculation and analysis."""

from __future__ import annotations

from collections.abc import Iterator
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from ase import Atoms, units
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write
import numpy as np
import pytest
import yaml

from ml_peg.calcs.biomolecules.nucleic_acids_qm import (
    calc_nucleic_acids_qm as calc_module,
)
from ml_peg.models.mock import MockCalculator, MockErrorCalculator

ANALYSIS_MODULE = (
    "ml_peg.analysis.biomolecules.nucleic_acids_qm.analyse_nucleic_acids_qm"
)
METRICS_YML = (
    Path(calc_module.__file__).parents[3]
    / "analysis"
    / "biomolecules"
    / "nucleic_acids_qm"
    / "metrics.yml"
)

EV_TO_KCAL = units.mol / units.kcal

# Coefficients (eV) of ToyCalculator
SIZE_COEFF = 0.001
SHIFT_COEFF = 0.01

# Toy points, kcal/mol references. Interaction points: fragments (ASE molecule name,
# charge), the complex being all of them side by side. Relative points: the
# conformer is the zero conformer of its group shifted along x by `shift` (Angstrom).
INTERACTION_POINTS = {
    "base_stacking": {
        "BS_1": ([("H2O", 0), ("NH3", 0)], -3.0),
    },
    "base_pairing": {
        "BP_1": ([("H2O", 0), ("H2O", 0)], -5.0),
    },
    "phosphate_pi": {
        "PP_1": ([("OH", -1), ("CH4", 0)], -1.0),
        "PP_2": ([("OH", -1), ("NH3", 0)], -2.0),
    },
    "base_phosphate": {
        "BPh_1": ([("H2O", 0), ("OH", -1)], -10.0),
        # Some base-phosphate complexes have three fragments
        "BPh_2": ([("H2O", 0), ("NH3", 0), ("OH", -1)], -12.0),
    },
}
RELATIVE_POINTS = {
    "sugar_pucker": {
        "SP_zero": ("SP_zero", 0.0, 0.0),
        "SP_1": ("SP_zero", 0.5, 1.0),
        "SP_2": ("SP_zero", 1.0, 3.0),
    },
    "backbone": {
        "BC_zero": ("BC_zero", 0.0, 0.0),
        "BC_1": ("BC_zero", -0.5, 2.0),
    },
}
# Molecule and charge of every conformer of a relative subset (the charge is only a
# label for the toy models)
CONFORMER = {"sugar_pucker": ("CH3OH", 0), "backbone": ("CH3COOH", -1)}


class ToyCalculator(Calculator):
    """
    Toy calculator with energies known exactly.

    E = -SIZE_COEFF * N**2 + SHIFT_COEFF * (sum of x coordinates). The second term
    cancels in an interaction energy, because the fragments are frozen at their
    positions in the complex, so E_int = -SIZE_COEFF * ((sum n)**2 - sum n**2). In a
    relative energy only the second term is left. Like a real model, it needs the
    charge and spin as plain ints in ``atoms.info``.
    """

    implemented_properties = ["energy", "forces"]

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
        **kwargs,
    ) -> None:
        """
        Calculate the energy and (zero) forces.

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
        for key in ("charge", "spin"):
            if type(self.atoms.info[key]) is not int:
                raise TypeError(f"{key} must be a plain int")
        self.results["energy"] = (
            -SIZE_COEFF * len(self.atoms) ** 2
            + SHIFT_COEFF * self.atoms.positions[:, 0].sum()
        )
        self.results["forces"] = np.zeros((len(self.atoms), 3))


class AnionErrorCalculator(ToyCalculator):
    """Toy calculator that fails for every negatively charged frame."""

    def calculate(self, atoms: Atoms | None = None, *args, **kwargs) -> None:
        """
        Raise an error for anions, calculate as `ToyCalculator` otherwise.

        Parameters
        ----------
        atoms
            Atoms object to calculate properties for.
        *args
            Positional arguments passed to `ToyCalculator.calculate`.
        **kwargs
            Keyword arguments passed to `ToyCalculator.calculate`.
        """
        if atoms is not None and atoms.info["charge"] < 0:
            raise RuntimeError("charge not supported")
        super().calculate(atoms, *args, **kwargs)


def tag(atoms: Atoms, **info) -> Atoms:
    """
    Set the frame info of the benchmark data on a structure.

    Parameters
    ----------
    atoms
        Structure.
    **info
        Frame info.

    Returns
    -------
    Atoms
        The same structure, with ``spin`` 1 and the given info.
    """
    atoms.info = {"spin": 1, **info}
    return atoms


def toy_frames() -> list[Atoms]:
    """
    Build the toy dataset, in the layout of ``nucleic_acids_qm.extxyz``.

    Returns
    -------
    list[Atoms]
        Complexes, each followed by its fragments, and conformers.
    """
    frames = []
    for subset, points in INTERACTION_POINTS.items():
        for point_id, (fragments, ref) in points.items():
            parts = []
            for i, (name, charge) in enumerate(fragments):
                part = molecule(name)
                # Side by side, 4 Angstrom apart
                part.translate([4.0 * i, 0.0, 0.0])
                parts.append((part, charge))
            complex_ = Atoms()
            for part, _ in parts:
                complex_ += part
            common = {"point_id": point_id, "subset": subset, "kind": "interaction"}
            frames.append(
                tag(
                    complex_,
                    **common,
                    role="complex",
                    charge=sum(charge for _, charge in parts),
                    ref_kcal_mol=ref,
                )
            )
            # Fragments are frozen at their positions in the complex
            for i, (part, charge) in enumerate(parts, start=1):
                frames.append(
                    tag(part.copy(), **common, role=f"fragment_{i}", charge=charge)
                )
    for subset, points in RELATIVE_POINTS.items():
        name, charge = CONFORMER[subset]
        for point_id, (zero_id, shift, ref) in points.items():
            conformer = molecule(name)
            conformer.translate([shift, 0.0, 0.0])
            frames.append(
                tag(
                    conformer,
                    point_id=point_id,
                    subset=subset,
                    kind="relative",
                    role="conformer",
                    charge=charge,
                    ref_kcal_mol=ref,
                    reference_conformer=zero_id,
                )
            )
    return frames


def toy_energy(subset: str, point_id: str) -> float:
    """
    Get the exact interaction or relative energy of a toy point with `ToyCalculator`.

    Parameters
    ----------
    subset
        Subset of the point.
    point_id
        Point.

    Returns
    -------
    float
        Energy in kcal/mol.
    """
    if subset in INTERACTION_POINTS:
        sizes = [
            len(molecule(name)) for name, _ in INTERACTION_POINTS[subset][point_id][0]
        ]
        energy = -SIZE_COEFF * (sum(sizes) ** 2 - sum(n**2 for n in sizes))
    else:
        _, shift, _ = RELATIVE_POINTS[subset][point_id]
        n_atoms = len(molecule(CONFORMER[subset][0]))
        energy = SHIFT_COEFF * n_atoms * shift
    return energy * EV_TO_KCAL


def scored_points(subset: str) -> list[str]:
    """
    Get the toy points of a subset that are scored, in file order.

    Parameters
    ----------
    subset
        Subset name.

    Returns
    -------
    list[str]
        Point IDs, without the zero conformers.
    """
    if subset in INTERACTION_POINTS:
        return list(INTERACTION_POINTS[subset])
    return [
        point_id
        for point_id, (zero_id, _, _) in RELATIVE_POINTS[subset].items()
        if point_id != zero_id
    ]


def reference(subset: str, point_id: str) -> float:
    """
    Get the reference energy of a toy point.

    Parameters
    ----------
    subset
        Subset of the point.
    point_id
        Point.

    Returns
    -------
    float
        Reference energy in kcal/mol.
    """
    if subset in INTERACTION_POINTS:
        return INTERACTION_POINTS[subset][point_id][1]
    return RELATIVE_POINTS[subset][point_id][2]


def has_anion(subset: str, point_id: str) -> bool:
    """
    Check whether any frame of a toy point is negatively charged.

    Parameters
    ----------
    subset
        Subset of the point.
    point_id
        Point.

    Returns
    -------
    bool
        True if a frame used by the point has a negative charge.
    """
    if subset in INTERACTION_POINTS:
        return any(c < 0 for _, c in INTERACTION_POINTS[subset][point_id][0])
    return CONFORMER[subset][1] < 0


ALL_SUBSETS = [*INTERACTION_POINTS, *RELATIVE_POINTS]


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
        Outputs directory, matching the analysis module's ``CALC_PATH`` once
        ``ml_peg.calcs.CALCS_ROOT`` is patched to ``tmp_path / "calcs"``.
    """
    return tmp_path / "calcs" / "biomolecules" / "nucleic_acids_qm" / "outputs"


def run_calc(
    monkeypatch: pytest.MonkeyPatch, out_path: Path, model_name: str, calc: Calculator
) -> None:
    """
    Run the benchmark calculation for one toy model, writing to `out_path`.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    out_path
        Directory to use as the calculation module's ``OUT_PATH``.
    model_name
        Name to write outputs under.
    calc
        Toy calculator.
    """
    monkeypatch.setattr(calc_module, "OUT_PATH", out_path)
    # The real calculation loop, called with a fake model whose calculator is the toy
    # one, without dispersion correction
    model = SimpleNamespace(
        get_calculator=lambda precision: calc, add_d3_calculator=lambda calc: calc
    )
    calc_module.test_nucleic_acids_qm((model_name, model))


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Write the toy dataset and make the calculation read it instead of downloading.

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.
    monkeypatch
        Pytest monkeypatch fixture.

    Returns
    -------
    Path
        Directory containing the extracted toy dataset.
    """
    root = tmp_path / "data"
    extracted = root / calc_module.DATA_DIRNAME
    extracted.mkdir(parents=True)
    write(extracted / calc_module.STRUCTS_FILENAME, toy_frames(), format="extxyz")
    monkeypatch.setattr(calc_module, "download_s3_data", lambda **kwargs: root)
    return extracted


@pytest.fixture
def calc_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> Path:
    """
    Run the calculation for four toy models on the toy dataset.

    The models are "mock" (zero energies), "toy" (`ToyCalculator`), "error" (every
    calculation fails) and "no_anions" (`AnionErrorCalculator`).

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.
    monkeypatch
        Pytest monkeypatch fixture.
    data_dir
        Directory containing the toy dataset.

    Returns
    -------
    Path
        Directory with one subdirectory of output files per model.
    """
    out_path = calc_outputs_path(tmp_path)
    run_calc(monkeypatch, out_path, "mock", MockCalculator())
    run_calc(monkeypatch, out_path, "toy", ToyCalculator())
    with pytest.warns(UserWarning, match="energy failed"):
        run_calc(monkeypatch, out_path, "error", MockErrorCalculator())
    with pytest.warns(UserWarning, match="charge not supported"):
        run_calc(monkeypatch, out_path, "no_anions", AnionErrorCalculator())
    return out_path


@pytest.fixture
def analysis_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calc_outputs: Path
) -> Iterator[ModuleType]:
    """
    Import the analysis module with its input and output paths in `tmp_path`.

    The analysis module reads the points from ``outputs/mock`` at import, so the
    real outputs must not be relied on.

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.
    monkeypatch
        Pytest monkeypatch fixture.
    calc_outputs
        Outputs of the toy models.

    Yields
    ------
    ModuleType
        Freshly imported analysis module, reading from and writing to `tmp_path`.
    """
    monkeypatch.setattr("ml_peg.calcs.CALCS_ROOT", tmp_path / "calcs")
    monkeypatch.setattr("ml_peg.app.APP_ROOT", tmp_path / "app")
    monkeypatch.delitem(sys.modules, ANALYSIS_MODULE, raising=False)
    module = importlib.import_module(ANALYSIS_MODULE)
    monkeypatch.setattr(module, "MODELS", ["mock", "toy", "error", "no_anions"])
    yield module
    # Clean up after the test
    sys.modules.pop(ANALYSIS_MODULE, None)


# Calculation


def test_load_frames_groups_by_subset_with_int_charge(data_dir: Path):
    """Test frames are grouped by subset in file order, with int charge and spin."""
    frames = calc_module.load_frames(data_dir)

    assert set(frames) == set(ALL_SUBSETS)
    expected = [atoms.info["point_id"] for atoms in toy_frames()]
    assert [
        atoms.info["point_id"] for subset in ALL_SUBSETS for atoms in frames[subset]
    ] == expected
    for subset_frames in frames.values():
        for atoms in subset_frames:
            assert type(atoms.info["charge"]) is int
            assert type(atoms.info["spin"]) is int


def test_calc_writes_every_frame_with_energy(calc_outputs: Path):
    """Test each subset file keeps every frame, its info and the model energy."""
    toy_calc = ToyCalculator()
    by_subset = {subset: [] for subset in ALL_SUBSETS}
    for atoms in toy_frames():
        by_subset[atoms.info["subset"]].append(atoms)

    for subset, inputs in by_subset.items():
        outputs = read(calc_outputs / "toy" / f"{subset}.xyz", ":")
        assert len(outputs) == len(inputs)
        for inp, out in zip(inputs, outputs, strict=True):
            assert out.info["point_id"] == inp.info["point_id"]
            assert out.info["role"] == inp.info["role"]
            assert out.info["charge"] == inp.info["charge"]
            assert np.allclose(out.positions, inp.positions)
            inp.info["charge"] = int(inp.info["charge"])
            inp.calc = toy_calc
            assert out.info["model_energy"] == pytest.approx(inp.get_potential_energy())


def test_failed_frames_are_nan(calc_outputs: Path):
    """Test a failed calculation gives NaN for that frame only."""
    for subset in ALL_SUBSETS:
        for atoms in read(calc_outputs / "error" / f"{subset}.xyz", ":"):
            assert np.isnan(atoms.info["model_energy"])
        for atoms in read(calc_outputs / "no_anions" / f"{subset}.xyz", ":"):
            failed = atoms.info["charge"] < 0
            assert np.isnan(atoms.info["model_energy"]) == failed


# Analysis


def test_points_skip_zero_conformers(analysis_module: ModuleType):
    """Test the scored points, their kind and reference, without zero conformers."""
    for subset in ALL_SUBSETS:
        points = analysis_module.POINTS[subset]
        assert [point["point_id"] for point in points] == scored_points(subset)
        for point in points:
            assert point["ref"] == pytest.approx(reference(subset, point["point_id"]))
            kind = "interaction" if subset in INTERACTION_POINTS else "relative"
            assert point["kind"] == kind


def test_energies_of_toy_model(analysis_module: ModuleType):
    """Test interaction (two and three fragments) and relative energies are exact."""
    for subset in ALL_SUBSETS:
        energies = analysis_module.subset_energies(subset)
        expected = [toy_energy(subset, pid) for pid in scored_points(subset)]
        assert energies["toy"] == pytest.approx(expected)
        assert energies["ref"] == pytest.approx(
            [reference(subset, pid) for pid in scored_points(subset)]
        )


def test_failed_or_missing_frame_gives_nan(analysis_module: ModuleType, tmp_path: Path):
    """Test a point is NaN if a frame failed or is missing, and others are kept."""
    for subset in ALL_SUBSETS:
        energies = analysis_module.subset_energies(subset)
        assert np.all(np.isnan(energies["error"]))
        for pid, energy in zip(
            scored_points(subset), energies["no_anions"], strict=True
        ):
            if has_anion(subset, pid):
                assert np.isnan(energy)
            else:
                assert energy == pytest.approx(toy_energy(subset, pid))

    # Remove the third fragment of a three-fragment complex from the toy outputs
    path = calc_outputs_path(tmp_path) / "toy" / "base_phosphate.xyz"
    frames = [
        atoms
        for atoms in read(path, ":")
        if not (
            atoms.info["point_id"] == "BPh_2" and atoms.info["role"] == "fragment_3"
        )
    ]
    write(path, frames, format="extxyz")
    energies = analysis_module.subset_energies("base_phosphate")
    assert energies["toy"][0] == pytest.approx(toy_energy("base_phosphate", "BPh_1"))
    assert np.isnan(energies["toy"][1])


def test_metrics(analysis_module: ModuleType, monkeypatch: pytest.MonkeyPatch):
    """Test the MAE of each subset for complete, failed and missing models."""
    monkeypatch.setattr(
        analysis_module, "MODELS", ["mock", "toy", "error", "no_anions", "none"]
    )
    subset_args = {
        f"{subset}_energies": getattr(
            analysis_module, f"{subset}_energies"
        ).__wrapped__()
        for subset in ALL_SUBSETS
    }
    metrics = analysis_module.metrics.__wrapped__(**subset_args)

    for subset in ALL_SUBSETS:
        maes = metrics[f"{analysis_module.SUBSETS[subset]} MAE"]
        points = scored_points(subset)
        refs = np.array([reference(subset, pid) for pid in points])
        toy = np.array([toy_energy(subset, pid) for pid in points])
        # The mock model gives zero energies, so zero interaction and relative energies
        assert maes["mock"] == pytest.approx(np.mean(np.abs(refs)))
        assert maes["toy"] == pytest.approx(np.mean(np.abs(toy - refs)))
        assert np.isnan(maes["error"])
        assert np.isnan(maes["none"])
        # One failed point makes the MAE of its subset NaN
        if any(has_anion(subset, pid) for pid in points):
            assert np.isnan(maes["no_anions"])
        else:
            assert maes["no_anions"] == pytest.approx(maes["toy"])


def test_metric_names_match_config(analysis_module: ModuleType):
    """Test the metric names match metrics.yml, which the app table relies on."""
    with open(METRICS_YML, encoding="utf8") as file:
        config = yaml.safe_load(file)["metrics"]
    names = [f"{label} MAE" for label in analysis_module.SUBSETS.values()]
    assert names == list(config)
