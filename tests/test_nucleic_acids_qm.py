"""Tests for the nucleic-acid QM benchmark calculation and analysis."""

from __future__ import annotations

import ast
from collections.abc import Iterator
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from ase import Atoms, units
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write
import numpy as np
import pandas as pd
import pytest
import yaml

from ml_peg.calcs.biomolecules.nucleic_acids_qm import (
    calc_nucleic_acids_qm as calc_module,
)
from ml_peg.calcs.utils.run_log import end_run, start_run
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
APP_FILE = (
    Path(calc_module.__file__).parents[3]
    / "app"
    / "biomolecules"
    / "nucleic_acids_qm"
    / "app_nucleic_acids_qm.py"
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
        "BC_2": ("BC_zero", 1.5, 4.0),
    },
}
# Molecule and charge of every conformer of a relative subset (the charge is only a
# label for the toy models)
CONFORMER = {"sugar_pucker": ("CH3OH", 0), "backbone": ("CH3COOH", -1)}

# Level of theory of the reference of each point, as written in the input data; points
# not listed have a CBS(T) reference. Points with MP2-only references are scored apart
# in the base-phosphate and backbone subsets, but not in sugar pucker (all MP2).
DEFAULT_LEVEL = "CBS(T) gas phase"
LEVELS = {
    "BPh_1": "MP2/aug-cc-pVDZ gas phase",
    "BC_1": "MP2(T,Q)+dCCSD(T)/aug-cc-pVDZ",
    "BC_2": "MP2(T,Q) (aug-cc-pVTZ->aug-cc-pVQZ); no dCCSD(T) in source",
    "SP_zero": "MP2/6-311++G(3df,2p)",
    "SP_1": "MP2/6-311++G(3df,2p)",
    "SP_2": "MP2/6-311++G(3df,2p)",
}

# Metric sets of the analysis: key -> subset and its scored points, in file order
METRIC_POINTS = {
    "base_stacking": ("base_stacking", ["BS_1"]),
    "base_pairing": ("base_pairing", ["BP_1"]),
    "phosphate_pi": ("phosphate_pi", ["PP_1", "PP_2"]),
    "base_phosphate": ("base_phosphate", ["BPh_2"]),
    "base_phosphate_mp2": ("base_phosphate", ["BPh_1"]),
    "sugar_pucker": ("sugar_pucker", ["SP_1", "SP_2"]),
    "backbone": ("backbone", ["BC_1"]),
    "backbone_mp2": ("backbone", ["BC_2"]),
}
# Metric sets with a density plot of each model, rather than a parity plot of all
DENSITY_KEYS = ("base_stacking", "phosphate_pi", "sugar_pucker")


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
    frames = toy_frames()
    write(extracted / calc_module.STRUCTS_FILENAME, frames, format="extxyz")
    point_ids = dict.fromkeys(atoms.info["point_id"] for atoms in frames)
    pd.DataFrame(
        {
            "point_id": list(point_ids),
            "level_of_theory": [LEVELS.get(pid, DEFAULT_LEVEL) for pid in point_ids],
        }
    ).to_csv(extracted / "reference_points.csv", index=False)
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
    module = import_analysis(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "MODELS", ["mock", "toy", "error", "no_anions"])
    yield module
    # Clean up after the test
    sys.modules.pop(ANALYSIS_MODULE, None)


def import_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """
    Import the analysis module afresh, with its paths in `tmp_path`.

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.
    monkeypatch
        Pytest monkeypatch fixture.

    Returns
    -------
    ModuleType
        Analysis module. Importing it raises ``pytest.skip.Exception`` if the
        analysis is skipped.
    """
    monkeypatch.setattr("ml_peg.calcs.CALCS_ROOT", tmp_path / "calcs")
    monkeypatch.setattr("ml_peg.app.APP_ROOT", tmp_path / "app")

    # The analysis reads only the calculation outputs, never the input data
    def no_download(**kwargs):
        """
        Fail if the input data is downloaded.

        Parameters
        ----------
        **kwargs
            Arguments of ``download_s3_data``.
        """
        raise AssertionError("the analysis must not download the input data")

    monkeypatch.setattr(calc_module, "download_s3_data", no_download)
    monkeypatch.setattr(
        "ml_peg.calcs.utils.utils.download_s3_data", no_download, raising=False
    )
    monkeypatch.delitem(sys.modules, ANALYSIS_MODULE, raising=False)
    return importlib.import_module(ANALYSIS_MODULE)


def log_run(out_path: Path, model_name: str, status: str) -> None:
    """
    Write a run log for a model, as the calculation would.

    Parameters
    ----------
    out_path
        Calculation outputs directory.
    model_name
        Model whose run is logged.
    status
        Final state of the run, e.g. "completed" or "failed".
    """
    end_run(*start_run(out_path, model_name, "biomolecules/nucleic_acids_qm"), status)


# Calculation


def test_load_frames_groups_by_subset_with_int_charge(data_dir: Path):
    """Test frames are grouped by subset in file order, with int charge and spin."""
    frames = calc_module.load_frames(data_dir)

    assert set(frames) == set(ALL_SUBSETS)
    expected = [atoms.info["point_id"] for atoms in toy_frames()]
    assert [
        atoms.info["point_id"] for subset in ALL_SUBSETS for atoms in frames[subset]
    ] == expected
    for subset, subset_frames in frames.items():
        n_points = len({atoms.info["point_id"] for atoms in subset_frames})
        for atoms in subset_frames:
            assert type(atoms.info["charge"]) is int
            assert type(atoms.info["spin"]) is int
            # Recorded for the analysis, which reads only the outputs
            assert atoms.info["n_points"] == n_points
            point_id, role = atoms.info["point_id"], atoms.info["role"]
            if role == "complex":
                assert atoms.info["n_fragments"] == len(
                    INTERACTION_POINTS[subset][point_id][0]
                )
            if role in ("complex", "conformer"):
                assert atoms.info["level_of_theory"] == LEVELS.get(
                    point_id, DEFAULT_LEVEL
                )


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


def all_energies(module: ModuleType) -> dict[str, dict[str, list]]:
    """
    Get the energies of every metric set, as the analysis fixtures do.

    Parameters
    ----------
    module
        Analysis module.

    Returns
    -------
    dict[str, dict[str, list]]
        Fixture argument name -> reference and predicted energies.
    """
    return {
        f"{key}_energies": getattr(module, f"{key}_energies").__wrapped__()
        for key in METRIC_POINTS
    }


def test_points_skip_zero_conformers(analysis_module: ModuleType):
    """Test the points of each metric set, their kind and reference."""
    assert list(analysis_module.METRIC_SETS) == list(METRIC_POINTS)
    for key, (subset, point_ids) in METRIC_POINTS.items():
        assert analysis_module.METRIC_SETS[key][0] == subset
        points = analysis_module.POINTS[key]
        # Zero conformers are not scored; MP2-only points are scored apart
        assert [point["point_id"] for point in points] == point_ids
        for point in points:
            assert point["ref"] == pytest.approx(reference(subset, point["point_id"]))
            kind = "interaction" if subset in INTERACTION_POINTS else "relative"
            assert point["kind"] == kind


def test_mp2_only_references(analysis_module: ModuleType):
    """Test which levels of theory count as MP2 without a CCSD(T) correction."""
    is_mp2_only = analysis_module.is_mp2_only
    assert is_mp2_only("MP2/aug-cc-pVDZ gas phase")
    assert is_mp2_only("MP2(T,Q) (aug-cc-pVTZ->aug-cc-pVQZ); no dCCSD(T) in source")
    assert not is_mp2_only("MP2(T,Q)+dCCSD(T)/aug-cc-pVDZ")
    assert not is_mp2_only("CBS(T) gas phase")
    assert not is_mp2_only("CCSD(T)/CBS")


def test_energies_of_toy_model(analysis_module: ModuleType):
    """Test interaction (two and three fragments) and relative energies are exact."""
    for key, (subset, point_ids) in METRIC_POINTS.items():
        energies = analysis_module.subset_energies(key)
        expected = [toy_energy(subset, pid) for pid in point_ids]
        assert energies["toy"] == pytest.approx(expected)
        assert energies["ref"] == pytest.approx(
            [reference(subset, pid) for pid in point_ids]
        )


def test_failed_or_missing_frame_gives_nan(analysis_module: ModuleType, tmp_path: Path):
    """Test a point is NaN if a frame failed or is missing, and others are kept."""
    for key, (subset, point_ids) in METRIC_POINTS.items():
        energies = analysis_module.subset_energies(key)
        assert np.all(np.isnan(energies["error"]))
        for pid, energy in zip(point_ids, energies["no_anions"], strict=True):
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
    assert np.isnan(analysis_module.subset_energies("base_phosphate")["toy"][0])
    assert analysis_module.subset_energies("base_phosphate_mp2")["toy"][
        0
    ] == pytest.approx(toy_energy("base_phosphate", "BPh_1"))


def test_metrics(analysis_module: ModuleType, monkeypatch: pytest.MonkeyPatch):
    """Test the MAE of each metric set for complete, failed and missing models."""
    monkeypatch.setattr(
        analysis_module, "MODELS", ["mock", "toy", "error", "no_anions", "none"]
    )
    metrics = analysis_module.metrics.__wrapped__(**all_energies(analysis_module))

    assert len(metrics) == len(METRIC_POINTS)
    for key, (subset, point_ids) in METRIC_POINTS.items():
        maes = metrics[f"{analysis_module.METRIC_SETS[key][1]} MAE"]
        refs = np.array([reference(subset, pid) for pid in point_ids])
        toy = np.array([toy_energy(subset, pid) for pid in point_ids])
        # The mock model gives zero energies, so zero interaction and relative energies
        assert maes["mock"] == pytest.approx(np.mean(np.abs(refs)))
        assert maes["toy"] == pytest.approx(np.mean(np.abs(toy - refs)))
        assert np.isnan(maes["error"])
        assert np.isnan(maes["none"])
        # One failed point makes the MAE of its metric NaN
        if any(has_anion(subset, pid) for pid in point_ids):
            assert np.isnan(maes["no_anions"])
        else:
            assert maes["no_anions"] == pytest.approx(maes["toy"])


def app_constant(name: str) -> dict | tuple:
    """
    Read a constant of the app from its source, without importing the app.

    Parameters
    ----------
    name
        Name of the module-level constant.

    Returns
    -------
    dict | tuple
        Value of the constant.
    """
    tree = ast.parse(APP_FILE.read_text(encoding="utf8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {APP_FILE}")


def test_metric_names_match_config(analysis_module: ModuleType):
    """Test the metric names match metrics.yml and the app's columns."""
    # Read from the source, as importing the app would cache its paths
    column_to_figure = app_constant("COLUMN_TO_FIGURE")

    with open(METRICS_YML, encoding="utf8") as file:
        config = yaml.safe_load(file)["metrics"]
    names = [f"{label} MAE" for _, label, _ in analysis_module.METRIC_SETS.values()]
    assert names == list(config)
    assert names == list(column_to_figure)
    # Each column shows the plot written for its metric set
    assert list(column_to_figure.values()) == [
        f"figure_{key}.json" for key in analysis_module.METRIC_SETS
    ]


def test_plots_match_app(analysis_module: ModuleType):
    """Test each plot is of the type the app reads, and its points give their IDs."""
    energies = all_energies(analysis_module)
    for key in DENSITY_KEYS:
        getattr(analysis_module, f"{key}_density").__wrapped__(
            energies[f"{key}_energies"]
        )

    column_to_figure = app_constant("COLUMN_TO_FIGURE")
    density_columns = app_constant("DENSITY_COLUMNS")
    for key, (_, point_ids) in METRIC_POINTS.items():
        column = f"{analysis_module.METRIC_SETS[key][1]} MAE"
        assert (column in density_columns) == (key in DENSITY_KEYS)
        path = analysis_module.OUT_PATH / column_to_figure[column]
        figure = json.loads(path.read_text(encoding="utf8"))
        toy = next(trace for trace in figure["data"] if trace["name"] == "toy")
        # Only density plots list the models that can be shown one at a time
        assert ("models" in figure["layout"].get("meta", {})) == (key in DENSITY_KEYS)
        # The app finds the structure of a point from its last custom value
        assert {values[-1] for values in toy["customdata"]} == set(point_ids)


def test_density_inputs(analysis_module: ModuleType, monkeypatch: pytest.MonkeyPatch):
    """Test models without any valid prediction have no density plot."""
    monkeypatch.setattr(
        analysis_module, "MODELS", ["toy", "error", "no_anions", "none"]
    )
    for key in DENSITY_KEYS:
        subset, point_ids = METRIC_POINTS[key]
        inputs = analysis_module.density_inputs(
            key, analysis_module.subset_energies(key)
        )
        n_neutral = sum(not has_anion(subset, pid) for pid in point_ids)
        assert set(inputs) == ({"toy", "no_anions"} if n_neutral else {"toy"})
        assert inputs["toy"]["meta"] == {"n_points": len(point_ids)}
        assert inputs["toy"]["point_meta"] == {"point": point_ids}


def test_write_structures(analysis_module: ModuleType):
    """Test the complex or conformer of every scored point is written, and no other."""
    analysis_module.write_structures()
    written = {
        path.stem: read(path)
        for path in (analysis_module.OUT_PATH / "structures").iterdir()
    }
    expected = {
        atoms.info["point_id"]: atoms
        for atoms in toy_frames()
        if atoms.info["role"] in ("complex", "conformer")
    }
    scored = {pid for _, point_ids in METRIC_POINTS.values() for pid in point_ids}
    assert set(written) == scored
    for point_id, atoms in written.items():
        assert (
            atoms.symbols.get_chemical_formula()
            == expected[point_id].symbols.get_chemical_formula()
        )
        assert np.allclose(atoms.positions, expected[point_id].positions)


def test_incomplete_mock_skips_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calc_outputs: Path
):
    """Test the analysis is skipped if a frame is missing from the mock outputs."""
    path = calc_outputs / "mock" / "phosphate_pi.xyz"
    write(
        path,
        [atoms for atoms in read(path, ":") if atoms.info["point_id"] != "PP_1"],
        format="extxyz",
    )
    with pytest.raises(pytest.skip.Exception, match="is missing 1 points"):
        import_analysis(tmp_path, monkeypatch)
    sys.modules.pop(ANALYSIS_MODULE, None)


@pytest.mark.parametrize(
    "subset, point_id, role, message",
    [
        ("base_phosphate", "BPh_2", "fragment_3", "fragments of BPh_2"),
        ("backbone", "BC_zero", "conformer", "reference conformer BC_zero"),
    ],
)
def test_mock_missing_frame_skips_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calc_outputs: Path,
    subset: str,
    point_id: str,
    role: str,
    message: str,
):
    """
    Test the analysis is skipped if a fragment or zero conformer is missing.

    Parameters
    ----------
    tmp_path
        Temporary directory provided by pytest.
    monkeypatch
        Pytest monkeypatch fixture.
    calc_outputs
        Outputs of the toy models.
    subset
        Subset to remove a frame from.
    point_id
        Point of the frame.
    role
        Role of the frame.
    message
        Expected part of the skip message.
    """
    path = calc_outputs / "mock" / f"{subset}.xyz"
    write(
        path,
        [
            atoms
            for atoms in read(path, ":")
            if (atoms.info["point_id"], atoms.info["role"]) != (point_id, role)
        ],
        format="extxyz",
    )
    with pytest.raises(pytest.skip.Exception, match=message):
        import_analysis(tmp_path, monkeypatch)
    sys.modules.pop(ANALYSIS_MODULE, None)


@pytest.mark.parametrize(
    ("content", "message"),
    [("", "Cannot read"), ("\n  \n", "contains no frames")],
    ids=["empty", "whitespace"],
)
def test_unreadable_mock_skips_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calc_outputs: Path,
    content: str,
    message: str,
):
    """
    Test the analysis is skipped if a mock output file is unreadable or has no frames.

    Parameters
    ----------
    tmp_path
        Temporary directory for the analysis outputs.
    monkeypatch
        Pytest monkeypatch fixture.
    calc_outputs
        Calculation outputs of the toy dataset.
    content
        Text written to the mock output file.
    message
        Expected part of the skip message.
    """
    (calc_outputs / "mock" / "backbone.xyz").write_text(content)
    with pytest.raises(pytest.skip.Exception, match=message):
        import_analysis(tmp_path, monkeypatch)
    sys.modules.pop(ANALYSIS_MODULE, None)


def test_failed_mock_skips_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calc_outputs: Path
):
    """Test the analysis is skipped if the mock calculation failed."""
    log_run(calc_outputs, "mock", "failed")
    with pytest.raises(pytest.skip.Exception, match="failed"):
        import_analysis(tmp_path, monkeypatch)
    sys.modules.pop(ANALYSIS_MODULE, None)


def test_failed_model_not_scored(analysis_module: ModuleType, calc_outputs: Path):
    """Test a model whose run failed is not scored, even with complete outputs."""
    log_run(calc_outputs, "toy", "failed")
    log_run(calc_outputs, "mock", "completed")
    for key in METRIC_POINTS:
        assert analysis_module.subset_energies(key)["toy"] == []
    metrics = analysis_module.metrics.__wrapped__(**all_energies(analysis_module))
    for maes in metrics.values():
        assert np.isnan(maes["toy"])
        assert np.isfinite(maes["mock"])


def test_unreadable_model_file_gives_nan(
    analysis_module: ModuleType, calc_outputs: Path
):
    """Test an unreadable output file makes only that model's subset NaN."""
    path = calc_outputs / "toy" / "base_stacking.xyz"
    # Truncated: the last frame ends early
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-2]) + "\n")

    with pytest.warns(UserWarning, match="cannot read"):
        energies = analysis_module.subset_energies("base_stacking")
    assert np.all(np.isnan(energies["toy"]))
    assert energies["mock"] == pytest.approx([0.0] * len(energies["ref"]))
    other = analysis_module.subset_energies("base_pairing")
    assert np.all(np.isfinite(other["toy"]))
