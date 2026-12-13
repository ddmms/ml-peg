"""Tests for SO3LR registration and JAX device/precision routing.

Prepared with AI assistance; human review is still required before submission.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy, deepcopy
import sys
from types import ModuleType, SimpleNamespace

from ase import Atoms
from ase.build import molecule
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
import numpy as np
import pytest

from ml_peg.models.get_models import load_models
from ml_peg.models.models import SO3LRCalc


@pytest.fixture
def backend(monkeypatch):
    """Provide a recording JAX/SO3LR pair without optional model dependencies."""
    state = SimpleNamespace(current=None, x64=False, calls=[], evaluations=[], gpu=True)
    jax = ModuleType("jax")

    class Config:
        """Record the process-wide dtype flag the way jax.config exposes it."""

        jax_enable_x64 = False

        def update(self, key, value):
            """Set a JAX configuration flag."""
            assert key == "jax_enable_x64"
            self.jax_enable_x64 = state.x64 = value

    def devices(platform=None):
        if platform == "gpu" and not state.gpu:
            raise RuntimeError("No GPU backend")
        return ["cpu:0"] if platform == "cpu" else ["gpu:0", "gpu:1"]

    @contextmanager
    def default_device(device):
        previous = state.current
        state.current = device
        try:
            yield
        finally:
            state.current = previous

    jax.config = Config()
    jax.devices = devices
    jax.default_device = default_device
    so3lr = ModuleType("so3lr")

    class Backend(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def __init__(self, precision, stress, lr_cutoff):
            super().__init__()
            self.precision = precision
            self.dtype = np.dtype(precision)
            self.stress = stress
            self.lr_cutoff = lr_cutoff
            self.neighbors = self.spatial_partitioning = None

        def calculate(self, atoms, properties, system_changes):
            super().calculate(atoms, properties, system_changes)
            if 35 in atoms.numbers:
                raise ValueError("unsupported element Br")
            assert not self.stress or atoms.pbc.all()
            if self.spatial_partitioning is None:
                assert self.neighbors is None
                # Size the long-range list as GLP does, from the current geometry
                delta = atoms.positions[:, None, :] - atoms.positions[None, :, :]
                within = (delta**2).sum(-1) <= self.lr_cutoff**2
                pairs = int(within.sum()) - len(atoms)
                self.neighbors = SimpleNamespace(
                    reference_positions=atoms.positions,
                    idx_i_lr=np.zeros(int(pairs * 1.25 + 1)),
                )
                self.spatial_partitioning = object()
            else:
                assert self.neighbors.reference_positions.shape == atoms.positions.shape
            state.evaluations.append((state.current, self))
            self.results = {"energy": float((atoms.numbers**2).sum())}
            if self.stress:
                self.results["stress"] = np.zeros(6)

    def calculator(
        model=None,
        precision=None,
        calculate_stress=False,
        lr_cutoff=12.0,
        dispersion_energy_cutoff_lr_damping=2.0,
        neighbor_backend="auto",
        skin=0.0,
    ):
        if neighbor_backend not in ("auto", "glp", "exact"):
            raise ValueError(f"bad neighbor_backend {neighbor_backend!r}")
        state.calls.append(
            {
                "model": model,
                "precision": precision,
                "device": state.current,
                "neighbor_backend": neighbor_backend,
            }
        )

        return Backend(precision, calculate_stress, lr_cutoff)

    so3lr.So3lrCalculator = calculator
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "so3lr", so3lr)
    return state


@pytest.mark.parametrize(
    ("precision", "dtype"), [("low", "float32"), ("high", "float64")]
)
def test_so3lr_precision_and_explicit_legacy_model(backend, precision, dtype):
    """Never select the upstream Tauri default when loading the v1 entry."""
    model = SO3LRCalc(device="cpu", kwargs={"model": "so3lr"})
    model.get_calculator(precision=precision)
    assert backend.calls == [
        {
            "model": "so3lr",
            "precision": dtype,
            "device": "cpu:0",
            "neighbor_backend": "auto",
        }
    ]
    assert backend.x64 is (precision == "high")
    assert model.kwargs == {"model": "so3lr"}


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("auto", "gpu:0"),
        (None, "gpu:0"),
        ("cpu", "cpu:0"),
        ("cuda", "gpu:0"),
        ("cuda:1", "gpu:1"),
    ],
)
def test_so3lr_device_used_for_construction_and_later_ase_calls(
    backend, device, expected
):
    """Subsequent evaluations retain placement after the constructor context exits."""
    calc = SO3LRCalc(device=device, kwargs={"model": "so3lr"}).get_calculator(
        precision="low"
    )
    assert backend.calls[-1]["device"] == expected
    assert backend.current is None
    atoms = molecule("H2O")
    atoms.calc = calc
    for shift in (0, 0.02):
        atoms.positions[0, 0] += shift
        assert np.isfinite(atoms.get_potential_energy())
        assert backend.evaluations[-1][0] == expected
        assert backend.current is None


def test_so3lr_switches_stress_mode_on_one_calculator(backend):
    """Use the periodic stress kernel only for truly periodic structures."""
    calc = load_models("so3lr-v1")["so3lr-v1"].get_calculator(precision="high")
    atoms = molecule("H2O")
    atoms.calc = calc
    isolated_energy = atoms.get_potential_energy()
    atoms.cell = [30, 30, 30]
    assert atoms.get_potential_energy() == isolated_energy
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_stress()
    atoms.pbc = True
    assert atoms.get_stress().shape == (6,)
    atoms.pbc = False
    assert atoms.get_potential_energy() == isolated_energy
    assert "stress" not in calc.results
    assert len(backend.calls) == 2


def test_so3lr_rebuilds_glp_cache_when_atom_count_changes(backend):
    """Keep a compatible neighbour state for same-sized molecules."""
    calc = SO3LRCalc().get_calculator(precision="low")
    partitions = []
    for formula in ("H2O", "SH2", "CH4", "H2O"):
        atoms = molecule(formula)
        atoms.calc = calc
        assert atoms.get_potential_energy() == (atoms.numbers**2).sum()
        partitions.append(backend.evaluations[-1][1].spatial_partitioning)
    assert partitions[0] is partitions[1]
    assert len(set(partitions)) == 3
    assert len(backend.calls) == 1


def test_so3lr_rebuilds_glp_cache_when_cell_changes(backend):
    """GLP reuses a list built for the old cell, so invalidate on any cell change."""
    calc = SO3LRCalc().get_calculator(precision="high")
    partitions = []
    for index, cell in enumerate((30.0, 30.0, 28.0)):
        atoms = molecule("H2O")
        # Displace, so ASE reports a change and does not serve a cached result
        atoms.positions[0, 0] += 0.01 * index
        atoms.set_cell([cell] * 3)
        atoms.pbc = True
        atoms.calc = calc
        atoms.get_potential_energy()
        partitions.append(backend.evaluations[-1][1].spatial_partitioning)
    assert len(backend.evaluations) == 3
    assert partitions[0] is partitions[1]
    assert partitions[2] is not partitions[1]


@pytest.mark.parametrize("clone", [copy, deepcopy])
def test_so3lr_copied_calculator_updates_its_own_state(backend, clone):
    """A copy of an evaluated calculator has independent ASE and neighbour state."""
    original = molecule("H2O")
    original.calc = SO3LRCalc().get_calculator(precision="high")
    energy = original.get_potential_energy()
    original_backend = backend.evaluations[-1][1]
    neighbours = original_backend.neighbors
    other = molecule("CH4")
    other.calc = clone(original.calc)
    assert other.get_potential_energy() != energy
    assert backend.evaluations[-1][1] is not original_backend
    assert original_backend.neighbors is neighbours
    assert original.calc.results["energy"] == energy
    assert len(backend.calls) == 1


def test_so3lr_explicit_unavailable_gpu_does_not_fall_back_to_cpu(backend):
    """An explicit GPU request cannot silently become a CPU calculation."""
    backend.gpu = False
    with pytest.raises(RuntimeError, match="unavailable"):
        SO3LRCalc(device="cuda").get_calculator(precision="low")
    assert not backend.calls


@pytest.mark.parametrize("device", ["mps", "cuda:invalid", "cuda:-1", "cpu:99"])
def test_so3lr_invalid_or_missing_device(backend, device):
    """Reject unsupported devices and out-of-range device indices."""
    with pytest.raises((ValueError, RuntimeError)):
        SO3LRCalc(device=device).get_calculator(precision="low")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device": "cuda"},
        {"kwargs": {"lr_cuttof": 8}},
        {"device": "mps"},
        # Valid name, invalid value: only the backend itself can reject this
        {"kwargs": {"neighbor_backend": "nope"}},
    ],
)
def test_so3lr_failed_load_leaves_x64_off(backend, kwargs):
    """A request that never yields a calculator cannot change process-wide dtypes."""
    backend.gpu = False
    with pytest.raises((ValueError, RuntimeError)):
        SO3LRCalc(**kwargs).get_calculator(precision="high")
    assert not backend.x64


def test_so3lr_dtype_override_and_low_precision_preserve_global_x64(backend):
    """An override wins, and float32 construction does not turn global x64 off."""
    SO3LRCalc(default_dtype="float64").get_calculator(precision="low")
    assert backend.calls[-1]["precision"] == "float64"
    SO3LRCalc().get_calculator(precision="low")
    assert backend.calls[-1]["precision"] == "float32"
    assert backend.x64


@pytest.mark.parametrize(
    "key", ["device", "default_dtype", "dtype", "precision", "head_index"]
)
def test_so3lr_configured_kwargs_cannot_override_reserved_arguments(backend, key):
    """Keep device, dtype and model head under the registry and factory's control."""
    with pytest.raises(ValueError, match="set by ML-PEG"):
        SO3LRCalc(kwargs={key: "wrong"}).get_calculator(precision="high")


def test_so3lr_rejects_unknown_constructor_options(backend):
    """A misspelled cutoff must not silently select a backend default."""
    with pytest.raises(ValueError, match="would be ignored"):
        SO3LRCalc(kwargs={"lr_cuttof": 8}).get_calculator(precision="low")


def test_so3lr_failed_calculation_does_not_return_previous_energy(backend):
    """A failed direct calculate call must not attach old results to new atoms."""
    calc = SO3LRCalc().get_calculator(precision="low")
    water = molecule("H2O")
    water.calc = calc
    energy = water.get_potential_energy()
    unsupported = Atoms("Br")
    unsupported.calc = calc

    with pytest.raises(ValueError, match="unsupported element Br"):
        calc.calculate(unsupported)
    with pytest.raises(ValueError, match="unsupported element Br"):
        unsupported.get_potential_energy()
    assert water.get_potential_energy() == energy


@pytest.mark.parametrize("skin", [0.5, -0.5])
def test_so3lr_requires_zero_skin(backend, skin):
    """Reject unsafe skin from either the model configuration or an override."""
    model = SO3LRCalc(kwargs={"skin": skin})
    with pytest.raises(ValueError, match="requires skin=0"):
        model.get_calculator(precision="high")
    assert not backend.calls
    assert not backend.x64

    model.get_calculator(precision="high", skin=0.0)
    with pytest.raises(ValueError, match="requires skin=0"):
        SO3LRCalc(kwargs={"skin": 0.0}).get_calculator(precision="high", skin=skin)
    assert len(backend.calls) == 1


@pytest.mark.parametrize("dtype", ["float16", "mixed"])
def test_so3lr_invalid_dtype(backend, dtype):
    """Only the two precision modes mapped by ML-PEG are supported here."""
    with pytest.raises(ValueError, match="float32 or float64"):
        SO3LRCalc(default_dtype=dtype).get_calculator(precision="high")


def test_so3lr_invalid_precision(backend):
    """Check benchmark precision before attempting to load the backend."""
    with pytest.raises(ValueError, match="precision"):
        SO3LRCalc().get_calculator(precision="mixed")


@pytest.mark.parametrize(
    ("name", "atoms"),
    [
        ("so3lr-v1", molecule("H2O")),
        ("so3lr-tauri-m-2606", Atoms("Br2", positions=[[0, 0, 0], [2.28, 0, 0]])),
    ],
)
def test_so3lr_real_backend_energy_and_forces(name, atoms):
    """Check the installed backend against the configured kwargs, not a mock."""
    pytest.importorskip("so3lr")
    atoms.calc = load_models(name)[name].get_calculator(precision="high")
    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    assert atoms.get_potential_energy(force_consistent=True) == energy
    forces = atoms.get_forces()
    assert forces.shape == (len(atoms), 3)
    assert np.isfinite(forces).all()


def test_tauri_recalculates_when_only_charge_changes():
    """Ionising water at fixed coordinates must invalidate the cached prediction."""
    pytest.importorskip("so3lr")
    name = "so3lr-tauri-m-2606"
    model = load_models(name)[name]
    water = molecule("H2O")
    water.calc = model.get_calculator(precision="high")
    neutral = water.get_potential_energy()

    water.info["charge"] = 1
    expected = water.copy()
    expected.calc = copy(water.calc)
    ionised = expected.get_potential_energy()
    assert abs(ionised - neutral) > 1e-4
    assert water.get_potential_energy() == pytest.approx(ionised, abs=1e-8, rel=0)

    del water.info["charge"]
    assert water.get_potential_energy() == pytest.approx(neutral, abs=1e-8, rel=0)


@pytest.mark.parametrize("spin_key", ["multiplicity", "spin"])
def test_tauri_recalculates_when_only_multiplicity_changes(spin_key):
    """Use one calculator for both O2 spin states and match the native metadata."""
    pytest.importorskip("so3lr")
    name = "so3lr-tauri-m-2606"
    model = load_models(name)[name]
    oxygen = molecule("O2")
    oxygen.calc = model.get_calculator(precision="high")
    oxygen.info[spin_key] = 1
    singlet = oxygen.get_potential_energy()

    oxygen.info[spin_key] = 3
    expected = oxygen.copy()
    expected.info = {"multiplicity": 3}
    expected.calc = copy(oxygen.calc)
    triplet = expected.get_potential_energy()
    assert abs(triplet - singlet) > 1e-4
    assert oxygen.get_potential_energy() == pytest.approx(triplet, abs=1e-8, rel=0)
    assert oxygen.info == {spin_key: 3}


def test_so3lr_keeps_cache_for_unchanged_electronic_state(backend):
    """Explicit multiplicity takes precedence over equivalent or conflicting spin."""
    oxygen = molecule("O2")
    oxygen.calc = SO3LRCalc().get_calculator(precision="low")
    oxygen.info["spin"] = 3
    energy = oxygen.get_potential_energy()
    assert backend.evaluations[-1][1].atoms.info["multiplicity"] == 3
    assert oxygen.info == {"spin": 3}

    oxygen.info.update(charge=0, spin=1, multiplicity=3, label="triplet")
    assert oxygen.get_potential_energy() == energy
    assert len(backend.evaluations) == 1

    oxygen.info.update(spin=3, multiplicity=1)
    oxygen.get_potential_energy()
    assert len(backend.evaluations) == 2
    assert backend.evaluations[-1][1].atoms.info["multiplicity"] == 1


def _cl2(separation: float, cell: float | None = None) -> Atoms:
    """Build a Cl2 pair, optionally inside a cubic periodic cell."""
    atoms = Atoms("Cl2", positions=[[1, 1, 1], [1 + separation, 1, 1]])
    if cell is not None:
        atoms.set_cell([cell] * 3)
        atoms.pbc = True
    return atoms


def test_so3lr_rebuilds_neighbours_when_cell_shrinks():
    """A smaller cell brings a periodic image inside the cutoff (PR #1022)."""
    pytest.importorskip("so3lr")
    model = load_models("so3lr-v1")["so3lr-v1"]
    # The registry uses `exact` for periodic structures; request GLP to cover the guard
    reused = model.get_calculator(precision="high", neighbor_backend="glp")
    # 19 A apart: min image 16 A at 35 A, inside the 12 A cutoff at 30 A
    for cell in (35.0, 30.0):
        atoms = _cl2(19.0, cell)
        atoms.calc = reused
        forces = atoms.get_forces()
    expected = _cl2(19.0, 30.0)
    expected.calc = model.get_calculator(precision="high", neighbor_backend="glp")
    assert np.abs(forces).max() > 0
    assert np.allclose(forces, expected.get_forces())


def test_so3lr_rebuilds_neighbours_when_fragments_approach():
    """GLP drops its long-range overflow flag, so a grown pair list is silently cut."""
    pytest.importorskip("so3lr")
    model = load_models("so3lr-v1")["so3lr-v1"]
    reused = model.get_calculator(precision="high")
    for separation in (20.0, 10.0):
        atoms = _cl2(separation)
        atoms.calc = reused
        forces = atoms.get_forces()
    expected = _cl2(10.0)
    expected.calc = model.get_calculator(precision="high")
    assert np.abs(forces).max() > 0
    assert np.allclose(forces, expected.get_forces())


def test_so3lr_rebuilds_neighbours_when_periodic_fragments_approach():
    """An unchanged cell still outgrows the long-range buffer as fragments close."""
    pytest.importorskip("so3lr")
    model = load_models("so3lr-v1")["so3lr-v1"]
    # The registry uses `exact` for periodic structures; request GLP to cover the guard
    reused = model.get_calculator(precision="high", neighbor_backend="glp")
    # In a 30 A cell the min image of 13 A is outside the 12 A long-range cutoff
    for separation in (13.0, 5.0):
        atoms = _cl2(separation, 30.0)
        atoms.calc = reused
        forces = atoms.get_forces()
    expected = _cl2(5.0, 30.0)
    expected.calc = model.get_calculator(precision="high", neighbor_backend="glp")
    assert np.abs(forces).max() > 0
    assert np.allclose(forces, expected.get_forces())


def test_so3lr_accepts_options_forwarded_to_the_backend():
    """`neighbor_backend` only reaches the backend via **kwargs, so must be allowed."""
    pytest.importorskip("so3lr")
    model = load_models("so3lr-v1")["so3lr-v1"]
    calc = model.get_calculator(precision="high", neighbor_backend="exact")
    atoms = _cl2(2.0, 30.0)
    atoms.calc = calc
    assert np.isfinite(atoms.get_potential_energy())


@pytest.mark.parametrize(
    ("name", "checkpoint"),
    [("so3lr-v1", "so3lr"), ("so3lr-tauri-m-2606", "so3lr-tauri-m-2606")],
)
def test_so3lr_default_registry_and_no_additional_dispersion(name, checkpoint):
    """Each entry selects its own checkpoint and includes dispersion."""
    model = load_models(name)[name]
    assert isinstance(model, SO3LRCalc)
    assert model.kwargs["model"] == checkpoint
    assert model.kwargs["calculate_stress"]
    assert model.kwargs["neighbor_backend"] == "exact"
    assert model.trained_on_dispersion
    sentinel = object()
    assert model.add_d3_calculator(sentinel) is sentinel
