"""Check optional CUDA D3 dispatch and parity with the default backend."""

from __future__ import annotations

import sys
from unittest.mock import patch

from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.emt import EMT
from ase.units import Bohr
import numpy as np
import pytest

from ml_peg.models import D3_BACKEND_ENV_VAR, d3_backend
from ml_peg.models.get_models import _load_models_yaml, validate_config
from ml_peg.models.models import NequIPCalc, SumCalc
from ml_peg.models.nvalchemi_d3 import NvalchemiD3


def _correction(backend="torch-dftd", **options):
    with pytest.MonkeyPatch.context() as patch_env:
        patch_env.setenv(D3_BACKEND_ENV_VAR, backend)
        model = SumCalc(dispersion_kwargs=options)
        return model.add_d3_calculator(EMT()).mixer.calcs[1]


def test_nvalchemi_defaults(monkeypatch):
    """The run-level option selects CUDA even for a CPU model."""
    monkeypatch.setenv(D3_BACKEND_ENV_VAR, "nvalchemi")
    with patch("ml_peg.models.nvalchemi_d3.NvalchemiD3", return_value=EMT()) as factory:
        NequIPCalc(device="cpu").add_d3_calculator(EMT())
        factory.assert_called_once_with(
            device="cuda", dtype="float32", damping="bj", xc="pbe", cutoff=40 * Bohr
        )


def test_invalid_backend_from_python(monkeypatch):
    """Reject invalid environment overrides even without the CLI."""
    monkeypatch.setenv(D3_BACKEND_ENV_VAR, "typo")
    with pytest.raises(ValueError, match="Unknown D3 backend: typo"):
        d3_backend()


def test_backend_is_not_a_registry_option():
    """The CLI selects the backend without changing the model definition."""
    entry = dict(
        _load_models_yaml()["mace-mp-0b3"], dispersion_kwargs={"backend": "nvalchemi"}
    )
    with pytest.raises(ValueError, match="backend"):
        validate_config("example", entry)


def test_optional_dependency(monkeypatch):
    """Already corrected models need no extra packages."""
    monkeypatch.setitem(sys.modules, "nvalchemiops.torch.interactions.dispersion", None)
    calc = EMT()
    monkeypatch.setenv(D3_BACKEND_ENV_VAR, "nvalchemi")
    model = SumCalc(trained_on_dispersion=True)
    assert model.add_d3_calculator(calc) is calc
    with pytest.raises(ImportError, match="--group nvalchemi"):
        _correction(backend="nvalchemi")


@pytest.mark.parametrize(
    "options",
    [{"device": "cpu"}, {"dtype": "float64"}, {"damping": "zero"}, {"cutoff": 50.0}],
)
def test_invalid_options(options):
    """Unsupported requests must not silently change the calculation."""
    with pytest.raises(ValueError, match="nvalchemi requires"):
        _correction(backend="nvalchemi", **options)


def test_default_backend():
    """An omitted backend still selects torch-dftd on CPU."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_dftd")
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

    calc = SumCalc().add_d3_calculator(EMT()).mixer.calcs[1]
    assert isinstance(calc, TorchDFTD3Calculator)
    assert str(calc.device) == "cpu"


@pytest.mark.parametrize(
    "case", ["atom", "molecule", "bulk", "slab", "unwrapped_slab", "dense"]
)
def test_cuda_parity(case):
    """Compare energies, forces and periodic stresses before and after moving atoms."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_dftd")
    pytest.importorskip("nvalchemiops", minversion="0.3.0")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    atoms = Atoms("He") if case == "atom" else molecule("H2O")
    if case == "dense":
        # 9,800 neighbours per atom exceed ALCHEMI 0.3.0's estimate of 7,952.
        atoms = bulk("C", "diamond", a=3.2, cubic=True)
    if case in {"bulk", "slab"}:
        atoms.cell = [[6, 0, 0], [1, 6, 0], [0, 0, 8]]
        atoms.pbc = [True, True, case == "bulk"]
        atoms.center()
    if case == "slab":
        atoms += Atoms("Cu", positions=[[3, 3, 1]])
    if case == "unwrapped_slab":
        # Only x should wrap, leaving the He atoms 9 Å apart along z.
        atoms = Atoms(
            "He2",
            positions=[[0, 0, 0], [80, 0, 9]],
            cell=[40, 40, 8],
            pbc=[True, True, False],
        )
    options = {"xc": "r2scan"} if case == "bulk" else {}
    native = _correction(device="cuda", **options)
    fast = _correction(backend="nvalchemi", **options)
    assert isinstance(fast, NvalchemiD3)
    for _ in range(2):
        np.testing.assert_allclose(
            fast.get_forces(atoms), native.get_forces(atoms), atol=2e-5
        )
        assert fast.get_potential_energy(atoms) == pytest.approx(
            native.get_potential_energy(atoms),
            abs=1e-9 if case == "unwrapped_slab" else 1e-5,
        )
        if atoms.pbc.any():
            np.testing.assert_allclose(
                fast.get_stress(atoms),
                native.get_stress(atoms),
                atol=1e-7,
                # Allow float32 accumulation error over ~10k neighbours per atom.
                rtol=1e-5 if case == "dense" else 1e-7,
            )
        atoms.positions[0, 0] += 0.1


def test_no_cpu_fallback(monkeypatch):
    """A CUDA-only request fails clearly even when the model runs on CPU."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_dftd")
    pytest.importorskip("nvalchemiops", minversion="0.3.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an available CUDA device"):
        _correction(backend="nvalchemi")
