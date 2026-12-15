"""Registry, conversion and optional parity tests for Symmetrix."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from ase.build import molecule
from ase.calculators.emt import EMT
import numpy as np
import pytest
import yaml

from ml_peg.models import symmetrix_backend as backend
from ml_peg.models.get_models import load_models, validate_config

REGISTRY = yaml.safe_load(
    (Path(__file__).parents[1] / "ml_peg/models/models.yml").read_text()
)
BACKEND = "symmetrix"


def _model(tmp_path, name, **options):
    path = tmp_path / "models.yml"
    cfg = REGISTRY[name] | {"backend": BACKEND} | options
    path.write_text(yaml.safe_dump({name: cfg}))
    return load_models(name, filepath=path)[name]


def test_example_registry(monkeypatch):
    """The examples retain checkpoint metadata and load without Symmetrix."""
    monkeypatch.setitem(sys.modules, "symmetrix", None)
    monkeypatch.setitem(sys.modules, "symmetrix.experimental", None)
    path = Path(__file__).parents[1] / "ml_peg/models/symmetrix.yml"
    for name, model in load_models(filepath=path).items():
        assert isinstance(model, backend.SymmetrixCalc)
        original = REGISTRY[name.removesuffix("-foundation").removesuffix("-symmetrix")]
        assert model.model == original["kwargs"]["model"]
        assert model.trained_on_dispersion == original["trained_on_dispersion"]
        assert model.dispersion_kwargs == (
            {} if model.trained_on_dispersion else {"device": "cuda"}
        )
        with pytest.raises(ImportError, match="--group symmetrix"):
            model.get_calculator(precision="low")


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "typo"},
        {"class_name": "mace_omol"},
        {"device": "cuda:1"},
        {"kwargs": {"model": "medium", "enable_cueq": True}},
        {"overwrite_dtype": "float16"},
    ],
)
def test_invalid_options(options):
    """Reject incompatible options before starting a benchmark."""
    cfg = REGISTRY["mace-mp-0b3"] | {"backend": BACKEND} | options
    with pytest.raises(ValueError):
        validate_config("example", cfg)


@pytest.mark.parametrize(
    "name", ["mace-mh-1-omat", "nequip-oam-s-0p2", "mace-off-23-L"]
)
def test_foundation_cache(tmp_path, monkeypatch, name):
    """Reuse exports across precisions and copies, but isolate species and weights."""
    model = _model(tmp_path, name)
    assert model.trained_on_dispersion == REGISTRY[name]["trained_on_dispersion"]
    path = tmp_path / "model"
    path.write_bytes(b"first")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(backend, "_checkpoint", lambda *_: path)
    monkeypatch.setattr(backend, "version", lambda _: "1")
    monkeypatch.setattr(backend.Device, "resolve_auto", lambda: "cpu")
    extract = Mock(return_value={})
    monkeypatch.setattr(backend, "_extract", extract)
    factory = Mock(side_effect=lambda *args, **kwargs: EMT())
    family = "nequip" if name.startswith("nequip") else "mace"
    cls = "NequIPFoundation" if family == "nequip" else "MACEFoundation"
    module = SimpleNamespace(MACEFoundation=None, NequIPFoundation=None)
    setattr(module, cls, factory)
    monkeypatch.setitem(sys.modules, "symmetrix", SimpleNamespace(experimental=module))
    monkeypatch.setitem(sys.modules, "symmetrix.experimental", module)

    atoms = molecule("H2O")
    atoms.calc = model.get_calculator(precision="low")
    atoms.get_forces()
    atoms.positions[0, 0] += 0.01
    atoms.get_forces()
    assert factory.call_count == 1
    assert factory.call_args.kwargs == {"device": "cpu", "dtype": "float32"}
    atoms.calc = deepcopy(atoms.calc)
    atoms.positions[0, 0] += 0.01
    atoms.get_forces()
    atoms.calc = model.get_calculator(precision="high")
    atoms.get_forces()
    assert factory.call_args.kwargs["dtype"] == "float64"
    extract.assert_called_once_with(path, family, (1, 8), model.head)
    atoms.numbers[0] = 6
    atoms.get_forces()
    assert extract.call_count == 2
    path.write_bytes(b"second")
    atoms.calc = model.get_calculator(precision="high")
    atoms.get_forces()
    assert extract.call_count == 3

    # Only a recognised architecture rejection should become a benchmark skip.
    factory.side_effect = RuntimeError(
        "model is not of a preset shape: supported shapes"
    )
    atoms.numbers[0] = 8
    with pytest.raises(backend.UnsupportedSymmetrixModelError, match="preset shape"):
        atoms.get_forces()
    factory.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="CUDA out of memory") as exc:
        atoms.get_forces()
    assert type(exc.value) is RuntimeError


@pytest.mark.skipif(not os.getenv("ML_PEG_TEST_FOUNDATION"), reason="opt-in model test")
@pytest.mark.parametrize("precision", ["low", "high"])
def test_native_parity(tmp_path, precision):
    """Compare a real checkpoint against its native ASE calculator."""
    name = os.environ["ML_PEG_TEST_FOUNDATION"]
    model = _model(tmp_path, name)
    native = load_models(name)[name]
    if name.startswith("nequip"):
        native.compile = False
    atoms = molecule("H2O")
    atoms.center(vacuum=4)
    atoms.pbc = True
    # Native Polar FP32 loses precision when summing the large atomic energies.
    polar = model.requires_full_pbc
    atoms.calc = native.get_calculator(precision="high" if polar else precision)
    expected = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    atoms.calc = model.get_calculator(precision=precision)
    actual = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    if polar:
        assert abs(actual[0] - expected[0]) / len(atoms) < 5e-5
        np.testing.assert_allclose(actual[1], expected[1], atol=1e-3, rtol=0)
        np.testing.assert_allclose(actual[2], expected[2], atol=2e-5, rtol=0)
        return
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, atol=1e-4, rtol=1e-4)


def test_backend_override_is_scoped(monkeypatch):
    """Changing backend must not modify the cached registry for later runs."""
    from ml_peg.models import BACKEND_ENV_VAR

    name = "mace-mp-0b3"
    monkeypatch.setenv(BACKEND_ENV_VAR, BACKEND)
    assert isinstance(load_models(name)[name], backend.SymmetrixCalc)
    monkeypatch.setenv(BACKEND_ENV_VAR, "native")
    path = Path(__file__).parents[1] / "ml_peg/models/symmetrix.yml"
    assert not isinstance(
        load_models(filepath=path)[name + "-foundation"], backend.SymmetrixCalc
    )
    monkeypatch.delenv(BACKEND_ENV_VAR)
    assert not isinstance(load_models(name)[name], backend.SymmetrixCalc)


@pytest.fixture
def polar_factory(monkeypatch):
    """Use a recording Polar evaluator without requiring compiled libraries."""
    factory = Mock()
    module = SimpleNamespace(MACEPolar=factory)
    monkeypatch.setitem(sys.modules, "symmetrix", SimpleNamespace(experimental=module))
    monkeypatch.setitem(sys.modules, "symmetrix.experimental", module)
    monkeypatch.setattr(backend, "_checkpoint", lambda *_: Path("polar.model"))
    monkeypatch.setattr(backend, "_converted", lambda *_: Path("polar.json"))
    monkeypatch.setattr(backend.Device, "resolve_auto", lambda: "cuda")
    return factory


@pytest.mark.parametrize("size", ["s", "l"])
def test_unsupported_polar_size(tmp_path, size):
    """Reject sizes incompatible with the pinned exporter before loading."""
    with pytest.raises(ValueError, match="Symmetrix does not support"):
        _model(tmp_path, f"mace-polar-1-{size}")


def test_polar_dispatch(tmp_path, polar_factory):
    """Skip slabs before conversion and recalculate on charge and spin changes."""
    model = _model(tmp_path, "mace-polar-1-m")
    atoms = molecule("H2O")
    atoms.center(vacuum=4)
    atoms.calc = model.get_calculator(precision="low")
    assert model.add_d3_calculator(atoms.calc) is atoms.calc
    atoms.pbc = (True, True, False)
    with pytest.raises(backend.UnsupportedSymmetrixModelError, match="fully periodic"):
        atoms.get_potential_energy()
    polar_factory.assert_not_called()
    atoms.pbc = True
    evaluator = polar_factory.return_value
    evaluator.results = {"energy": 1.0}
    atoms.get_potential_energy()
    polar_factory.assert_called_once_with(
        Path("polar.json"), device="cuda", dtype="float32"
    )
    atoms.get_potential_energy()
    assert evaluator.calculate.call_count == 1
    atoms.info["charge"] = -1
    atoms.get_potential_energy()
    atoms.info["spin"] = 2
    atoms.get_potential_energy()
    assert evaluator.calculate.call_count == 3
    assert evaluator.calculate.call_args.args[0].info == {"charge": -1, "spin": 2}


def test_polar_precision(tmp_path, polar_factory):
    """Keep explicit device requests and never silently reduce precision."""
    model = _model(tmp_path, "mace-polar-1-m")
    with pytest.warns(UserWarning, match="CPU for float64"):
        calc = model.get_calculator(precision="high")
    assert (calc.device, calc.dtype) == ("cpu", "float64")
    model.device = "cpu"
    assert model.get_calculator(precision="low").dtype == "float64"
    model.device = "cuda"
    with pytest.raises(ValueError, match="float64 on CPU"):
        model.get_calculator(precision="high")
    model.default_dtype = "float32-mixed"
    assert model.get_calculator(precision="low").dtype == "float32-mixed"
