"""Registry, conversion and optional parity tests for Symmetrix Foundation."""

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

from ml_peg.models import symmetrix_foundation as foundation
from ml_peg.models.get_models import load_models, validate_config

REGISTRY = yaml.safe_load(
    (Path(__file__).parents[1] / "ml_peg/models/models.yml").read_text()
)
BACKEND = "symmetrix-foundation"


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
        assert isinstance(model, foundation.FoundationCalc)
        original = REGISTRY[name.removesuffix("-foundation")]
        assert model.model == original["kwargs"]["model"]
        assert model.dispersion_kwargs == {"device": "cuda"}
        with pytest.raises(ImportError, match="--group symmetrix"):
            model.get_calculator(precision="low")


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "typo"},
        {"class_name": "mace_polar"},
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
    monkeypatch.setattr(foundation, "_checkpoint", lambda *_: path)
    monkeypatch.setattr(foundation, "version", lambda _: "1")
    monkeypatch.setattr(foundation.Device, "resolve_auto", lambda: "cpu")
    extract = Mock(return_value={})
    monkeypatch.setattr(foundation, "_extract", extract)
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
    with pytest.raises(
        foundation.UnsupportedFoundationModelError, match="preset shape"
    ):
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
    atoms.calc = native.get_calculator(precision=precision)
    expected = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    atoms.calc = model.get_calculator(precision=precision)
    actual = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, atol=1e-4, rtol=1e-4)


def test_backend_override_is_scoped(monkeypatch):
    """Changing backend must not modify the cached registry for later runs."""
    from ml_peg.models import BACKEND_ENV_VAR

    name = "mace-mp-0b3"
    monkeypatch.setenv(BACKEND_ENV_VAR, BACKEND)
    assert isinstance(load_models(name)[name], foundation.FoundationCalc)
    monkeypatch.setenv(BACKEND_ENV_VAR, "native")
    path = Path(__file__).parents[1] / "ml_peg/models/symmetrix.yml"
    assert not isinstance(
        load_models(filepath=path)[name + "-foundation"], foundation.FoundationCalc
    )
    monkeypatch.delenv(BACKEND_ENV_VAR)
    assert not isinstance(load_models(name)[name], foundation.FoundationCalc)
