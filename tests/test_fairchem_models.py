"""Tests for UMA (FairChem) inference settings and UMA Nitro."""

from __future__ import annotations

from copy import copy
from pathlib import Path
from types import SimpleNamespace

from ase import Atoms
import pytest
from yaml import safe_load

from ml_peg.models.get_models import load_models

MODELS_FILE = Path(__file__).parents[1] / "ml_peg" / "models" / "models.yml"
REGISTRY = safe_load(MODELS_FILE.read_text(encoding="utf8"))
FAIRCHEM_MODELS = tuple(
    name for name, cfg in REGISTRY.items() if cfg["class_name"] == "FAIRChemCalculator"
)

NITRO_MODELS = (
    "uma-s-1p2p1-omc",
    "uma-s-1p2p1-omol",
    "uma-s-1p2p1-omat",
    "uma-s-1p2p1-ft-d4rev",
    "uma-s-1p2p1-ft-r2scan",
)


@pytest.fixture
def fake_fairchem(monkeypatch):
    """
    Replace checkpoint loading with a fake.

    Returns
    -------
    dict
        Keyword arguments passed to the last ``get_predict_unit`` call.
    """
    fairchem_core = pytest.importorskip("fairchem.core")
    calls = {}

    def get_predict_unit(model_name, device=None, overrides=None, **kwargs):
        calls.update(model_name=model_name, device=device, **kwargs)
        return SimpleNamespace(
            dataset_to_tasks={"omat": [], "omc": [], "omol": []},
            inference_settings=kwargs["inference_settings"],
        )

    monkeypatch.setattr(
        fairchem_core.pretrained_mlip, "get_predict_unit", get_predict_unit
    )
    return calls


def _preset(name, dtype):
    """
    Get a fairchem inference preset at a given precision.

    Parameters
    ----------
    name
        Name of the fairchem inference preset.
    dtype
        Base precision dtype.

    Returns
    -------
    InferenceSettings
        The preset with ``base_precision_dtype`` set.
    """
    from dataclasses import replace

    from fairchem.core.units.mlip_unit.api.inference import (
        NAME_TO_INFERENCE_SETTING,
    )

    return replace(NAME_TO_INFERENCE_SETTING[name], base_precision_dtype=dtype)


@pytest.mark.parametrize(
    ("precision", "dtype"), [("low", "float32"), ("high", "float64")]
)
def test_existing_uma_models_use_batch_settings(fake_fairchem, precision, dtype):
    """Models without inference_settings keep the fairchem<2.25 default."""
    calc = load_models(("uma-s-1p2-omol",))["uma-s-1p2-omol"].get_calculator(
        precision=precision
    )

    assert calc.task_name == "omol"
    assert fake_fairchem["inference_settings"] == _preset("batch", dtype)


@pytest.mark.parametrize("name", NITRO_MODELS)
def test_nitro_models_use_nitro_in_float32(fake_fairchem, name):
    """UMA-S-1.2.1 models request UMA Nitro for float32 calculations."""
    load_models((name,))[name].get_calculator(precision="low")

    settings = fake_fairchem["inference_settings"]
    assert settings.nitro
    assert settings == _preset("nitro", "float32")


@pytest.mark.parametrize("name", NITRO_MODELS)
def test_nitro_models_use_batch_settings_in_float64(fake_fairchem, name):
    """Nitro is float32 only, so float64 uses the standard settings instead."""
    load_models((name,))[name].get_calculator(precision="high")

    assert fake_fairchem["inference_settings"] == _preset("batch", "float64")


@pytest.mark.parametrize("name", FAIRCHEM_MODELS)
def test_inference_settings_are_valid_presets(name):
    """Every UMA entry names a preset fairchem actually provides."""
    pytest.importorskip("fairchem.core")
    from fairchem.core.units.mlip_unit.api.inference import (
        InferenceSettings,
        guess_inference_settings,
    )

    # Entries without inference_settings use the wrapper's "batch" default.
    settings = (REGISTRY[name].get("kwargs") or {}).get("inference_settings", "batch")
    assert isinstance(guess_inference_settings(settings), InferenceSettings)


@pytest.mark.parametrize("precision", ["high", "low"])
@pytest.mark.parametrize("name", ["uma-s-1p1-omc", "uma-s-1p2p1-omc"])
def test_omc_task_and_dispersion(fake_fairchem, precision, name):
    """Route the OMC head without adding dispersion a second time."""
    model = load_models((name,))[name]
    calc = model.get_calculator(precision=precision)
    assert calc.task_name == "omc"
    assert fake_fairchem["model_name"] == name.removesuffix("-omc")
    assert model.add_d3_calculator(calc) is calc
    assert REGISTRY[name]["level_of_theory"] == "PBE+D3"
    assert (
        REGISTRY[name]["datasets"]
        == REGISTRY[name.replace("-omc", "-omol")]["datasets"]
    )
    if name == "uma-s-1p1-omc":
        dtype = "float64" if precision == "high" else "float32"
        assert fake_fairchem["inference_settings"] == _preset("batch", dtype)


@pytest.mark.parametrize("name", FAIRCHEM_MODELS)
def test_only_omol_reads_charge_and_spin(fake_fairchem, name):
    """Tasks trained without charge and spin are given 0 for both."""
    calc = load_models((name,))[name].get_calculator(precision="high")
    atoms = Atoms("O2", cell=[9] * 3, info={"charge": -1, "spin": 2})
    expected = (-1, 2) if calc.task_name == "omol" else (0, 0)

    # Many benchmarks give each structure a copy of the calculator.
    for calculator in (calc, copy(calc)):
        data = calculator.a2g(atoms)
        assert (data.charge.item(), data.spin.item()) == expected
