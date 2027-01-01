"""Tests for GSCDB138 cache invalidation and OrbCalc charge/spin state checks."""

from __future__ import annotations

import sys
from types import ModuleType

from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.mixing import SumCalculator
import numpy as np
import pytest

from ml_peg.calcs.utils.gscdb138 import clear_cache
from ml_peg.models.models import OrbCalc


class _StaleChargeModel(Calculator):
    """Stand-in calculator whose energy depends on charge without check_state."""

    implemented_properties = ["energy"]

    def calculate(
        self,
        atoms=None,
        properties=("energy",),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 10.0 * float(atoms.info.get("charge", 0))}


class _StaleSpinModel(Calculator):
    """Stand-in calculator whose energy depends on spin without check_state."""

    implemented_properties = ["energy"]

    def calculate(
        self,
        atoms=None,
        properties=("energy",),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 5.0 * float(atoms.info.get("spin", 1))}


class _FieldModel(Calculator):
    """Stand-in calculator depending on external_field without check_state."""

    implemented_properties = ["energy"]

    def calculate(
        self,
        atoms=None,
        properties=("energy",),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        field = np.asarray(
            atoms.info.get("external_field", [0.0, 0.0, 0.0]), dtype=float
        )
        self.results = {"energy": 7.0 * float(np.linalg.norm(field))}


class _ZeroOffset(Calculator):
    """Constant-zero calculator used to wrap stand-in models in SumCalculator."""

    implemented_properties = ["energy"]

    def calculate(
        self,
        atoms=None,
        properties=("energy",),
        system_changes=all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0}


class _ChargeCheckingModel(_StaleChargeModel):
    """Calculator that does check charge in check_state (tests SumCalculator bypass)."""

    def check_state(self, atoms, tol: float = 1e-15) -> list[str]:
        changes = super().check_state(atoms, tol=tol)
        if self.atoms is not None and self.atoms.info.get(
            "charge", 0
        ) != atoms.info.get("charge", 0):
            changes.append("charge")
        return changes


@pytest.mark.parametrize("wrap_sum", [False, True])
@pytest.mark.parametrize(
    ("calc_cls", "key", "first_val", "second_val", "e1", "e2"),
    [
        (_StaleChargeModel, "charge", 0, 1, 0.0, 10.0),
        (_StaleSpinModel, "spin", 1, 3, 5.0, 15.0),
        (
            _FieldModel,
            "external_field",
            np.array([0.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            0.0,
            14.0,
        ),
    ],
)
def test_clear_cache_recomputes_electronic_state_changes(
    wrap_sum: bool,
    calc_cls: type[Calculator],
    key: str,
    first_val,
    second_val,
    e1: float,
    e2: float,
) -> None:
    """Test clear_cache forces recomputation for charge, spin, and field changes."""
    base = calc_cls()
    calc = SumCalculator([base, _ZeroOffset()]) if wrap_sum else base

    a1 = molecule("H2O")
    a1.info[key] = first_val
    clear_cache(calc)
    a1.calc = calc
    assert a1.get_potential_energy() == pytest.approx(e1)

    a2 = molecule("H2O")
    a2.info[key] = second_val
    clear_cache(calc)
    a2.calc = calc
    assert a2.get_potential_energy() == pytest.approx(e2)


def test_clear_cache_fixes_sum_calculator_wrapping_state_aware_calc() -> None:
    """Test SumCalculator wrapping a charge-aware calculator returns fresh energy."""
    calc = SumCalculator([_ChargeCheckingModel(), _ZeroOffset()])

    a1 = molecule("H2O")
    a1.info["charge"] = 0
    a1.calc = calc
    assert a1.get_potential_energy() == pytest.approx(0.0)

    a2 = molecule("H2O")
    a2.info["charge"] = 1
    clear_cache(calc)
    a2.calc = calc
    assert a2.get_potential_energy() == pytest.approx(10.0)


def test_orb_calc_check_state_tracks_charge_and_spin(monkeypatch) -> None:
    """Test OrbCalc wraps ORBCalculator to detect charge and spin changes."""
    calc_mod = ModuleType("orb_models.forcefield.inference.calculator")
    pre_mod = ModuleType("orb_models.forcefield.pretrained")

    class FakeORB(Calculator):
        implemented_properties = ["energy"]

        def __init__(self, model, atoms_adapter=None, device=None):
            super().__init__()
            self.model = model
            self.atoms_adapter = atoms_adapter
            self.device = device

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=all_changes
        ):
            super().calculate(atoms, properties, system_changes)
            c = float(atoms.info.get("charge", 0))
            s = float(atoms.info.get("spin", 1))
            self.results = {"energy": 10.0 * c + 5.0 * s}

    calc_mod.ORBCalculator = FakeORB
    pre_mod.fake_orb = lambda **_: (object(), object())
    monkeypatch.setitem(sys.modules, "orb_models", ModuleType("orb_models"))
    monkeypatch.setitem(
        sys.modules, "orb_models.forcefield", ModuleType("orb_models.forcefield")
    )
    monkeypatch.setitem(
        sys.modules,
        "orb_models.forcefield.inference",
        ModuleType("orb_models.forcefield.inference"),
    )
    monkeypatch.setitem(
        sys.modules, "orb_models.forcefield.inference.calculator", calc_mod
    )
    monkeypatch.setitem(sys.modules, "orb_models.forcefield.pretrained", pre_mod)

    calc = OrbCalc(name="fake_orb", device="cpu").get_calculator(precision="low")
    assert isinstance(calc, FakeORB)

    a1 = molecule("H2O")
    a1.info["charge"] = 0
    a1.info["spin"] = 1
    a1.calc = calc
    assert a1.get_potential_energy() == pytest.approx(5.0)

    a2 = molecule("H2O")
    a2.info["charge"] = 1
    a2.info["spin"] = 1
    a2.calc = calc
    assert a2.get_potential_energy() == pytest.approx(15.0)

    a3 = molecule("H2O")
    a3.info["charge"] = 1
    a3.info["spin"] = 3
    a3.calc = calc
    assert a3.get_potential_energy() == pytest.approx(25.0)
