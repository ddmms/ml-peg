"""Tests for the noble gas incorporation in actinide dioxides benchmark."""

from __future__ import annotations

from ase.geometry import get_distances
from ase.io import read, write
import numpy as np
import pytest

from ml_peg.analysis.f_block.noble_gas_incorporation import (
    analyse_noble_gas_incorporation as analyse_module,
)
from ml_peg.calcs.f_block.noble_gas_incorporation import (
    calc_noble_gas_incorporation as calc_module,
)
from ml_peg.calcs.f_block.noble_gas_incorporation.calc_noble_gas_incorporation import (
    LATTICE_PARAMETERS,
    NOBLE_GASES,
    OXIDES,
    SITES,
    build_fluorite,
    build_host,
    get_actinide,
    isolated_atom_energy,
)
from ml_peg.models.mock import MockCalculator, MockErrorCalculator

LATTICE_PARAMETER = 5.4


class OffsetCalculator(MockCalculator):
    """Mock calculator with a constant energy per structure and zero forces."""

    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        """
        Calculate a constant energy.

        Parameters
        ----------
        atoms
            Structure to calculate properties for.
        properties
            Properties to calculate.
        system_changes
            Changes since the last calculation.
        """
        super().calculate(atoms, ["energy", "forces", "stress"], system_changes)
        self.results["energy"] = 1.5


class KrErrorCalculator(OffsetCalculator):
    """Offset calculator that raises for any structure containing Kr."""

    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        """
        Calculate a constant energy, or raise if the structure contains Kr.

        Parameters
        ----------
        atoms
            Structure to calculate properties for.
        properties
            Properties to calculate.
        system_changes
            Changes since the last calculation.
        """
        if "Kr" in atoms.get_chemical_symbols():
            raise RuntimeError("Kr not supported")
        super().calculate(atoms, properties, system_changes)


class MockModel:
    """Stub model returning a mock calculator."""

    def __init__(self, calc_class: type = MockCalculator) -> None:
        """
        Initialise the stub model.

        Parameters
        ----------
        calc_class
            Calculator class to instantiate.
        """
        self.calc_class = calc_class

    def get_calculator(self, **kwargs) -> MockCalculator:
        """
        Get a mock calculator.

        Parameters
        ----------
        **kwargs
            Ignored keyword arguments, e.g. precision.

        Returns
        -------
        MockCalculator
            Mock calculator.
        """
        return self.calc_class()


def test_build_fluorite() -> None:
    """Test the conventional fluorite cell."""
    atoms = build_fluorite("Pu", LATTICE_PARAMETER)
    symbols = atoms.get_chemical_symbols()

    assert len(atoms) == 12
    assert symbols.count("Pu") == 4
    assert symbols.count("O") == 8
    np.testing.assert_allclose(atoms.cell.lengths(), [LATTICE_PARAMETER] * 3)
    np.testing.assert_allclose(atoms.cell.angles(), [90.0] * 3)
    assert "spacegroup_kinds" not in atoms.arrays


def test_build_host_interstitial() -> None:
    """Test the interstitial host is perfect bulk with a well separated site."""
    bulk = build_fluorite("U", LATTICE_PARAMETER)
    host, position = build_host(bulk, "U", "interstitial")

    assert len(host) == 96
    _, distances = get_distances(position, host.positions, cell=host.cell, pbc=host.pbc)
    assert distances.min() > 2.0


@pytest.mark.parametrize("actinide", ["Th", "Pu"])
def test_build_host_schottky(actinide: str) -> None:
    """
    Test the <111> Schottky host removes one actinide and two oxygen atoms.

    The two O vacancies must be on opposite corners of the actinide's O8 cube, so
    O, An and O vacancies are collinear along [111], and the gas starts on the An
    vacancy site.

    Parameters
    ----------
    actinide
        Actinide element symbol.
    """
    bulk = build_fluorite(actinide, LATTICE_PARAMETER)
    full = bulk.repeat(calc_module.SUPERCELL)
    host, position = build_host(bulk, actinide, "schottky")
    symbols = host.get_chemical_symbols()

    # Stoichiometric: one formula unit removed
    assert len(host) == 93
    assert symbols.count(actinide) == 31
    assert symbols.count("O") == 62

    # Sites of the perfect crystal with no remaining atom are the vacancies
    _, dist = get_distances(full.positions, host.positions, cell=host.cell, pbc=True)
    vacant = np.where(dist.min(axis=1) > 0.1)[0]
    assert sorted(full.symbols[vacant]) == sorted([actinide, "O", "O"])

    # Gas starts on the An vacancy
    an_vacancy = vacant[full.symbols[vacant] == actinide][0]
    vectors, distances = get_distances(
        position, full.positions[vacant], cell=full.cell, pbc=True
    )
    assert distances[0][list(vacant).index(an_vacancy)] < 1e-6

    # O vacancies at +/- a/4 (1, 1, 1) about the An vacancy, up to a global sign
    o_vectors = vectors[0][full.symbols[vacant] == "O"]
    expected = LATTICE_PARAMETER / 4 * np.ones(3)
    np.testing.assert_allclose(np.abs(o_vectors), np.abs([expected, expected]))
    np.testing.assert_allclose(o_vectors[0], -o_vectors[1], atol=1e-8)
    assert np.all(np.sign(o_vectors[0]) == np.sign(o_vectors[0][0]))


def test_build_host_unknown_site() -> None:
    """Test an unknown site raises an error."""
    bulk = build_fluorite("U", LATTICE_PARAMETER)
    with pytest.raises(ValueError, match="Unknown incorporation site"):
        build_host(bulk, "U", "oxygen_vacancy")


def test_get_actinide() -> None:
    """Test the actinide symbol is extracted from the formula."""
    assert [get_actinide(oxide) for oxide in OXIDES] == ["Th", "U", "Np", "Pu"]


def test_reference_data() -> None:
    """Test lattice parameters and reference energies cover every system."""
    for oxide in OXIDES:
        assert LATTICE_PARAMETERS[oxide] > 5.0
        for site in SITES:
            for gas in NOBLE_GASES:
                assert isinstance(analyse_module.REF_VALUES[oxide][site][gas], float)


def test_isolated_atom_energy() -> None:
    """Test isolated atom energy with zero and offset calculators."""
    assert isolated_atom_energy("He", MockCalculator()) == 0.0
    assert isolated_atom_energy("Xe", OffsetCalculator()) == 1.5


def test_calc_noble_gas_incorporation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test the full calculation writes consistent structures for all systems.

    Parameters
    ----------
    tmp_path
        Temporary output directory.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(calc_module, "OUT_PATH", tmp_path)
    calc_module.test_noble_gas_incorporation(("mock", MockModel(OffsetCalculator)))

    files = sorted((tmp_path / "mock").glob("*.xyz"))
    assert len(files) == len(OXIDES) * len(SITES) * len(NOBLE_GASES) == 24

    for file in files:
        info = read(file).info
        assert file.stem == f"{info['oxide']}_{info['site']}_{info['gas']}"
        assert info["oxide"] in OXIDES
        assert info["site"] in SITES
        assert info["gas"] in NOBLE_GASES
        assert info["e_inc_pred"] == pytest.approx(
            info["e_with_gas"] - info["e_host"] - info["e_gas"]
        )
        # Constant 1.5 eV offset per calculation leaves E_inc = -1.5 eV
        assert info["e_inc_pred"] == pytest.approx(-1.5)
        assert info["converged"]


def test_system_label() -> None:
    """Test system labels match structure file stems."""
    assert analyse_module.system_label("PuO2", "schottky", "Xe") == "PuO2_schottky_Xe"


def test_oxide_mae() -> None:
    """Test per-oxide MAE is NaN unless every system has a prediction."""
    complete = [
        {"ref": 1.0, "pred": 1.5 if i % 2 else 0.5, "id": str(i)} for i in range(6)
    ]
    one_missing = [dict(point) for point in complete]
    one_missing[0]["pred"] = np.nan
    energies = {"model": {"ThO2": complete, "UO2": one_missing}}
    oxide_mae = analyse_module.oxide_mae.__wrapped__(energies)

    assert oxide_mae["ThO2 MAE"]["model"] == pytest.approx(0.5)
    assert np.isnan(oxide_mae["UO2 MAE"]["model"])
    assert set(oxide_mae) == {f"{oxide} MAE" for oxide in OXIDES}


def test_bad_threshold_beats_constant_predictor() -> None:
    """Test a constant prediction cannot score above zero on any oxide."""
    for oxide in OXIDES:
        refs = np.array(
            [analyse_module.REF_VALUES[oxide][s][g] for s in SITES for g in NOBLE_GASES]
        )
        best_constant_mae = np.abs(refs - np.median(refs)).mean()
        bad = analyse_module.DEFAULT_THRESHOLDS[f"{oxide} MAE"]["bad"]
        assert bad <= best_constant_mae


def test_calc_failure_isolated(tmp_path) -> None:
    """
    Test a failure for one gas is recorded without stopping other systems.

    Parameters
    ----------
    tmp_path
        Temporary output directory.
    """
    with pytest.warns(UserWarning, match="failed for mock"):
        calc_module.run_incorporation("mock", KrErrorCalculator(), tmp_path)

    files = sorted(tmp_path.glob("*.xyz"))
    assert len(files) == len(OXIDES) * len(SITES) * len(NOBLE_GASES)
    for file in files:
        info = read(file).info
        assert info["bulk_converged"] and info["host_converged"]
        assert info["bulk_steps"] >= 0 and info["host_steps"] >= 0
        if info["gas"] == "Kr":
            assert np.isnan(info["e_inc_pred"])
            assert info["failed"] == "relaxation"
            assert "Kr not supported" in info["error"]
            assert not info["converged"] and not info["with_gas_converged"]
            assert info["with_gas_steps"] == -1
        else:
            assert info["e_inc_pred"] == pytest.approx(-1.5)
            assert "failed" not in info
            assert info["converged"] and info["with_gas_converged"]
            assert info["with_gas_fmax"] < calc_module.FMAX


def test_progress_counts_relaxations(tmp_path, capsys) -> None:
    """
    Test the progress bar reaches the number of relaxations, even after failures.

    Parameters
    ----------
    tmp_path
        Temporary output directory.
    capsys
        Pytest fixture capturing output.
    """
    assert calc_module.N_RELAXATIONS == 36
    with pytest.warns(UserWarning, match="failed for mock"):
        calc_module.run_incorporation("mock", KrErrorCalculator(), tmp_path)
    assert "36/36" in capsys.readouterr().err


def test_calc_failure_everything(tmp_path) -> None:
    """
    Test a model whose every system fails raises, after writing every record.

    Parameters
    ----------
    tmp_path
        Temporary output directory.
    """
    with (
        pytest.warns(UserWarning, match="failed for mock"),
        pytest.raises(RuntimeError, match="Every noble gas incorporation system"),
    ):
        calc_module.run_incorporation("mock", MockErrorCalculator(), tmp_path)

    files = sorted(tmp_path.glob("*.xyz"))
    assert len(files) == len(OXIDES) * len(SITES) * len(NOBLE_GASES)
    for file in files:
        info = read(file).info
        assert np.isnan(info["e_inc_pred"])
        assert info["failed"] == "bulk relaxation"


def test_analysis_keeps_failures_as_nan(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test failed, missing and unreadable systems void their oxide, unconverged do not.

    Parameters
    ----------
    tmp_path
        Temporary directory for calculation outputs and app data.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    calc_path = tmp_path / "calc"
    with pytest.warns(UserWarning, match="failed for mock"):
        calc_module.run_incorporation("mock", KrErrorCalculator(), calc_path / "mock")
    calc_module.run_incorporation("good", OffsetCalculator(), calc_path / "good")

    # Damage one system per oxide of the otherwise complete model
    good = calc_path / "good"
    (good / "ThO2_schottky_He.xyz").unlink()
    (good / "UO2_schottky_He.xyz").write_text("2\n\nHe 0 0 0\n")
    atoms = read(good / "NpO2_schottky_He.xyz")
    atoms.info["converged"] = False
    write(good / "NpO2_schottky_He.xyz", atoms)

    monkeypatch.setattr(analyse_module, "CALC_PATH", calc_path)
    monkeypatch.setattr(analyse_module, "OUT_PATH", tmp_path / "app")
    monkeypatch.setattr(analyse_module, "MODELS", ["mock", "good"])

    with pytest.warns(UserWarning) as records:
        energies = analyse_module.incorporation_energies.__wrapped__()
    messages = " ".join(str(record.message) for record in records)
    for expected in (
        "Calculation failed for mock",
        "No output for good (ThO2_schottky_He)",
        "Could not read a prediction",
        "not converged for good (NpO2_schottky_He)",
    ):
        assert expected in messages

    n_systems = len(SITES) * len(NOBLE_GASES)
    for model in ("mock", "good"):
        for oxide in OXIDES:
            assert len(energies[model][oxide]) == n_systems
    kr_preds = [p["pred"] for p in energies["mock"]["ThO2"] if "Kr" in p["id"]]
    assert all(np.isnan(kr_preds))

    oxide_mae = analyse_module.oxide_mae.__wrapped__(energies)
    assert all(np.isnan(oxide_mae[f"{oxide} MAE"]["mock"]) for oxide in OXIDES)
    for oxide in ("ThO2", "UO2"):
        assert np.isnan(oxide_mae[f"{oxide} MAE"]["good"])
    # An unconverged relaxation is a wrong prediction, so is still scored
    for oxide in ("NpO2", "PuO2"):
        assert np.isfinite(oxide_mae[f"{oxide} MAE"]["good"])

    unconverged = analyse_module.unconverged_systems.__wrapped__(energies)
    assert unconverged[analyse_module.UNCONVERGED_LABEL] == {"mock": 0, "good": 1}

    # Only valid structures are copied for the app
    assert not (tmp_path / "app" / "good" / "UO2_schottky_He.xyz").exists()
    assert (tmp_path / "app" / "good" / "PuO2_schottky_He.xyz").exists()


def test_analysis_skips_without_mock(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Test the analysis skips before writing anything if mock has not been run.

    Parameters
    ----------
    tmp_path
        Temporary directory for calculation outputs and app data.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    calc_path = tmp_path / "calc"
    calc_module.run_incorporation("good", OffsetCalculator(), calc_path / "good")
    monkeypatch.setattr(analyse_module, "CALC_PATH", calc_path)
    monkeypatch.setattr(analyse_module, "OUT_PATH", tmp_path / "app")
    monkeypatch.setattr(analyse_module, "MODELS", ["good"])

    with pytest.raises(pytest.skip.Exception, match="mock"):
        analyse_module.incorporation_energies.__wrapped__()
    assert not (tmp_path / "app").exists()
