"""Regression checks for the calculation of thermodynamic quantities."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

from ase import units
import numpy as np
import pytest

from ml_peg.analysis.molecular_dynamics.thermodynamic_properties import (
    analyse_liquid,
    read_properties_from_log,
    utils,
)
from ml_peg.analysis.utils.thermodynamics import (
    ANG3_PER_EV_TO_GPA_INV,
    AU_TO_G_L,
    EV_TO_J_MOL,
    EV_TO_KJ_MOL,
    MILLI,
    density,
    evaporation_enthalpy,
    heat_capacity_cp,
    isothermal_compressibility,
    thermal_expansion,
)
from ml_peg.calcs.molecular_dynamics.thermodynamic_properties import (
    calc_thermodynamic_properties,
)

log_md = calc_thermodynamic_properties.log_md

# Statistical/thermodynamic estimator tests


def test_density():
    """Test density calculation."""
    values = np.array([0.8, 1.0, 1.0, 1.2, 1.2, 1.4, 1.4, 1.6])
    mean, stderr = density(values, block_size=2, teq=0)
    block_values = np.array([0.9, 1.1, 1.3, 1.5])
    assert mean == pytest.approx(np.mean(block_values))
    assert stderr == pytest.approx(
        np.std(block_values, ddof=1) / np.sqrt(len(block_values))
    )


def test_heat_capacity_cp():
    """Test constant pressure heat capacity calculation."""
    # We build a simple series with equal contributions from all 3 terms
    # (potential, kinetic, pressure)
    # The values are chosen so that the block-analysis gives zero error.
    penergy = np.array([0.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0])
    kenergy = penergy
    vol = penergy / units.bar
    temperature, press, n_molecules = 300.0, 1.0, 10

    cp, stderr = heat_capacity_cp(
        pot_energy=penergy,
        kin_energy=kenergy,
        volume=vol,
        temperature=temperature,
        pressure=press,
        n_molecules=n_molecules,
        block_size=2,
        teq=0,
    )
    enthalpy = penergy + kenergy + press * units.bar * vol

    expected = enthalpy.var() / (units.kB * temperature**2) * EV_TO_J_MOL / n_molecules
    assert cp == pytest.approx(expected)
    assert stderr == pytest.approx(0.0)


def test_isothermal_compressibility():
    """Test isothermal compressibility calculation."""
    volume = np.array([9.0, 11.0, 9.0, 11.0, 9.0, 11.0, 9.0, 11.0])
    temperature = 300.0
    kappa, stderr = isothermal_compressibility(
        volume, temperature=temperature, block_size=2, teq=0
    )
    # variance = 1 Angstrom^6, mean volume = 10 Angstrom^3.
    mean_volume = 10.0
    expected = 1.0 / (units.kB * temperature * mean_volume) * ANG3_PER_EV_TO_GPA_INV
    assert kappa == pytest.approx(expected)
    assert stderr == pytest.approx(0.0)


def test_thermal_expansion():
    """Test thermal expansion coefficient calculation."""
    volume = np.array([9.0, 11.0, 9.0, 11.0, 9.0, 11.0, 9.0, 11.0])
    pot_energy, kin_energy = 2 * volume, 3 * volume
    temp, press = 300.0, 1.0
    alpha, stderr = thermal_expansion(
        pot_energy,
        kin_energy,
        volume,
        temperature=temp,
        pressure=press,
        block_size=2,
        teq=0,
    )
    mean_volume, mean_cov = 10.0, 5.0 + press * units.bar
    # cov(V, H) = cov(V, 2V) = 2 var(V) = 2.
    expected = mean_cov / (units.kB * temp**2 * mean_volume) / MILLI
    assert alpha == pytest.approx(expected)
    assert stderr == pytest.approx(0.0)


def test_evaporation_enthalpy():
    """Test enthalpy of evaporation calculation."""
    liquid = np.array([-101.0, -99.0, -101.0, -99.0, -101.0, -99.0, -101.0, -99.0])
    volume = np.array([1001.0, 999.0, 1001.0, 999.0, 1001.0, 999.0, 1001.0, 999.0])

    gas = np.array([-4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0])
    temp, press, n_mol = 300.0, 1.0, 10

    hvap, stderr = evaporation_enthalpy(
        liquid,
        gas,
        volume,
        pressure=press,
        temperature=temp,
        n_molecules=n_mol,
        block_size=2,
        teq=0,
    )

    # Each liquid block has mean U -100 and every gas block mean U -4,
    # the volume mean is 1000.
    expected = (
        -4.0 - (-100.0 / 10 + 1.0 * units.bar * 1000.0 / 10.0) + units.kB * temp
    ) * EV_TO_KJ_MOL
    assert hvap == pytest.approx(expected)
    assert stderr == pytest.approx(0.0)


# Analysis/log parsing tests


def write_test_log(path, phase):
    """
    Write a synthetic log for the liquid phase.

    Parameters
    ----------
    path
        Path to the log.
    phase
        The phase, 'liq' or 'gas'.
    """
    if phase == "liq":
        txt = [
            "t: 0.000 ps  Walltime:   76.114 s T: 300.0 K Epot:"
            + "  -673204.666 eV Ekin: 49.6358 eV"
            + "  volume: 2496.3 A^3 density: 809.0 g/L",
            "t: 0.001 ps  Walltime:  229.436 s T: 302.4 K Epot:"
            + "  -673207.534 eV Ekin: 50.0329 eV"
            + "  volume: 2480.9 A^3 density: 810.0 g/L",
            "t: 0.002 ps  Walltime:  306.222 s T: 306.2 K Epot:"
            + "  -673205.233 eV Ekin: 50.6616 eV"
            + "  volume: 2505.6 A^3 density: 802.0 g/L",
            "t: 0.003 ps  Walltime:  236.222 s T: 299.2 K Epot:"
            + "  -673206.667 eV Ekin: 49.5035 eV"
            + "  volume: 2490.2 A^3 density: 807.0 g/L",
        ]
    elif phase == "gas":
        txt = [
            "t: 0.000 ps  Walltime: 0.001 s T: 0.000 K Epot:"
            + " -5259.12744 eV Ekin: 0.0000 eV"
            + " volume: 1000000.0 A^3 density: 9.644 g/L",
            "t: 0.001 ps  Walltime: 0.002 s T: 200.0 K Epot:"
            + " -5259.12745 eV Ekin: 0.2585 eV"
            + " volume: 1000000.0 A^3 density: 9.644 g/L",
            "t: 0.002 ps  Walltime: 0.003 s T: 300.0 K Epot:"
            + " -5259.12743 eV Ekin: 0.3878 eV"
            + " volume: 1000000.0 A^3 density: 9.644 g/L",
            "t: 0.003 ps  Walltime: 0.004 s T: 298.0 K Epot:"
            + " -5259.12742 eV Ekin: 0.3852 eV"
            + " volume: 1000000.0 A^3 density: 9.644 g/L",
        ]
    else:
        raise ValueError("phase must be either 'liq' or 'gas'")

    path.write_text("\n".join(txt) + "\n")


def test_read_properties_from_log(tmp_path):
    """
    Test reading thermodynamic properties from a log.

    Parameters
    ----------
    path
        Path to the log.
    """
    log_file = tmp_path / "test.log"
    write_test_log(log_file, "liq")

    values, units = read_properties_from_log(
        log_file,
        ["volume"],
    )

    assert np.allclose(values["volume"], [2496.3, 2480.9, 2505.6, 2490.2])
    assert units["volume"] == "A^3"


def test_analyse_liquid(tmp_path):
    """
    Test analysing thermodynamic properties from a log.

    Parameters
    ----------
    path
        Path to the log.
    """
    # Assuming the generated log values are not changed,
    # this is most likely triggered if the treatment of
    # fluctuation-based observables (cp, compressibility, etc.)
    # in the block analysis is changed. The central estimate is
    # currently evaluated over the full dataset rather than as
    # the mean of the block estimates. These are equivalent for
    # linear estimators such as the mean used for density, but
    # not in general for variances and covariances.
    log_file_liq = tmp_path / "test-liq.log"
    write_test_log(log_file_liq, "liq")
    log_file_gas = tmp_path / "test-gas.log"
    write_test_log(log_file_gas, "gas")
    results = analyse_liquid(
        log_file_liq=log_file_liq,
        log_file_gas=log_file_gas,
        temperature=300.0,
        pressure=1.0,
        n_molecules=128,
        equil_time_ps=0.0,
        block_size=2,
    )

    assert set(results) == {
        "density",
        "compressibility",
        "evaporation_enthalpy",
        "alpha",
    }
    assert set(results) == set(utils.PROPERTIES)
    for value, stderr in results.values():
        assert np.isfinite(value)
        assert np.isfinite(stderr)

    assert results["density"][0] == pytest.approx(807.0)
    assert results["compressibility"][0] == pytest.approx(0.00783511548)
    assert results["evaporation_enthalpy"][0] == pytest.approx(30.92115)
    assert results["alpha"][0] == pytest.approx(0.5519127)


# Test the interface between calc and analysis


def test_log_md_matches_analysis_reader(tmp_path, caplog):
    """Test that MD logging provides all properties required by analysis."""

    class DummyAtoms:
        def get_potential_energy(self):
            return -12.51234

        def get_kinetic_energy(self):
            return 4.8123

        def get_volume(self):
            return 1000.0

        def get_temperature(self):
            return 300.0

        def get_masses(self):
            return np.array([1.0, 1.0])

    dyn = SimpleNamespace(
        atoms=DummyAtoms(),
        get_time=lambda: 500.0 * 1000.0 * units.fs,
    )

    with caplog.at_level(logging.INFO):
        log_md(dyn, start_time=0.0)

    log_file = tmp_path / "test.log"
    log_file.write_text(caplog.text)
    expected = {
        "Epot": (-12.51234, "eV"),
        "volume": (1000.0, "A^3"),
        "density": (2.0 / 1000.0 * AU_TO_G_L, "g/L"),
    }

    # mind that 'units' here would have shadowed the ase.units module!
    values, property_units = read_properties_from_log(log_file, list(expected))

    for property_name in expected:
        assert np.isclose(values[property_name][0], expected[property_name][0])
        assert len(values[property_name]) == 1
        assert np.isfinite(values[property_name][0])
        assert property_units[property_name] == expected[property_name][1]


# test the paritiy plot buildup


def test_different_molecule_sets(tmp_path, monkeypatch):
    """Align unequal system sets without a mock calculation or fixed labels."""
    calc_path = tmp_path / "calc"
    out_path = tmp_path / "app"
    models = ["model_a", "model_b", "empty_model"]
    references = {"a": 10.0, "b": 20.0, "c": 30.0, "d": 40.0}
    predictions = {
        ("model_a", "a"): 11.0,
        ("model_a", "b"): 22.0,
        ("model_b", "b"): 23.0,
        ("model_b", "c"): 34.0,
    }

    def stage(model, cas, complete=True):
        directory = calc_path / model
        directory.mkdir(parents=True, exist_ok=True)
        for phase in ("liq", "gas"):
            for suffix in ("xyz", "log"):
                if not complete and phase == "gas" and suffix == "log":
                    continue
                (directory / f"{cas}-{phase}.{suffix}").touch()

    def read(path):
        cas = path.stem.rsplit("-", 1)[0]
        info = {
            prop["reference"]: references[cas] for prop in utils.PROPERTIES.values()
        }
        info.update(exp_temperature=300.0, exp_pressure=1.0, n_molecules=128)
        if cas == "c":
            del info["exp_alpha"]
        return SimpleNamespace(info=info, get_chemical_symbols=lambda: ["C", "H"])

    def analyse_liquid(*, log_file_liq, **kwargs):
        model = log_file_liq.parent.name
        cas = log_file_liq.stem.removesuffix("-liq")
        return dict.fromkeys(utils.PROPERTIES, (predictions[model, cas], 1.0))

    monkeypatch.setattr(utils, "read", read)
    monkeypatch.setattr(utils, "write", lambda path, atoms: path.touch())
    monkeypatch.setattr(utils, "analyse_liquid", analyse_liquid)
    monkeypatch.setattr(utils, "tqdm", None)
    stage("model_a", "b")
    stage("model_a", "a")
    stage("model_b", "c")
    stage("model_b", "b")
    stage("model_b", "d", complete=False)

    info = utils.get_struct_info_thermodynamic_properties(calc_path, out_path)
    assert info["filenames"] == ["a-liq", "b-liq", "c-liq"]
    assert info["elements"] == [["C", "H"]] * 3
    assert json.loads((out_path / "info.json").read_text()) == info

    with pytest.warns(UserWarning, match="Skipping model_b, d-liq"):
        results = utils.analyse_thermodynamic_properties(
            models=models,
            info=info,
            calc_path=calc_path,
            out_path=out_path,
            block_size=2,
            equil_time_ps=0.0,
        )

    density = results["density"]
    assert density["model_a"]["label"] == ["a-liq", "b-liq"]
    assert density["model_a"]["ref"] == [10.0, 20.0]
    assert density["model_b"]["label"] == ["b-liq", "c-liq"]
    assert density["model_b"]["ref"] == [20.0, 30.0]
    assert density["empty_model"]["label"] == []
    assert np.isnan(results["alpha"]["model_b"]["ref"][1])

    aligned = utils._prepare_parity_data(results, "density", models, info["filenames"])
    np.testing.assert_allclose(aligned["ref"], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(aligned["model_a"], [11.0, 22.0, np.nan])
    np.testing.assert_allclose(aligned["model_b"], [np.nan, 23.0, 34.0])
    assert np.all(np.isnan(aligned["empty_model"]))
    getter = utils.get_property_results_factory(models)
    np.testing.assert_allclose(
        getter(results, "density")["model_b"], aligned["model_b"]
    )

    metrics = utils._get_metrics(models, results)
    assert metrics["density_MAE"]["model_a"] == pytest.approx(1.5)
    assert metrics["density_MAE"]["model_b"] == pytest.approx(3.5)
    assert metrics["density_MAZE"]["model_b"] == pytest.approx(3.5)
    assert metrics["alpha_MAE"]["model_b"] == pytest.approx(3.0)
    assert np.isnan(metrics["density_MAE"]["empty_model"])

    # The canonical labels grow and shrink as complete sets are staged or removed.
    stage("model_b", "d")
    grown = utils.get_struct_info_thermodynamic_properties(calc_path, out_path)
    assert grown["filenames"] == ["a-liq", "b-liq", "c-liq", "d-liq"]
    (calc_path / "model_b" / "c-gas.log").unlink()
    shrunk = utils.get_struct_info_thermodynamic_properties(calc_path, out_path)
    assert shrunk["filenames"] == ["a-liq", "b-liq", "d-liq"]


def test_conflicting_references():
    """Never silently compare different references for the same liquid."""
    results = {
        "density": {
            "a": {"label": ["a-liq"], "ref": [10.0], "value": [11.0]},
            "b": {"label": ["a-liq"], "ref": [20.0], "value": [21.0]},
        }
    }
    with pytest.raises(ValueError, match="Inconsistent reference"):
        utils._prepare_parity_data(results, "density", ["a", "b"])


def test_invalid_simulations(tmp_path, monkeypatch):
    """Skip failed simulations, empty logs and invalid metadata."""
    calc_path = tmp_path / "calc"
    out_path = tmp_path / "app"
    models = ["model_a", "model_b"]

    def read(path):
        info = dict.fromkeys(
            (prop["reference"] for prop in utils.PROPERTIES.values()), 1.0
        )
        info.update(exp_temperature=300.0, exp_pressure=1.0, n_molecules=128)

        # Readable configuration with missing experimental temperature
        if path.parent.name == "model_b" and path.stem == "a-liq":
            del info["exp_temperature"]

        return SimpleNamespace(info=info)

    monkeypatch.setattr(utils, "read", read)
    monkeypatch.setattr(utils, "write", lambda path, atoms: path.touch())

    for model in models:
        directory = calc_path / model
        directory.mkdir(parents=True)
        for cas in ("a", "b", "c"):
            for phase in ("liq", "gas"):
                (directory / f"{cas}-{phase}.xyz").touch()
                write_test_log(directory / f"{cas}-{phase}.log", phase)

    # Failed simulation with an otherwise valid log
    (calc_path / "model_a" / "a-liq.failed").touch()

    # Empty log
    (calc_path / "model_a" / "b-liq.log").write_text("")

    with pytest.warns(UserWarning, match="Skipping"):
        results = utils.analyse_thermodynamic_properties(
            models=models,
            info={},
            calc_path=calc_path,
            out_path=out_path,
            block_size=2,
            equil_time_ps=0.0,
        )

    for prop in utils.PROPERTIES:
        assert results[prop]["model_a"]["label"] == ["c-liq"]
        assert results[prop]["model_b"]["label"] == ["b-liq", "c-liq"]

        aligned = utils._prepare_parity_data(
            results, prop, models, ["a-liq", "b-liq", "c-liq"]
        )
        assert np.isnan(aligned["model_b"][0])


def test_md_completion_rate(tmp_path):
    """Test MD completion rates for complete and failed systems."""
    assert np.isnan(utils.md_completion_rate(tmp_path))

    # Both phases completed
    write_test_log(tmp_path / "a-liq.log", "liq")
    write_test_log(tmp_path / "a-gas.log", "gas")
    assert utils.md_completion_rate(tmp_path) == pytest.approx(100.0)

    # Failed liquid simulation with a partial log
    write_test_log(tmp_path / "b-liq.log", "liq")
    write_test_log(tmp_path / "b-gas.log", "gas")
    (tmp_path / "b-liq.failed").touch()
    assert utils.md_completion_rate(tmp_path) == pytest.approx(50.0)

    # Missing precomputed gas simulation
    (tmp_path / "c-gas.failed").touch()
    assert utils.md_completion_rate(tmp_path) == pytest.approx(100.0 / 3)

    # Previously failed simulation successfully restarted
    (tmp_path / "b-liq.failed").unlink()
    assert utils.md_completion_rate(tmp_path) == pytest.approx(200.0 / 3)

    # Empty logs do not constitute completed simulations
    (tmp_path / "c-gas.failed").unlink()
    (tmp_path / "a-liq.log").unlink()
    (tmp_path / "b-liq.log").unlink()
    (tmp_path / "a-gas.log").unlink()
    (tmp_path / "b-gas.log").unlink()
    (tmp_path / "a-liq.log").touch()
    (tmp_path / "a-gas.log").touch()
    assert utils.md_completion_rate(tmp_path) == pytest.approx(0.0)

    # Both phases completed
    write_test_log(tmp_path / "a-liq.log", "liq")
    write_test_log(tmp_path / "a-gas.log", "gas")
    assert utils.md_completion_rate(tmp_path) == pytest.approx(100.0)


def test_precomputed_completion_rate(tmp_path, monkeypatch):
    """Test completion rates when staging precomputed simulations."""
    from ml_peg.calcs.molecular_dynamics.thermodynamic_properties_precomputed import (
        calc_properties as precomputed,
    )

    config_path = tmp_path / "config"
    xyz_path = config_path / "equilibrated_structures_xyz"
    logs_path = tmp_path / "logs"
    out_path = tmp_path / "outputs"

    xyz_path.mkdir(parents=True)
    logs_path.mkdir()

    monkeypatch.setattr(precomputed, "OUT_PATH", out_path)

    for cas in ("a", "b"):
        for phase in ("liq", "gas"):
            (xyz_path / f"{cas}-{phase}.xyz").touch()
            write_test_log(logs_path / f"{cas}-{phase}.log", phase)

    # Simulate a failed gas calculation for molecule a
    (logs_path / "a-gas.log").unlink()

    with pytest.warns(UserWarning, match="Skipping"):
        assert not precomputed.stage_precomputed_results(
            "model", "a", config_path, logs_path
        )

    assert precomputed.stage_precomputed_results("model", "b", config_path, logs_path)

    model_path = out_path / "model"

    assert (model_path / "a-gas.failed").is_file()
    assert not (model_path / "a-liq.log").exists()
    assert utils.md_completion_rate(model_path) == pytest.approx(50.0)

    # Restore the missing simulation and stage again
    write_test_log(logs_path / "a-gas.log", "gas")

    assert precomputed.stage_precomputed_results("model", "a", config_path, logs_path)

    assert not (model_path / "a-gas.failed").exists()
    assert utils.md_completion_rate(model_path) == pytest.approx(100.0)


def test_continue_after_md_failure(tmp_path, monkeypatch):
    """Continue running subsequent systems after an MD failure."""
    from ml_peg.calcs.molecular_dynamics.thermodynamic_properties import (
        calc_thermodynamic_properties as calc,
    )

    xyz_path = tmp_path / "equilibrated_structures_xyz"
    xyz_path.mkdir()

    for cas in ("a", "b"):
        for phase in ("gas", "liq"):
            (xyz_path / f"{cas}-{phase}.xyz").touch()

    model = SimpleNamespace(
        get_calculator=lambda precision: None,
        add_d3_calculator=lambda calculator: calculator,
    )

    attempted = []

    def read(path):
        return SimpleNamespace(
            info={"exp_temperature": 300.0},
            label=path.stem,
        )

    def run_md(atoms, *args, **kwargs):
        attempted.append(atoms.label)
        if atoms.label == "a-gas":
            raise RuntimeError("Artificial MD failure")

    monkeypatch.setattr(calc, "OUT_PATH", tmp_path / "outputs")
    monkeypatch.setattr(calc, "get_config_path", lambda: tmp_path)
    monkeypatch.setattr(calc, "get_available_cas", lambda: ["a", "b"])
    monkeypatch.setattr(calc, "read", read)
    monkeypatch.setattr(calc, "run_md", run_md)

    with (
        pytest.warns(UserWarning, match="Artificial MD failure"),
        pytest.raises(pytest.fail.Exception, match="MD failed for: a-gas"),
    ):
        calc.test_thermodynamic_properties(
            mlip=("model", model),
            cas="all",
            total_md_steps=10,
            traj_interval=1,
            log_interval=1,
        )

    assert attempted == ["a-gas", "a-liq", "b-gas", "b-liq"]


def test_md_completion_rate_header_only(tmp_path):
    """Reject logs without usable MD samples."""
    (tmp_path / "a-liq.log").write_text("Liquid simulation\n")
    (tmp_path / "a-gas.log").write_text("Gas simulation\n")
    assert utils.md_completion_rate(tmp_path) == pytest.approx(0.0)

    write_test_log(tmp_path / "a-liq.log", "liq")
    assert utils.md_completion_rate(tmp_path) == pytest.approx(0.0)

    write_test_log(tmp_path / "a-gas.log", "gas")
    assert utils.md_completion_rate(tmp_path) == pytest.approx(100.0)
