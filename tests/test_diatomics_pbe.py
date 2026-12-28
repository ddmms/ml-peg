"""Tests for the PBE reference metrics of the diatomics benchmark."""

from __future__ import annotations

import json
from types import SimpleNamespace

from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write
import numpy as np
import pandas as pd
import pytest

from ml_peg.analysis.physicality.diatomics import analyse_diatomics
from ml_peg.analysis.physicality.diatomics.analyse_diatomics import (
    PBE_METRICS,
    aggregate_model_metrics,
    bond_length,
    compute_pbe_metrics,
    wall_radius,
)
from ml_peg.calcs.physicality.diatomics import calc_diatomics
from ml_peg.calcs.physicality.diatomics.prepare_reference import reference_curves
from ml_peg.models.models import FairChemCalc


def morse_curve(
    pair: str, distances: np.ndarray, depth: float, r_eq: float
) -> pd.DataFrame:
    """Make a Morse curve of well ``depth`` (eV) at ``r_eq`` (Å), with its force."""
    decay = np.exp(-1.5 * (distances - r_eq))
    return pd.DataFrame(
        {
            "pair": pair,
            "distance": distances,
            "energy": depth * (1 - decay) ** 2 - depth,
            "force_parallel": -2 * depth * 1.5 * (1 - decay) * decay,
            "force_x": 0.0,
            "force_y": 0.0,
        }
    )


def morse_wall(depth: float, r_eq: float, energies: tuple[float, ...]) -> np.ndarray:
    """Get the distances at which a Morse wall is ``energies`` above its minimum."""
    return r_eq - np.log(1 + np.sqrt(np.array(energies) / depth)) / 1.5


CALC_GRID = np.linspace(0.18, 6.0, 100)
REF_GRID = np.geomspace(0.53, 6.0, 50)
REF = morse_curve("O-O", REF_GRID, 5.0, 1.2)
# From the first reference point at most 5 eV above the energy at 6 Å, beyond 0.61 Å
R_START = REF_GRID[REF_GRID > 1.2 - np.log(1 + np.sqrt(2)) / 1.5][0]
COMPARED = np.linspace(R_START, 6, 10_000)
# The reference wall rises 15 eV above the well, reaching three of the wall energies
WALL_ENERGIES = (1, 5, 10)


@pytest.mark.parametrize(
    ("pred", "expected"),
    [
        # Same curve with an energy offset: only interpolation errors
        (
            morse_curve("O-O", CALC_GRID, 5.0, 1.2).assign(
                energy=lambda df: df.energy + 7
            ),
            dict.fromkeys(PBE_METRICS, 0),
        ),
        # Bond 0.1 Å too long and well 1 eV too shallow
        (
            morse_curve("O-O", CALC_GRID, 4.0, 1.3),
            {
                "Bond length error": 0.1,
                "Well depth error": 1.0,
                "Wall distance error": np.mean(
                    np.abs(
                        morse_wall(4.0, 1.3, WALL_ENERGIES)
                        - morse_wall(5.0, 1.2, WALL_ENERGIES)
                    )
                ),
            },
        ),
        # Bond 0.1 Å too short
        (
            morse_curve("O-O", CALC_GRID, 5.0, 1.1),
            {"Bond length error": 0.1, "Well depth error": 0},
        ),
        # Oscillating energy and force errors, compared only beyond the 5 eV cap
        (
            morse_curve("O-O", CALC_GRID, 5.0, 1.2).assign(
                energy=lambda df: df.energy + 0.3 * np.sin(3 * df.distance),
                force_parallel=lambda df: (
                    df.force_parallel - 0.9 * np.cos(3 * df.distance)
                ),
            ),
            {
                "Energy MAE vs PBE": np.mean(
                    np.abs(0.3 * (np.sin(3 * COMPARED) - np.sin(18)))
                ),
                "Force MAE vs PBE": np.mean(np.abs(0.9 * np.cos(3 * COMPARED))),
            },
        ),
        # Wall capped 3 eV above the well: the missed 5 and 10 eV count in full
        (
            morse_curve("O-O", CALC_GRID, 5.0, 1.2).assign(
                energy=lambda df: df.energy.clip(upper=-2)
            ),
            {
                "Bond length error": 0,
                "Wall distance error": morse_wall(5.0, 1.2, (5, 10)).sum() / 3,
            },
        ),
    ],
)
def test_compute_pbe_metrics(pred: pd.DataFrame, expected: dict[str, float]) -> None:
    """Test the metrics against a Morse reference, from shuffled rows."""
    metrics = compute_pbe_metrics(pred.sample(frac=1, random_state=0), REF[::-1])
    for key, value in expected.items():
        # The lowest points on 0.06 Å grids are good to k / 2 * (0.03 Å)² = 0.010 eV for
        # wells of curvature k = 22.5 eV/Å², linearly interpolated forces to 0.009 eV/Å
        atol = 0.011 if key in ("Well depth error", "Force MAE vs PBE") else 6e-3
        assert metrics[key] == pytest.approx(value, abs=atol), key


def test_off_axis_forces_add_to_force_mae() -> None:
    """Test that forces perpendicular to the bond count in full, whatever their sign."""
    pred = morse_curve("O-O", CALC_GRID, 4.0, 1.3)
    metrics = compute_pbe_metrics(pred, REF)
    off_axis = compute_pbe_metrics(pred.assign(force_x=0.3, force_y=-0.4), REF)
    force_mae = metrics.pop("Force MAE vs PBE")
    assert off_axis.pop("Force MAE vs PBE") == pytest.approx(force_mae + 0.7)
    assert off_axis == metrics


def test_force_energy_mismatch() -> None:
    """Test that only forces differing from the energy slope count, by their median."""
    pred = morse_curve("O-O", CALC_GRID, 4.0, 1.3)
    key = "Force-energy mismatch"
    consistent = compute_pbe_metrics(pred, REF)[key]
    assert consistent == pytest.approx(0, abs=2e-3)
    # A constant extra force, and one changing sign, whose errors must not cancel
    shifted = pred.assign(force_parallel=pred["force_parallel"] + 0.3)
    assert compute_pbe_metrics(shifted, REF)[key] == pytest.approx(0.3, abs=2e-3)
    extra = np.where(CALC_GRID > 3, 0.3, -0.3)
    flipped = pred.assign(force_parallel=pred["force_parallel"] + extra)
    assert compute_pbe_metrics(flipped, REF)[key] == pytest.approx(0.3, abs=0.01)
    # An energy jump of 1 eV at the cutoff, over the 5.4 Å from 0.6 Å
    jump = pred.assign(energy=pred["energy"] + (CALC_GRID > 5.99))
    expected = 1 / (6 - CALC_GRID[CALC_GRID <= R_START][-1])
    assert compute_pbe_metrics(jump, REF)[key] == pytest.approx(expected, abs=3e-3)

    # One exploding pair out of three does not decide the average
    pairs = {"H-H": pred, "O-O": shifted, "U-U": pred.assign(force_parallel=1e6)}
    curves = pd.concat([curve.assign(pair=pair) for pair, curve in pairs.items()])
    averages = aggregate_model_metrics(curves, dict.fromkeys(pairs, REF))
    assert averages[key] == pytest.approx(0.3, abs=2e-3)


class OffAxisCalculator(Calculator):
    """Forces with components along and off the bond, failing at short range."""

    implemented_properties = ["energy", "forces"]

    def calculate(
        self, atoms=None, properties=("energy",), system_changes=all_changes
    ) -> None:
        """Set an energy and forces depending on the bond length."""
        super().calculate(atoms, properties, system_changes)
        distance = atoms.get_distance(0, 1)
        if distance < 1:
            raise ValueError("too close")
        force = np.array([distance, -2.0, 3.0])
        self.results = {"energy": 1.0, "forces": np.array([-force, force])}


@pytest.mark.parametrize("checkpoint", ["uma-s-1p2", "uma-s-1p2p1"])
def test_uma_diatomics_element_limit(tmp_path, monkeypatch, checkpoint):
    """Skip unsupported pairs before inference, even for a custom registry name."""
    monkeypatch.setattr(calc_diatomics, "OUT_PATH", tmp_path)
    monkeypatch.setattr(calc_diatomics, "ELEMENTS", ["X", "H", "Es", "Fm", "Og"])
    monkeypatch.setattr(calc_diatomics, "MIN_DISTANCE", 1.0)
    monkeypatch.setattr(calc_diatomics, "N_POINTS", 2)
    model = FairChemCalc(model_name=checkpoint, task_name="omat")
    monkeypatch.setattr(model, "get_calculator", lambda **_: OffAxisCalculator())

    calc_diatomics.run_diatomics("custom", model)

    metadata = json.loads((tmp_path / "custom/metadata.json").read_text())
    assert metadata["supported_pairs"] == ["Es-Es", "Es-H", "H-H"]
    assert not metadata["failed_pairs"]


@pytest.mark.filterwarnings("ignore:Error calculating energy")
@pytest.mark.parametrize(
    "damage", ["missing", "partial", "short", "reversed", "energy", "force"]
)
def test_load_model_data_reads_off_axis_forces(tmp_path, monkeypatch, damage) -> None:
    """Only complete trajectories matching the CSV supply the off-axis forces."""
    monkeypatch.setattr(calc_diatomics, "OUT_PATH", tmp_path)
    monkeypatch.setattr(calc_diatomics, "ELEMENTS", ["H", "O"])
    monkeypatch.setattr(calc_diatomics, "INCLUDE_HETERONUCLEAR", True)
    monkeypatch.setattr(calc_diatomics, "N_POINTS", 4)
    monkeypatch.setattr(analyse_diatomics, "CALC_PATH", tmp_path)
    model = SimpleNamespace(get_calculator=lambda **_: OffAxisCalculator())
    calc_diatomics.run_diatomics("mock", model)

    df = analyse_diatomics.load_model_data("mock")
    assert set(df["pair"]) == {"H-H", "H-O", "O-O"}
    worked = df["energy"].notna()
    assert 0 < worked.sum() < len(df)
    homonuclear = df["pair"] != "H-O"
    forces = df[["force_x", "force_y", "force_parallel"]]
    assert forces[~worked].isna().all(axis=None)
    expected = df.loc[worked & homonuclear, "distance"]
    np.testing.assert_allclose(forces["force_x"][expected.index], expected, atol=1e-8)
    assert (forces["force_y"][expected.index] == -2).all()
    assert (forces["force_parallel"][worked] == 3).all()

    trajectory = tmp_path / "mock/diatomics/O-O.xyz"
    if damage == "missing":
        trajectory.unlink()
    elif damage in {"partial", "short"}:
        lines = trajectory.read_text().splitlines(keepends=True)
        trajectory.write_text("".join(lines[: 3 if damage == "partial" else 8]))
    else:
        frames = read(trajectory, ":")
        if damage == "reversed":
            frames.reverse()
        elif damage == "energy":
            frames[-1].calc.results["energy"] += 1
        else:
            frames[-1].calc.results["forces"][1, 2] += 1
        write(trajectory, frames)
    with pytest.warns(UserWarning, match="No complete O-O trajectory of mock"):
        incomplete = analyse_diatomics.load_model_data("mock")
    columns = ["pair", "distance", "energy", "force_parallel"]
    pd.testing.assert_frame_equal(incomplete[columns], df[columns])
    off_axis = incomplete[["pair", "force_x", "force_y"]]
    has_forces = off_axis.set_index("pair").notna().any(axis=1).groupby("pair").any()
    assert has_forces.to_dict() == {"H-H": True, "H-O": False, "O-O": False}


def test_compute_pbe_metrics_edge_cases() -> None:
    """Test unbound references, the repulsive wall, model failures and short grids."""
    unbound = compute_pbe_metrics(
        morse_curve("He-He", CALC_GRID, 1.0, 3.0),
        morse_curve("He-He", REF_GRID, 0.01, 3.0),
    )
    assert set(unbound) == set(PBE_METRICS) - {"Bond length error", "Well depth error"}
    weakly_bound = compute_pbe_metrics(
        morse_curve("He-He", CALC_GRID, 1.0, 3.0),
        morse_curve("He-He", REF_GRID, 0.1, 3.0),
    )
    # Compared, up to the quadratic fit on reference points 0.15 Å apart near 3 Å
    assert weakly_bound["Bond length error"] == pytest.approx(0, abs=0.05)
    # Well depths shifted by the energies at 6 Å, up to the sampling of the wells
    expected = 0.9 * (1 - np.exp(-4.5)) ** 2
    assert weakly_bound["Well depth error"] == pytest.approx(expected, abs=2e-3)

    # The depth is that of the lowest point: a parabola through it and a spike next to
    # it would overshoot it by over 100 eV
    spiky = morse_curve("O-O", CALC_GRID, 5.0, 1.2)
    spiky.loc[spiky["energy"].idxmin() + 1, "energy"] = 1000.0
    assert compute_pbe_metrics(spiky, REF)["Well depth error"] < 0.05

    # Wall errors more than 5 eV up and failures below the window are ignored
    pred = morse_curve("O-O", CALC_GRID, 5.0, 1.2)
    pred.loc[pred["distance"] < 0.59, "energy"] += 50
    pred.loc[0, ["energy", "force_parallel"]] = np.nan
    metrics = compute_pbe_metrics(pred, REF)
    assert metrics["Energy MAE vs PBE"] < 5e-3
    # The wall energies are all reached above the failure, which is then ignored too
    assert metrics["Wall distance error"] < 5e-3

    # A wall that is only reached past a failure is missing
    flat = morse_curve("O-O", CALC_GRID, 5.0, 1.2)
    flat["energy"] = flat["energy"].clip(upper=-2)
    flat.loc[flat["distance"] < 0.4, "energy"] = 100.0
    complete = compute_pbe_metrics(flat, REF)["Wall distance error"]
    flat.loc[flat["distance"].sub(0.5).abs().idxmin(), "energy"] = np.nan
    missed = morse_wall(5.0, 1.2, (5, 10)).sum() / 3
    failed = compute_pbe_metrics(flat, REF)["Wall distance error"]
    assert failed == pytest.approx(missed, abs=5e-3)
    assert complete < failed - 0.1

    # A hole below the window is not mistaken for the well
    hole = morse_curve("O-O", CALC_GRID, 5.0, 1.2)
    hole.loc[hole["distance"] < 0.35, "energy"] = -100.0
    assert compute_pbe_metrics(hole, REF)["Wall distance error"] < 5e-3


@pytest.mark.parametrize(
    ("energies", "expected"),
    [
        ((np.linspace(0, 2, 9) - 1.234) ** 2 - 3, 1.234),
        (np.linspace(2, 0, 9), 2),
    ],
)
def test_bond_length(energies: np.ndarray, expected: float) -> None:
    """Test the fitted minimum and its fallback to the lowest point."""
    assert bond_length(np.linspace(0, 2, 9), energies) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("energies", "energy", "expected"),
    [
        ([0, 4, 8], 2, 1.5),
        ([0, 4, 8], 4, 1.0),
        ([0, 4, 8], 6, 0.5),
        ([0, 4, 8], 9, np.nan),  # never reached
        ([0, -6, 8], 5, np.nan),  # first falls into a hole
        ([0, -2, 8], 5, 0.3),  # a shallower dip is no hole at this energy
    ],
)
def test_wall_radius(energies: list[float], energy: float, expected: float) -> None:
    """Test the interpolated wall position and energies without a wall."""
    radius = wall_radius(np.array([2.0, 1, 0]), np.array(energies, dtype=float), energy)
    assert radius == pytest.approx(expected, nan_ok=True)


def test_aggregate_model_metrics_averages_pbe_over_reference_pairs() -> None:
    """Test that pairs without a PBE reference do not dilute the PBE metrics."""
    pred = pd.concat(
        [
            morse_curve("O-O", CALC_GRID, 4.0, 1.3),
            morse_curve("H-O", CALC_GRID, 4.0, 1.0),
        ]
    )
    reference = {"O-O": REF}
    metrics = aggregate_model_metrics(pred, reference)
    assert metrics["Bond length error"] == pytest.approx(0.1, abs=5e-3)
    assert metrics["Force flips"] == 1


GOOD = morse_curve("O-O", CALC_GRID, 4.0, 1.3)


@pytest.mark.parametrize(
    "failed",
    [
        GOOD.iloc[:-1],  # ends before 6 Å
        GOOD.iloc[:2],  # too short even for the metrics without a reference
        GOOD[GOOD["distance"] > 0.62],  # starts inside the window
        GOOD.assign(energy=GOOD["energy"].where(GOOD.index != 40)),
        GOOD.assign(force_parallel=GOOD["force_parallel"].where(GOOD.index != 40)),
        GOOD.assign(force_x=np.nan, force_y=np.nan),
    ],
    ids=[
        "truncated",
        "two_points",
        "late_start",
        "energy_failed",
        "force_failed",
        "no_trajectory",
    ],
)
def test_aggregate_model_metrics_propagates_failed_pairs(failed: pd.DataFrame) -> None:
    """Test that a failed pair makes the PBE metrics NaN instead of being dropped."""
    reference = {pair: REF.assign(pair=pair) for pair in ("H-H", "O-O", "U-U")}
    working = GOOD.assign(pair="H-H")
    # A model without any energy for an element does not support it
    unsupported = GOOD.assign(pair="U-U", energy=np.nan, force_parallel=np.nan)
    expected = aggregate_model_metrics(working, reference)
    assert np.isfinite(list(expected.values())).all()
    metrics = aggregate_model_metrics(pd.concat([working, unsupported]), reference)
    assert {key: metrics[key] for key in PBE_METRICS} == {
        key: expected[key] for key in PBE_METRICS
    }

    metrics = aggregate_model_metrics(pd.concat([working, failed]), reference)
    assert np.isnan([metrics[key] for key in PBE_METRICS]).all()
    assert metrics["Energy minima"] == 1  # the other metrics are still reported

    # Wells are not compared for a pair PBE does not bind, so can't fail there
    reference["O-O"] = morse_curve("O-O", REF_GRID, 0.01, 1.3)
    metrics = aggregate_model_metrics(pd.concat([working, failed]), reference)
    assert metrics["Bond length error"] == expected["Bond length error"]
    assert metrics["Well depth error"] == expected["Well depth error"]
    assert np.isnan(metrics["Energy MAE vs PBE"])


def test_reference_curves() -> None:
    """Test conversion of the reference forces to the force along the bond."""
    curves = {
        "H-H": {
            "distances": [0.5, 1.0],
            "energies": [1.0, -4.0],
            "forces": [[[-9.0, 0, 0], [9.0, 0, 0]], [[0.5, 0, 0], [-0.5, 0, 0]]],
        }
    }
    pd.testing.assert_frame_equal(
        reference_curves(curves),
        pd.DataFrame(
            {
                "pair": ["H-H", "H-H"],
                "distance": [0.5, 1.0],
                "energy": [1.0, -4.0],
                "force_parallel": [9.0, -0.5],
            }
        ),
    )


@pytest.mark.parametrize("module", [calc_diatomics, analyse_diatomics])
def test_diatomics_suites(module):
    """Every suite that runs the calculations must collect their metrics too."""
    marks = module.test_diatomics.pytestmark
    suites = {
        suite for mark in marks if mark.name == "test_suite" for suite in mark.args
    }
    assert suites == {"mace-multihead", "mace-mp", "matbench-discovery"}


@pytest.mark.parametrize("with_mock", [False, True])
def test_diatomics_element_filter(tmp_path, monkeypatch, with_mock):
    """The app uses calculated pairs even when --no-run-mock skips mock output."""
    monkeypatch.setattr(analyse_diatomics, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analyse_diatomics, "OUT_PATH", tmp_path)
    if with_mock:
        (tmp_path / "mock").mkdir()
        (tmp_path / "mock/metadata.json").write_text(
            '{"supported_pairs":["H-H","H-O"]}'
        )
    data = {"model": pd.DataFrame({"pair": ["H-O", "H-O", "O-O"]})}
    analyse_diatomics.write_pair_info(data)
    expected = [["H", "O"], ["O", "O"]]
    if with_mock:
        expected.insert(0, ["H", "H"])
    assert json.loads((tmp_path / "info.json").read_text())["elements"] == expected
