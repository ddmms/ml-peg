"""Test OC20NEB reaction-level resume without running a GPU calculation."""

from __future__ import annotations

from types import SimpleNamespace

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
import numpy as np
import pytest

from ml_peg.analysis.nebs.OC20NEB import analyse_OC20NEB as analysis
from ml_peg.calcs.nebs.OC20NEB import calc_OC20NEB as oc20


def test_resume_reactions(tmp_path, monkeypatch):
    """Reuse complete paths and retry only missing, invalid or stale reactions."""
    inputs = tmp_path / "OC20NEB"
    inputs.mkdir()
    out = tmp_path / "outputs"
    atoms = Atoms("Cu")
    model = SimpleNamespace(get_calculator=lambda **kwargs: None)
    monkeypatch.setattr(oc20, "OUT_PATH", out)
    monkeypatch.setattr(oc20, "MODELS", {"test": model})
    monkeypatch.setattr(oc20, "download_s3_data", lambda **kwargs: tmp_path)
    calls = []

    def fake_neb(file_prefix, **kwargs):
        calls.append(file_prefix.name)
        file_prefix.parent.mkdir(parents=True, exist_ok=True)
        assert not kwargs["write_results"]
        write(f"{file_prefix}-neb-band.extxyz", [atoms] * 10)
        return SimpleNamespace(
            run=lambda **kwargs: None,
            neb=SimpleNamespace(get_forces=lambda: atoms.positions + 1),
            results={"barrier": 1, "delta_E": 0},
            results_file=file_prefix.parent / f"{file_prefix.name}-neb-results.dat",
        )

    monkeypatch.setattr(oc20, "NEB", fake_neb)

    def run(resume=True):
        calls.clear()
        oc20.test_oc20neb("test", SimpleNamespace(getoption=lambda _: resume))
        return set(calls)

    names = {"finished", "failed", "partial", "missing", "truncated", "broken", "ref"}
    for name in names:
        write(inputs / f"{name}.xyz", [atoms] * 10)
    assert run() == names
    with pytest.raises(pytest.skip.Exception, match="already completed"):
        run()

    folder = out / "test"
    for name, row in [("failed", "nan nan nan"), ("partial", "1 2")]:
        result = folder / f"{name}-neb-results.dat"
        header = result.read_text().splitlines()[0]
        result.write_text(f"{header}\n{row}\n")
    (out / "missing-dft.xyz").unlink()
    write(folder / "truncated-neb-band.extxyz", [atoms] * 2)
    (folder / "broken-neb-band.extxyz").write_text("1\n")
    write(out / "ref-dft.xyz", [atoms] * 2)
    assert run() == names - {"finished"}

    (out / "ref-dft.xyz").write_text("1\n\nQq 0 0 0\n")
    assert run() == {"ref"}

    monkeypatch.setattr(oc20, "CALC_VERSION", oc20.CALC_VERSION + 1)
    assert run() == names
    monkeypatch.setattr(oc20, "model_config", lambda _: {"config_sha256": "different"})
    assert run() == names
    assert run(resume=False) == names


@pytest.fixture
def reaction_outputs(tmp_path, monkeypatch):
    """Write two complete reactions for analysis."""
    monkeypatch.setattr(analysis, "N_REACTIONS", 2)
    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analysis, "OUT_PATH", tmp_path / "assets")
    monkeypatch.setattr(analysis, "MODELS", ["test"])
    folder = tmp_path / "test"
    folder.mkdir()
    atoms = Atoms("Cu", info={"DFT_energy": 0.0})
    atoms.calc = SinglePointCalculator(atoms, energy=0.0)
    for name in ("a", "b"):
        write(tmp_path / f"{name}-dft.xyz", [atoms] * 10)
        write(folder / f"{name}-neb-band.extxyz", [atoms] * 10)
        (folder / f"{name}-neb-results.dat").write_text("# results\n1 0 0.01\n")

    return folder


@pytest.mark.parametrize("missing_reference", [False, True])
def test_interrupted_analysis(reaction_outputs, missing_reference):
    """Withhold scores after an interrupted first run or rerun."""
    complete = analysis.oc20neb_stats.__wrapped__()["test"]
    assert complete["metrics"]["all_barrier"]["mae"] == 1
    (reaction_outputs / "b-neb-results.dat").unlink()
    if missing_reference:
        (reaction_outputs.parent / "b-dft.xyz").unlink()
    partial = analysis.oc20neb_stats.__wrapped__()["test"]
    assert partial["metrics"]["all_barrier"]["mae"] is None
    assert np.isnan(partial["unconverged"])


@pytest.mark.parametrize("force", [np.nan, analysis.FMAX])
def test_unconverged_percentage(reaction_outputs, force):
    """Failed and threshold reactions count as unconverged in both views."""
    (reaction_outputs / "b-neb-results.dat").write_text(f"# results\n1 0 {force}\n")
    stats = analysis.oc20neb_stats.__wrapped__()["test"]
    points = stats["metrics"]["converged_barrier"]["points"]
    assert [point["id"] for point in points] == ["a"]
    assert stats["unconverged"] == 50
