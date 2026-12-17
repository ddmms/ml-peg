"""OC20NEB backend tests without model downloads or a CUDA requirement."""

from __future__ import annotations

from types import SimpleNamespace

from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms, FixBondLength
from ase.io import read, write
from ase.mep import NEBTools
import numpy as np
import pytest

from ml_peg.calcs.nebs.OC20NEB import calc_OC20NEB as oc20
from ml_peg.calcs.nebs.OC20NEB import nvalchemi_neb as gpu


def test_unsupported_model():
    """Never substitute an unrelated model or silently fall back to ASE."""
    with pytest.raises(pytest.skip.Exception, match="mace_mp"):
        gpu.get_calculator(SimpleNamespace(class_name="NequIPCalculator"))


def test_constraints():
    """Only Cartesian fixed atoms are supported."""
    atoms = Atoms("Cu3", constraint=[FixAtoms([2]), FixAtoms([0])])
    assert gpu._fixed_indices(atoms) == (0, 2)
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(ValueError, match="constraint"):
        gpu._fixed_indices(atoms)


def test_band_positions():
    """Validate endpoints and finite results before accepting an update."""
    images = [Atoms("Cu2", constraint=FixAtoms([0])) for _ in range(3)]
    positions = np.zeros((3, 2, 3))
    positions[-1, 0, 0] = 1
    with pytest.raises(ValueError, match="endpoint"):
        gpu._update_images(images, positions)
    positions[-1] = 0
    positions[1] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        gpu._update_images(images, positions)
    positions[1] = 1
    with pytest.raises(ValueError, match="fixed atom"):
        gpu._update_images(images, positions)
    positions[1, 0] = 0
    gpu._update_images(images, positions)
    np.testing.assert_array_equal(images[1].positions, [[0, 0, 0], [1, 1, 1]])


def test_batched_oc20neb(tmp_path, monkeypatch):
    """Run Janus preparation and scoring with a stand-in for the GPU step."""
    pytest.importorskip("torch")
    source = tmp_path / "OC20NEB"
    source.mkdir()
    initial = Atoms(
        "Cu2",
        positions=[[0, 0, 0], [2.2, 0, 0]],
        cell=[10] * 3,
        constraint=FixAtoms([0]),
    )
    final = initial.copy()
    final.positions[1] = [0, 2.2, 0]
    for index in range(4):
        write(source / f"path{index}.xyz", [initial, final])

    batches = []

    def optimize(bands, calculator, fmax):
        batches.append(len(bands))
        assert fmax == 0.05
        for images in bands:
            assert len(images) == 10
            images[3].positions[1, 2] += 0.2

    monkeypatch.setattr(oc20, "MODELS", {"test": object()})
    monkeypatch.setattr(oc20, "OUT_PATH", tmp_path / "outputs")
    monkeypatch.setattr(oc20, "download_s3_data", lambda **_: tmp_path)
    monkeypatch.setattr(gpu, "get_calculator", lambda _: EMT())
    monkeypatch.setattr(gpu, "optimize", optimize)
    oc20.test_oc20neb("test", SimpleNamespace(getoption=lambda _: "nvalchemi"))
    assert batches == [3, 1]
    for index in range(4):
        prefix = oc20.OUT_PATH / "test" / f"path{index}-neb"
        images = read(f"{prefix}-band.extxyz", ":")
        assert len(images) == 10
        assert (oc20.OUT_PATH / f"path{index}-dft.xyz").is_file()
        barrier, delta, force = np.loadtxt(f"{prefix}-results.dat")
        np.testing.assert_allclose(
            [barrier, delta], NEBTools(images).get_barrier(), atol=1e-6
        )
        assert np.isfinite(force)
        assert images[0].info["converged"] == (force < 0.05)


def test_mixed_size_batch(monkeypatch):
    """Exercise the real toolkit batch and masks without a GPU or checkpoint."""
    mep = pytest.importorskip("nvalchemi.dynamics.mep")
    mace = pytest.importorskip("nvalchemi.models.mace")
    import torch

    bands = [
        [
            Atoms("Cu" * n, cell=[10] * 3, constraint=FixAtoms([n - 1]))
            for _ in range(10)
        ]
        for n in (2, 3)
    ]
    model = torch.nn.Linear(1, 1).double()
    calculator = SimpleNamespace(device="cpu", models=[model])

    def make_neb(**kwargs):
        assert kwargs["fixed_atom_indices"] == {0: (1,), 1: (2,)}
        assert kwargs["climbing"].max_climbing_steps == 300
        assert kwargs["climbing"].max_regular_steps == 200
        return SimpleNamespace(run=run)

    def run(batch):
        assert batch.positions.dtype == torch.float64
        assert batch.group_idx.tolist() == [0] * 10 + [1] * 10
        batch.positions[2, 0] = 1
        batch.positions[23, 0] = 2
        return batch

    monkeypatch.setattr(mep, "NEB", make_neb)
    monkeypatch.setattr(mace, "MACEWrapper", lambda model: model)
    gpu.optimize(bands, calculator, 0.05)
    assert bands[0][1].positions[0, 0] == 1
    assert bands[1][1].positions[0, 0] == 2


def test_cuda_oom_retry(monkeypatch):
    """Only retry a multi-path allocation failure, without changing backends."""
    torch = pytest.importorskip("torch")
    calls = []

    def fail_batch(bands, calculator, fmax):
        calls.append(bands)
        if len(bands) > 1 or bands == [3]:
            raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(gpu, "optimize", fail_batch)
    gpu._optimize_batch([1, 2], None, 0.05)
    assert calls == [[1, 2], [1], [2]]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        gpu._optimize_batch([3], None, 0.05)


def test_no_cuda(monkeypatch):
    """An explicit GPU request must never run on CPU."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(pytest.skip.Exception, match="requires CUDA"):
        gpu.get_calculator(SimpleNamespace(class_name="mace_mp"))
