"""Tests for the D3 calculator's slab neighbour list."""

from __future__ import annotations

import os

from ase.build import bulk, fcc111, molecule
from ase.calculators.mixing import SumCalculator
from ase.io import read
from ase.units import Bohr
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models.models import SumCalc

pytest.importorskip("torch")
pytest.importorskip("torch_dftd")


def _slab(outside: bool = False):
    """Return a rattled Cu(111) slab with a water molecule, periodic in x and y."""
    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=6.0)
    water = molecule("H2O")
    water.translate(atoms.positions[-1] + [0.0, 0.0, 3.0])
    if outside:
        water.translate([0.0, 0.0, atoms.cell[2, 2]])
    atoms += water
    atoms.rattle(0.05, seed=0)
    return atoms


def _slab_outside():
    """Return the slab with the water above the cell, along the non-periodic axis."""
    return _slab(outside=True)


def _bulk():
    """Return a rattled, fully periodic, non-orthogonal Cu cell."""
    atoms = bulk("Cu", "fcc", a=3.6).repeat((2, 1, 1))
    atoms.rattle(0.05, seed=1)
    return atoms


def _wire():
    """Return the slab periodic along z only, which keeps torch-dftd's fallback."""
    atoms = _slab()
    atoms.pbc = (False, False, True)
    return atoms


def _molecule():
    """Return benzene, which covers the non-periodic fallback."""
    return molecule("C6H6")


@pytest.fixture
def matscipy_calls(monkeypatch):
    """Record calls to matscipy's neighbour list from the D3 calculator."""
    from ml_peg.models import d3

    calls = []
    original = d3.neighbour_list

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(d3, "neighbour_list", spy)
    return calls


def _is_slab(atoms) -> bool:
    """Return whether the cell is periodic in x and y only."""
    return atoms.pbc.tolist() == [True, True, False]


def _assert_d3_matches_torch_dftd(atoms, dtype: str = "float32") -> None:
    """Assert ML-PEG's D3 matches torch-dftd, exactly unless a slab."""
    import torch
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

    plain = TorchDFTD3Calculator(
        device="cpu",
        damping="bj",
        xc="pbe",
        dtype=getattr(torch, dtype),
        cutoff=40.0 * Bohr,
    )
    results = []
    for calc in (
        SumCalculator([plain]),
        SumCalc(dispersion_kwargs={"dtype": dtype}).add_d3_calculator([]),
    ):
        atoms.calc = calc
        results.append((atoms.get_potential_energy(), atoms.get_forces()))

    atol = 1e-5 if _is_slab(atoms) else 0.0
    for ref, value in zip(*results, strict=True):
        np.testing.assert_allclose(value, ref, rtol=0, atol=atol)


@pytest.mark.parametrize("make_atoms", [_slab, _slab_outside])
def test_d3_slab_edges_match_torch_dftd(make_atoms, matscipy_calls):
    """Test the matscipy neighbour list matches torch-dftd's ASE fallback."""
    import torch
    from torch_dftd.functions.edge_extraction import calc_edge_index

    from ml_peg.models.d3 import SlabNeighbourListD3Calculator

    atoms = make_atoms()
    pos = torch.tensor(atoms.positions)
    cell = torch.tensor(atoms.cell.array)
    pbc = torch.tensor(atoms.pbc)

    calc = SlabNeighbourListD3Calculator(cutoff=8.0, dtype=torch.float64)
    edges = []
    for edge_index, shifts in (
        calc_edge_index(pos, cell, pbc, cutoff=8.0, bidirectional=True),
        calc._calc_edge_index(pos, cell, pbc),
    ):
        pairs = np.column_stack([edge_index.T.numpy(), shifts.numpy()])
        edges.append({tuple(pair) for pair in np.rint(pairs).astype(int)})
        assert len(edges[-1]) == len(pairs)

    assert matscipy_calls
    assert edges[0] == edges[1]


def test_d3_slab_edges_exclude_cutoff(matscipy_calls):
    """Test slab pairs exactly at the cutoff are dropped, as in torch-dftd."""
    import torch
    from torch_dftd.functions.edge_extraction import calc_edge_index

    from ml_peg.models.d3 import SlabNeighbourListD3Calculator

    # matscipy alone keeps both 3 Å pairs in this skewed cell; ASE keeps neither
    pos = torch.tensor([[5.0, 5.0, 5.0], [8.0, 5.0, 5.0]], dtype=torch.float64)
    cell = torch.tensor([[10.0, 0.0, 0.0], [3.0, 10.0, 0.0], [2.0, 1.0, 20.0]])
    pbc = torch.tensor([True, True, False])

    calc = SlabNeighbourListD3Calculator(cutoff=3.0, dtype=torch.float64)
    edge_index, _ = calc._calc_edge_index(pos, cell.double(), pbc)
    ref_index, _ = calc_edge_index(
        pos, cell.double(), pbc, cutoff=3.0, bidirectional=True
    )

    assert matscipy_calls
    assert edge_index.shape[1] == ref_index.shape[1] == 0


@pytest.mark.parametrize("make_atoms", [_slab, _slab_outside, _wire, _bulk, _molecule])
def test_d3_matches_torch_dftd(make_atoms, matscipy_calls):
    """Test D3 matches torch-dftd, exactly unless the cell is a slab."""
    atoms = make_atoms()
    _assert_d3_matches_torch_dftd(atoms)
    assert bool(matscipy_calls) == _is_slab(atoms)


def _download(key: str, filename: str):
    """Download benchmark inputs as the calcs do; skip offline, but fail in CI."""
    try:
        return download_s3_data(key=key, filename=filename)
    except Exception as exc:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"Cannot download {key}: {exc}")


def _wiggle150():
    """Return all 153 Wiggle150 molecules, as read by calc_Wiggle150."""
    data_dir = _download(
        "inputs/molecular/Wiggle150/Wiggle150.zip", "Wiggle150.zip.zip"
    )
    return read(data_dir / "wiggle150-structures" / "ct5c00015_si_003.xyz", ":")


def _copper_water():
    """Return the 615-atom Cu(111)/water slab of calc_copper_water_interface."""
    data_dir = _download(
        "inputs/surfaces/copper_water_interface/copper_water_interface.zip",
        "copper_water_interface.zip",
    )
    atoms = read(data_dir / "copper_water_interface" / "init.xyz")
    atoms.pbc = (True, True, False)
    return [atoms]


def _x23():
    """Return the X23 crystals of calc_X23 with triclinic, hexagonal and bcc cells."""
    data_dir = _download("inputs/molecular_crystal/X23/X23.zip", "lattice_energy.zip")
    systems = ("10_ethylcarbamate", "18_triazine", "22_hexamine")
    return [
        read(data_dir / "lattice_energy" / system / "POSCAR_solid", format="vasp")
        for system in systems
    ]


@pytest.mark.parametrize("load", [_wiggle150, _copper_water, _x23])
def test_d3_matches_torch_dftd_on_benchmarks(load, matscipy_calls):
    """Test D3 matches torch-dftd on benchmark inputs, in float64."""
    structures = load()
    for atoms in structures:
        _assert_d3_matches_torch_dftd(atoms, "float64")

    assert bool(matscipy_calls) == _is_slab(structures[0])
