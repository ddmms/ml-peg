"""Tests for the opt-in fast D3 calculator."""

from __future__ import annotations

from ase.build import bulk, fcc111, molecule
import numpy as np
import pytest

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


def _molecule():
    """Return benzene, which covers the non-periodic fallback."""
    return molecule("C6H6")


@pytest.fixture
def matscipy_calls(monkeypatch):
    """Record calls to matscipy's neighbour list from the fast D3 calculator."""
    from ml_peg.models import fast_d3

    calls = []
    original = fast_d3.neighbour_list

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(fast_d3, "neighbour_list", spy)
    return calls


@pytest.mark.parametrize("make_atoms", [_slab, _slab_outside, _bulk])
def test_fast_d3_edges_match_torch_dftd(make_atoms, matscipy_calls):
    """Test the matscipy neighbour list matches torch-dftd's own."""
    import torch
    from torch_dftd.functions.edge_extraction import calc_edge_index

    from ml_peg.models.fast_d3 import FastTorchDFTD3Calculator

    atoms = make_atoms()
    pos = torch.tensor(atoms.positions)
    cell = torch.tensor(atoms.cell.array)
    pbc = torch.tensor(atoms.pbc)

    fast = FastTorchDFTD3Calculator(cutoff=8.0, dtype=torch.float64)
    edges = []
    for edge_index, shifts in (
        calc_edge_index(pos, cell, pbc, cutoff=8.0, bidirectional=True),
        fast._calc_edge_index(pos, cell, pbc),
    ):
        pairs = np.column_stack([edge_index.T.numpy(), shifts.numpy()])
        edges.append({tuple(pair) for pair in np.rint(pairs).astype(int)})
        assert len(edges[-1]) == len(pairs)

    assert matscipy_calls
    assert edges[0] == edges[1]


@pytest.mark.parametrize("make_atoms", [_slab, _slab_outside, _bulk, _molecule])
def test_fast_d3_matches_default(make_atoms, matscipy_calls):
    """Test fast and default D3 give the same energy and forces on the CPU."""
    model = SumCalc(dispersion_kwargs={"device": "cpu"})
    results = []
    for fast in (False, True):
        atoms = make_atoms()
        atoms.calc = model.add_d3_calculator([], fast=fast)
        results.append((atoms.get_potential_energy(), atoms.get_forces()))

    assert bool(matscipy_calls) == any(make_atoms().pbc)
    assert results[1][0] == pytest.approx(results[0][0], abs=1e-5)
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=0, atol=1e-5)
