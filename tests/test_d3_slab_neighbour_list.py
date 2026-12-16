"""Check torch-dftd's slab neighbour list against its old ASE fallback."""

from __future__ import annotations

import os
import time

from ase.io import read
from ase.units import Bohr
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data

torch = pytest.importorskip("torch")
pytest.importorskip("torch_dftd")


def _slab():
    """Return the copper/water interface, periodic in x and y only."""
    try:
        data_dir = download_s3_data(
            filename="copper_water_interface.zip",
            key="inputs/surfaces/copper_water_interface/copper_water_interface.zip",
        )
    except Exception as exc:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"Benchmark input unavailable: {exc}")
    atoms = read(data_dir / "copper_water_interface" / "init.xyz")
    atoms.pbc = (True, True, False)
    return atoms


def _edges(edge_index, shifts) -> set:
    """Return the (i, j, shift) edges as a set."""
    pairs = np.column_stack([edge_index.T.numpy(), shifts.numpy()])
    return {tuple(pair) for pair in np.rint(pairs).astype(int)}


def test_slab_neighbour_list_matches_ase_fallback():
    """Test torch-dftd's slab neighbour list gives the old ASE pairs, and time both."""
    from torch_dftd.functions.edge_extraction import (
        calc_edge_index,
        calc_neighbor_by_ase,
    )

    atoms = _slab()
    pos = torch.tensor(atoms.positions)
    cell = torch.tensor(atoms.cell.array)
    pbc = torch.tensor(atoms.pbc)
    cutoff = 40.0 * Bohr

    start = time.perf_counter()
    new = calc_edge_index(pos, cell, pbc, cutoff=cutoff, bidirectional=True)
    t_new = time.perf_counter() - start
    start = time.perf_counter()
    old = calc_neighbor_by_ase(pos, cell, pbc, cutoff)
    t_old = time.perf_counter() - start
    print(f"\n{len(atoms)}-atom slab: torch-dftd {t_new:.3f} s, ASE {t_old:.3f} s")

    assert _edges(*new) == _edges(*old)


def test_slab_d3_matches_ase_fallback(monkeypatch):
    """Test slab D3 energy and forces match those from the old ASE fallback."""
    from torch_dftd.functions import edge_extraction
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

    def d3():
        return TorchDFTD3Calculator(
            device="cpu", damping="bj", xc="pbe", dtype=torch.float64, cutoff=40 * Bohr
        )

    atoms = _slab()
    atoms.calc = d3()
    new = atoms.get_potential_energy(), atoms.get_forces()

    def no_pymatgen(*args, **kwargs):
        raise NotImplementedError

    monkeypatch.setattr(edge_extraction, "calc_neighbor_by_pymatgen", no_pymatgen)
    atoms.calc = d3()
    old = atoms.get_potential_energy(), atoms.get_forces()

    assert new[0] == pytest.approx(old[0], abs=1e-5)
    np.testing.assert_allclose(new[1], old[1], rtol=0, atol=1e-5)
