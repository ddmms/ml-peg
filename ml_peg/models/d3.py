"""TorchDFTD3 calculator with a matscipy neighbour list for slabs."""

from __future__ import annotations

from matscipy.neighbours import neighbour_list
import numpy as np
import torch
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator


class SlabNeighbourListD3Calculator(TorchDFTD3Calculator):
    """
    TorchDFTD3Calculator that builds slab neighbour lists with matscipy.

    torch-dftd falls back to the slow ASE neighbour list for slabs periodic in x and y,
    so the same ``(i, j, S)`` edges are built with matscipy instead.
    """

    def _calc_edge_index(
        self,
        pos: torch.Tensor,
        cell: torch.Tensor | None = None,
        pbc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get bidirectional atom pairs and their integer cell shifts.

        Parameters
        ----------
        pos
            Atomic positions, in Å.
        cell
            Cell vectors, in Å, or ``None`` for non-periodic systems.
        pbc
            Periodic boundary conditions along each cell vector.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Edge indices, shape ``(2, n_edges)``, and the number of cell vectors
            crossed by each edge, shape ``(n_edges, 3)``.
        """
        # Only slabs periodic in x and y use matscipy; the rest is torch-dftd's
        if (
            cell is None
            or pbc is None
            or pbc.tolist() != [True, True, False]
            or not self.bidirectional
            or len(pos) == 0
            or abs(torch.linalg.det(cell.double())) < 1e-12
        ):
            return super()._calc_edge_index(pos, cell, pbc)

        positions = pos.detach().cpu().numpy().astype(np.float64)
        cell_array = cell.detach().cpu().numpy().astype(np.float64)
        i, j, shifts = neighbour_list(
            "ijS",
            positions=positions,
            cell=cell_array,
            pbc=pbc.detach().cpu().numpy().astype(bool),
            cutoff=float(self.cutoff),
        )
        # matscipy keeps pairs at exactly the cutoff; ASE's fallback does not
        vectors = positions[j] - positions[i] + shifts @ cell_array
        keep = np.linalg.norm(vectors, axis=1) < self.cutoff
        i, j, shifts = i[keep], j[keep], shifts[keep]
        edge_index = torch.tensor(np.stack([i, j]), dtype=torch.long, device=pos.device)
        return edge_index, torch.tensor(shifts, dtype=pos.dtype, device=pos.device)
