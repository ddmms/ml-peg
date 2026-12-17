"""ASE adapter for NVIDIA ALCHEMI's real-space D3(BJ) kernels."""

from __future__ import annotations

from dataclasses import dataclass

from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from ase.units import Bohr, Hartree


@dataclass(kw_only=True, eq=False)
class NvalchemiD3(Calculator):
    """Evaluate pairwise D3(BJ) on CUDA with torch-dftd's reference tables."""

    xc: str
    cutoff: float
    device: str
    dtype: str
    damping: str
    implemented_properties = ("energy", "free_energy", "forces", "stress")

    def __post_init__(self):
        """Load the CUDA kernels and transfer the reference tables once."""
        super().__init__()
        if self.device != "cuda" or self.dtype != "float32" or self.damping != "bj":
            raise ValueError(
                "nvalchemi requires device=cuda, dtype=float32 and damping=bj"
            )
        # The kernel uses one list for both coordination and dispersion. The
        # torch-dftd coordination cutoff is capped at 40 Bohr.
        if not 0 < self.cutoff <= 40 * Bohr:
            raise ValueError("nvalchemi requires a positive cutoff up to 40 Bohr")
        try:
            from nvalchemiops.torch.interactions.dispersion import dftd3
            from nvalchemiops.torch.neighbors import neighbor_list
            import torch
            from torch_dftd.dftd3_xc_params import get_dftd3_default_params
            from torch_dftd.nn.dftd3_module import DFTD3Module
        except ImportError as exc:
            raise ImportError(
                "Install --extra d3 --group nvalchemi for NVIDIA D3"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("nvalchemi D3 requires an available CUDA device")
        self._dftd3 = dftd3
        self._neighbors = neighbor_list

        # Map the functional's BJ damping and scaling parameters to ALCHEMI names.
        params = get_dftd3_default_params(self.damping, self.xc)
        self.params = {
            "a1": params["rs6"],
            "a2": params["rs18"],
            "s6": params["s6"],
            "s8": params["s18"],
        }

        # ALCHEMI requires explicit reference data. Reuse torch-dftd's tables
        # so both backends interpolate C6 from the same coordination numbers.
        tables = DFTD3Module(params).to(self.device)
        # torch-dftd stores (C6, CN_i, CN_j). ALCHEMI gets CN_j by symmetry.
        self.tables = {
            "rcov": tables.rcov,  # Covalent radii for coordination numbers.
            "r4r2": tables.r2r4,  # Atomic factors for deriving C8 from C6.
            # Missing C6 entries are -1 in torch-dftd and 0 in ALCHEMI.
            "c6ab": tables.c6ab[..., 0].clamp_min(0).contiguous(),
            "cn_ref": tables.c6ab[..., 1].contiguous(),
        }

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        """
        Compute the D3 correction and convert atomic units to ASE units.

        Parameters
        ----------
        atoms
            Structure to evaluate.
        properties
            Requested ASE properties.
        system_changes
            Changes since the last evaluation.
        """
        import torch

        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        if atoms.numbers.min() < 1 or atoms.numbers.max() >= len(self.tables["rcov"]):
            raise ValueError("nvalchemi D3 requires atomic numbers from 1 to 94")
        periodic = atoms.pbc.any()
        # ALCHEMI 0.3 wraps every axis. For mixed PBC, let ASE wrap only
        # periodic axes and use those same coordinates for neighbours and D3.
        mixed_pbc = periodic and not atoms.pbc.all()
        positions = atoms.get_positions(wrap=True) if mixed_pbc else atoms.positions
        pos = torch.as_tensor(positions, dtype=torch.float32, device=self.device)
        numbers = torch.as_tensor(atoms.numbers, dtype=torch.int32, device=self.device)
        cell = pbc = None
        if periodic:
            cell = torch.as_tensor(
                atoms.cell.complete().array[None], dtype=pos.dtype, device=self.device
            )
            pbc = torch.as_tensor(atoms.pbc, device=self.device)
        # Find neighbours in ASE units (Å). Only the D3 kernel needs Bohr.
        max_neighbors = None if periodic else len(atoms)
        while True:
            indices, counts, *shifts = self._neighbors(
                pos,
                cutoff=self.cutoff,
                cell=cell,
                pbc=pbc,
                method="naive",
                wrap_positions=not mixed_pbc,
                fill_value=len(atoms),
                max_neighbors=max_neighbors,
            )
            required = counts.max().item()
            if required <= indices.shape[1]:
                break
            # The periodic estimate can be too small for dense cells. Retry once
            # with the full count, never passing a truncated matrix to D3.
            if max_neighbors is not None:
                raise RuntimeError("nvalchemi D3 neighbour matrix overflow")
            max_neighbors = required
            del indices, shifts
        result = self._dftd3(
            pos / Bohr,
            numbers,
            **self.params,
            d3_params=self.tables,
            cell=cell / Bohr if periodic else None,
            neighbor_matrix=indices,
            neighbor_matrix_shifts=shifts[0] if periodic else None,
            fill_value=len(atoms),
            compute_virial=bool(periodic),
        )
        energy = result[0].item() * Hartree
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": result[1].cpu().numpy() * (Hartree / Bohr),
        }
        if periodic and atoms.cell.rank == 3:
            # ASE stress is the negative virial per unit volume, in eV/Å³.
            virial = result[3].cpu().numpy().reshape(3, 3)
            self.results["stress"] = full_3x3_to_voigt_6_stress(
                -virial * Hartree / atoms.get_volume()
            )
