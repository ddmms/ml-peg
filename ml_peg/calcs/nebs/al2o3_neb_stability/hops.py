"""Shared structure and dopant-hop enumeration helpers for Al2O3 NEB stability."""

from __future__ import annotations

from pathlib import Path

from ase.atoms import Atoms
from ase.io import read
from ase.neighborlist import NeighborList, natural_cutoffs

DATA_PATH = Path(__file__).parent / "data"

# Edit these to widen the dopant-hop sweep; each hop is an independent test.
STABILITY_DOPANTS: tuple[str, ...] = ("Y",)
STABILITY_SITES: tuple[int, ...] = (0, 12)  # 0: Al site, 12: O site (MACE-MP-0 paper)
DOPANT_CUTOFF = 2.0  # Å, neighbour-search radius for the dopant (paper value)


def build_supercell(data_path: Path = DATA_PATH) -> Atoms:
    """
    Build the 120-atom alpha-Al2O3 supercell.

    Parameters
    ----------
    data_path
        Directory containing ``al2o3_mp-1143.xyz``.

    Returns
    -------
    ase.atoms.Atoms
        2x2x1 supercell of mp-1143, as in the MACE-MP-0 paper.
    """
    atoms = read(data_path / "al2o3_mp-1143.xyz") * (2, 2, 1)
    atoms.info.update(charge=0, spin=1)
    return atoms


def hop_label(dopant: str, site: int, neighbour: int) -> str:
    """
    Format a canonical label for a dopant hop.

    Parameters
    ----------
    dopant
        Chemical symbol of the dopant.
    site
        Index of the substituted site in the supercell.
    neighbour
        Index of the neighbouring atom to vacate.

    Returns
    -------
    str
        Canonical hop label ``<dopant>_<site>_to_<neighbour>``.
    """
    return f"{dopant}_{site}_to_{neighbour}"


def enumerate_hops(
    dopants: tuple[str, ...] = STABILITY_DOPANTS,
    sites: tuple[int, ...] = STABILITY_SITES,
    cutoff: float = DOPANT_CUTOFF,
    data_path: Path = DATA_PATH,
) -> list[tuple[str, int, int]]:
    """
    Find all in-cell nearest-neighbour hops for each dopant and site.

    Parameters
    ----------
    dopants
        Dopant element symbols.
    sites
        Supercell site indices to substitute.
    cutoff
        Neighbour-search cutoff radius in Å for the dopant site.
    data_path
        Directory containing ``al2o3_mp-1143.xyz``.

    Returns
    -------
    list[tuple[str, int, int]]
        ``(dopant, site, neighbour)`` triples.
    """
    hops: list[tuple[str, int, int]] = []
    for dopant in dopants:
        for site in sites:
            atoms = build_supercell(data_path)
            atoms[site].symbol = dopant
            cutoffs = natural_cutoffs(atoms)
            cutoffs[site] = cutoff
            # bothways: the paper's one-way list missed neighbours below the site index
            nl = NeighborList(cutoffs, self_interaction=False, bothways=True)
            nl.update(atoms)
            for neighbour, offset in zip(*nl.get_neighbors(site), strict=True):
                if not offset.any():  # skip periodic images
                    hops.append((dopant, site, int(neighbour)))
    return hops


def hop_endpoints(
    dopant: str, site: int, neighbour: int, data_path: Path = DATA_PATH
) -> tuple[Atoms, Atoms]:
    """
    Build unrelaxed, index-aligned endpoints for a dopant hop.

    Start: dopant on ``site`` with ``neighbour`` removed. End: dopant moved into the
    vacated ``neighbour`` position.

    Parameters
    ----------
    dopant
        Chemical symbol of the dopant.
    site
        Index of the substituted site in the supercell.
    neighbour
        Index of the neighbouring atom to remove.
    data_path
        Directory containing ``al2o3_mp-1143.xyz``.

    Returns
    -------
    tuple[ase.atoms.Atoms, ase.atoms.Atoms]
        Start and end structures.
    """
    atoms = build_supercell(data_path)
    atoms[site].symbol = dopant
    start = atoms.copy()
    del start[neighbour]
    end = start.copy()
    end.positions[site - (neighbour < site)] = atoms.positions[neighbour]
    return start, end
