"""
Package the Al2O3 dopant NEB reference data from the MACE-MP paper.

The reference set is the 152 CASTEP PBE single points reported in the MACE-MP paper
(Batatia et al., "A foundation model for atomistic materials chemistry", Al2O3
elemental defects section: force-component RMSE of 0.35 eV/Å across 152 structures
for MACE-MP-0b3).

Provenance (https://github.com/stenczelt/MACE-MP-work, commit ba9ac8c, directory
``A14_alumina/mp-0b3``):

* NEB paths: ``neb/run.py`` -> ``mmp_analysis/neb.py:al2o3_neb``; MACE-MP-0b3 medium
  (float64), 2x2x1 supercell of mp-1143, dopant on Al site 0 or O site 12, vacancy
  hop to an in-cell neighbour, both endpoints relaxed, 51 images, linear
  interpolation, ASE NEB to ``fmax=0.3`` eV/Å (at most 100 steps).
* DFT: ``castep-eval/generate_input_NEBs.py``; images 0, 10, ..., 50 and the
  highest-energy image of 22 paths. CASTEP PBE, spin-polarised, EDFT, 520 eV cutoff,
  0.05 1/Å k-point spacing, 0.05 eV smearing. CASTEP reorders atoms on output, so each
  frame is self-consistent (positions and forces in CASTEP order) but not
  index-aligned with the original NEB band.

Usage::

    python build_reference.py <MACE-MP-work>/A14_alumina/mp-0b3/castep-eval/xyz-results

writes ``al2o3_defects/mace_mp_0b3_paths_castep.extxyz`` and ``al2o3_defects.zip``
in the current directory, ready for upload to
``inputs/nebs/al2o3_defects/al2o3_defects.zip``.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import zipfile

from ase.io import read, write
import numpy as np

N_FRAMES = 152
N_PATHS = 22
OUT_DIR = Path("al2o3_defects")
OUT_FILE = "mace_mp_0b3_paths_castep.extxyz"
NAME_RE = re.compile(r"images_(?P<label>[A-Za-z]+_\d+_to_\d+)_(?P<index>\d+)\.xyz")


def build(xyz_dir: Path) -> list:
    """
    Read the CASTEP frames and label them by NEB path and image index.

    Parameters
    ----------
    xyz_dir
        Directory with ``images_<label>_<index>.xyz`` CASTEP results.

    Returns
    -------
    list[ase.atoms.Atoms]
        Frames sorted by path label and image index.
    """
    frames = []
    for path in xyz_dir.glob("images_*.xyz"):
        match = NAME_RE.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected file name: {path.name}")
        atoms = read(path)
        forces = atoms.arrays["CASTEP_forces"]
        if (
            not np.isfinite(atoms.info["CASTEP_energy"])
            or not np.isfinite(forces).all()
        ):
            raise ValueError(f"Non-finite CASTEP result in {path.name}")
        atoms.info["NEB_label"] = match["label"]
        atoms.info["NEB_index"] = int(match["index"])
        frames.append(atoms)

    frames.sort(key=lambda at: (at.info["NEB_label"], at.info["NEB_index"]))
    n_paths = len({at.info["NEB_label"] for at in frames})
    if (len(frames), n_paths) != (N_FRAMES, N_PATHS):
        raise ValueError(
            f"Expected {N_FRAMES} frames on {N_PATHS} paths, "
            f"found {len(frames)} on {n_paths}"
        )
    return frames


def main() -> None:
    """Build the reference extxyz and zip archive."""
    frames = build(Path(sys.argv[1]))
    OUT_DIR.mkdir(exist_ok=True)
    write(OUT_DIR / OUT_FILE, frames)
    with zipfile.ZipFile("al2o3_defects.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(OUT_DIR / OUT_FILE)
    print(f"Wrote {len(frames)} frames to {OUT_DIR / OUT_FILE} and al2o3_defects.zip")


if __name__ == "__main__":
    main()
