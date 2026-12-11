"""
Build the PBE reference archive for the diatomics benchmark.

The reference curves of the homonuclear diatomics H2 to U2 were computed with VASP
(PBE, 15 Å box, up to 50 separations from 0.8 covalent radii to 6 Å, lowest energy over
constrained spin states) for Matbench Discovery (Riebesell et al.). The DFT setup is
described at https://github.com/janosh/matbench-discovery in
``site/src/lib/diatomics-dft.readme.md``.

The archive is hosted on the ML-PEG S3 bucket as
``inputs/physicality/diatomics/diatomics_pbe.zip``. This script documents its
provenance and can regenerate it in the ML-PEG cache.

Run with::

    python ml_peg/calcs/physicality/diatomics/prepare_reference.py
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import zipfile

import pandas as pd
import requests

from ml_peg.calcs.utils.utils import BENCHMARK_DATA_DIR

ARCHIVE_NAME = "diatomics_pbe"
REFERENCE_URL = "https://api.figshare.com/v2/file/download/70956786"

README = f"""\
PBE reference curves of homonuclear diatomics for ML-PEG.

{ARCHIVE_NAME}.csv
    pair            pair label, such as O-O
    distance        separation (Å)
    energy          total energy (eV)
    force_parallel  force on the second atom along the bond (eV/Å)

Converted from {REFERENCE_URL} (Matbench Discovery, J. Riebesell et al., Nat.
Mach. Intell. 7, 836 (2025), https://doi.org/10.1038/s42256-025-01055-1), with the
atoms along x, the second atom at +x.
"""


def reference_curves(curves: dict[str, dict[str, list]]) -> pd.DataFrame:
    """
    Convert the reference curves to the format of the calculation outputs.

    Parameters
    ----------
    curves
        Curves by pair label, with ``distances``, ``energies`` and ``forces`` of
        shape (point, atom, xyz) for two atoms along x.

    Returns
    -------
    pd.DataFrame
        Pair, distance, energy and projected force of each point.
    """
    return pd.DataFrame(
        [
            {
                "pair": pair,
                "distance": distance,
                "energy": energy,
                "force_parallel": forces[1][0],
            }
            for pair, curve in curves.items()
            for distance, energy, forces in zip(
                curve["distances"], curve["energies"], curve["forces"], strict=True
            )
        ]
    )


def build_archive(out_dir: Path = BENCHMARK_DATA_DIR) -> Path:
    """
    Download the reference curves and pack their PBE subset into the archive.

    Parameters
    ----------
    out_dir
        Directory in which to write the archive. Default is the ML-PEG cache.

    Returns
    -------
    Path
        Path to the archive.
    """
    response = requests.get(REFERENCE_URL, timeout=60)
    response.raise_for_status()
    curves = json.loads(gzip.decompress(response.content))["PBE"]

    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{ARCHIVE_NAME}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr(f"{ARCHIVE_NAME}/README.txt", README)
        zip_file.writestr(
            f"{ARCHIVE_NAME}/{ARCHIVE_NAME}.csv",
            reference_curves(curves).to_csv(index=False),
        )
    print(f"Written {archive}")
    return archive


if __name__ == "__main__":
    build_archive()
