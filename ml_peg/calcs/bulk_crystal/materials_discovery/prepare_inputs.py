"""
Build the input archive for the WBM materials-discovery benchmark.

The archive holds a random sample of the unrelaxed WBM structures (Wang et al.) with
unique prototypes, the test set of Matbench Discovery (Riebesell et al.), with the same
share of stable structures. Structures with Yb are left out, as their reference energies
are unreliable: they use a pseudopotential for Yb2+, but Yb is Yb3+ in most compounds
(https://github.com/materialsproject/pymatgen/issues/2968). Each structure has:

* ``dft_energy``: the uncorrected PBE(+U) energy of the relaxed structure;
* ``e_above_hull``: its energy above the Materials Project convex hull, with
  MP2020 energy corrections applied to all entries.

The archive is hosted on the ML-PEG S3 bucket as
``inputs/bulk_crystal/materials_discovery/materials_discovery.zip``. This script
documents its provenance and can regenerate it in the ML-PEG cache. It downloads
about 110 MB. The ``mat_id`` values in the archive define the sample, since a seed is
not guaranteed to give the same draw across NumPy and pandas versions.

Run with::

    python ml_peg/calcs/bulk_crystal/materials_discovery/prepare_inputs.py
"""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

from ase.io import read, write
import pandas as pd
import requests

from ml_peg.calcs.utils.utils import BENCHMARK_DATA_DIR

ARCHIVE_NAME = "materials_discovery"
N_STRUCTURES = 10_000
SEED = 0
E_HULL_COLUMN = "e_above_hull_mp2020_corrected_ppd_mp"

FIGSHARE_URL = "https://api.figshare.com/v2/file/download/{}"
SUMMARY_FILE = 71653870  # 2026-11-19-wbm-summary.csv.gz
INITIAL_ATOMS_FILE = 48169597  # 2024-08-04-wbm-initial-atoms.extxyz.zip

README = f"""\
WBM materials-discovery benchmark inputs for ML-PEG.

structures.extxyz
    {N_STRUCTURES} unrelaxed WBM structures with unique prototypes and without Yb,
    drawn with seed {SEED} and the same share of stable structures as all of them, with:

    mat_id        WBM identifier
    dft_energy    uncorrected PBE(+U) energy of the relaxed structure (eV)
    e_above_hull  energy above the Materials Project hull with MP2020 corrections
                  (eV/atom)

Sources: Matbench Discovery Figshare files {SUMMARY_FILE} (WBM summary) and
{INITIAL_ATOMS_FILE} (initial structures).

References: H.-C. Wang et al., npj Comput. Mater. 7, 12 (2021),
https://doi.org/10.1038/s41524-020-00481-6; J. Riebesell et al., Nat. Mach.
Intell. 7, 836 (2025), https://doi.org/10.1038/s42256-025-01055-1
"""


def download(file_id: int) -> bytes:
    """
    Download a file from Figshare.

    Parameters
    ----------
    file_id
        Figshare file ID.

    Returns
    -------
    bytes
        File contents.
    """
    response = requests.get(FIGSHARE_URL.format(file_id), timeout=600)
    response.raise_for_status()
    return response.content


def select_entries(summary: pd.DataFrame) -> pd.DataFrame:
    """
    Draw the benchmark structures from the WBM summary.

    The sample has the same share of stable structures as all unique prototypes without
    Yb, as the discovery acceleration factor depends on it.

    Parameters
    ----------
    summary
        WBM summary, one row per structure.

    Returns
    -------
    pd.DataFrame
        ``N_STRUCTURES`` structures with unique prototypes and without Yb, in summary
        order.
    """
    has_yb = summary["formula"].str.contains("Yb")
    unique = summary[summary["unique_prototype"] & ~has_yb]
    picked = unique.groupby(unique[E_HULL_COLUMN] <= 0).sample(
        frac=N_STRUCTURES / len(unique), random_state=SEED
    )
    return unique[unique.index.isin(picked.index)]


def build_archive(out_dir: Path = BENCHMARK_DATA_DIR) -> Path:
    """
    Download the WBM data and pack the selected structures into the archive.

    Parameters
    ----------
    out_dir
        Directory in which to write the archive. Default is the ML-PEG cache.

    Returns
    -------
    Path
        Path to the archive.
    """
    summary = pd.read_csv(
        io.BytesIO(download(SUMMARY_FILE)), compression="gzip"
    ).set_index("material_id")
    selected = select_entries(summary)

    structures = []
    with zipfile.ZipFile(io.BytesIO(download(INITIAL_ATOMS_FILE))) as zip_file:
        for mat_id, entry in selected.iterrows():
            with zip_file.open(f"{mat_id}.extxyz") as file:
                atoms = read(io.TextIOWrapper(file), format="extxyz")
            atoms.info = {
                "mat_id": mat_id,
                "dft_energy": entry["uncorrected_energy_from_cse"],
                "e_above_hull": entry[E_HULL_COLUMN],
            }
            structures.append(atoms)

    extxyz = io.StringIO()
    write(extxyz, structures, format="extxyz")
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{ARCHIVE_NAME}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr(f"{ARCHIVE_NAME}/README.txt", README)
        zip_file.writestr(f"{ARCHIVE_NAME}/structures.extxyz", extxyz.getvalue())

    print(f"Written {archive}")
    return archive


if __name__ == "__main__":
    build_archive()
