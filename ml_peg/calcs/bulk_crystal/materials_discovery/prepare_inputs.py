"""
Build the input archive for the WBM materials-discovery benchmark.

The archive holds a random sample of the unrelaxed WBM structures (Wang et al.) with
unique prototypes, the test set of Matbench Discovery (Riebesell et al.), with the same
share of stable structures as the eligible pool. Exclude Yb compounds (see
https://github.com/materialsproject/pymatgen/issues/2968) and suspected DFT errors
(groups A and B in https://github.com/janosh/matbench-discovery/issues/430).
Each structure has:

* ``dft_energy``: the uncorrected PBE(+U) energy of the relaxed structure;
* ``e_above_hull``: its energy above the Materials Project convex hull, with
  MP2020 energy corrections applied to all entries.

A second archive holds the PBE(+U) relaxed structures, in the same order, to score
the structures relaxed by the models.

The expected paths on the ML-PEG S3 bucket are
``inputs/bulk_crystal/materials_discovery/materials_discovery.zip`` and
``inputs/bulk_crystal/materials_discovery/materials_discovery_relaxed.zip``. This
script documents their provenance and can regenerate them in the ML-PEG cache. It
downloads about 260 MB. The ``mat_id`` values in the archive define the sample, since a
seed is not guaranteed to give the same draw across NumPy and pandas versions.

Run with::

    uv run --no-project ml_peg/calcs/bulk_crystal/materials_discovery/prepare_inputs.py
"""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

from ase import Atoms
from ase.io import read, write
import numpy as np
import pandas as pd
import requests

from ml_peg.calcs.utils.utils import BENCHMARK_DATA_DIR

ARCHIVE_NAME = "materials_discovery"
RELAXED_ARCHIVE_NAME = "materials_discovery_relaxed"
N_STRUCTURES = 10_000
SEED = 0
E_HULL_COLUMN = "e_above_hull_mp2020_corrected_ppd_mp"

FIGSHARE = "https://api.figshare.com/v2/file/download"
SUMMARY_URL = f"{FIGSHARE}/71653870"  # 2026-11-19-wbm-summary.csv.gz
INITIAL_ATOMS_URL = f"{FIGSHARE}/48169597"  # 2024-08-04-wbm-initial-atoms.extxyz.zip
RELAXED_ATOMS_URL = f"{FIGSHARE}/48169600"  # 2024-08-04-wbm-relaxed-atoms.extxyz.zip
AUDIT_URL = (
    "https://raw.githubusercontent.com/LongHuynh-vn/matbench-mag-outliers/"
    "b0003ea189b859eb3a15fdc37de3b0abd0813015/results/rerun_starter_manifest.csv.gz"
)

README = f"""\
WBM materials-discovery benchmark inputs for ML-PEG.

structures.extxyz
    {N_STRUCTURES} unrelaxed WBM structures with unique prototypes. Exclude Yb
    compounds and suspected DFT errors (audit groups A and B), then match the
    stable fraction of the remaining structures using seed {SEED}.

    mat_id        WBM identifier
    dft_energy    uncorrected PBE(+U) energy of the relaxed structure (eV)
    e_above_hull  energy above the Materials Project hull with MP2020 corrections
                  (eV/atom)

relaxed.extxyz (in {RELAXED_ARCHIVE_NAME}.zip)
    PBE(+U) relaxed structures, in the same order, with only mat_id in their info.

WBM summary: {SUMMARY_URL}
Initial structures: {INITIAL_ATOMS_URL}
Relaxed structures: {RELAXED_ATOMS_URL}
Audit: {AUDIT_URL}

References: H.-C. Wang et al., npj Comput. Mater. 7, 12 (2021),
https://doi.org/10.1038/s41524-020-00481-6; J. Riebesell et al., Nat. Mach.
Intell. 7, 836 (2025), https://doi.org/10.1038/s42256-025-01055-1
"""


def download(url: str) -> bytes:
    """
    Download a benchmark input.

    Parameters
    ----------
    url
        Source URL.

    Returns
    -------
    bytes
        File contents.
    """
    response = requests.get(url, timeout=600)
    response.raise_for_status()
    return response.content


def select_entries(summary: pd.DataFrame, audit: pd.Series) -> pd.DataFrame:
    """
    Draw the benchmark structures from the WBM summary.

    Match the stable fraction after exclusions, as DAF depends on it.

    Parameters
    ----------
    summary
        WBM summary, one row per structure.
    audit
        Rerun priority group by WBM ID.

    Returns
    -------
    pd.DataFrame
        ``N_STRUCTURES`` eligible structures in summary order.
    """
    has_yb = summary["formula"].str.contains("Yb")
    unique = summary[summary["unique_prototype"] & ~has_yb]
    energies = unique[[E_HULL_COLUMN, "uncorrected_energy_from_cse"]].to_numpy()
    if not unique.index.is_unique or not np.isfinite(energies).all():
        raise ValueError("Expected unique WBM IDs and finite reference energies")
    # Shuffle before filtering to preserve the original draw order within each class.
    hull = unique[E_HULL_COLUMN]
    shuffled = hull.groupby(hull <= 0).sample(frac=1, random_state=SEED)
    suspect = audit.isin(["A_spin_quench_sp", "B_dft_suspect_relax_path"])
    pool = shuffled[~shuffled.index.isin(audit.index[suspect])]
    n_stable = round(N_STRUCTURES * (pool <= 0).mean())
    picked = (
        pool[pool <= 0]
        .index[:n_stable]
        .append(pool[pool > 0].index[: N_STRUCTURES - n_stable])
    )
    if len(picked) != N_STRUCTURES:
        raise ValueError(f"Expected {N_STRUCTURES} structures, sampled {len(picked)}")
    return unique[unique.index.isin(picked)]


def read_zipped_structures(url: str, mat_ids: list[str]) -> list[Atoms]:
    """
    Download zipped WBM structures and read the selected ones.

    Parameters
    ----------
    url
        Source URL of the zip with one extxyz file per structure.
    mat_ids
        WBM IDs of the structures to read.

    Returns
    -------
    list[Atoms]
        Structures, in the order of ``mat_ids``, with only ``mat_id`` in their info.
    """
    structures = []
    with zipfile.ZipFile(io.BytesIO(download(url))) as zip_file:
        for mat_id in mat_ids:
            with zip_file.open(f"{mat_id}.extxyz") as file:
                atoms = read(io.TextIOWrapper(file), format="extxyz")
            atoms.info = {"mat_id": mat_id}
            atoms.calc = None  # The relaxed structures come with their PBE(+U) energy
            structures.append(atoms)
    return structures


def write_archive(path: Path, files: dict[str, list[Atoms]]) -> None:
    """
    Write structures and the README to a zip archive.

    Parameters
    ----------
    path
        Path of the archive, whose stem names the folder it extracts to.
    files
        Structures by extxyz file name.
    """
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr(f"{path.stem}/README.txt", README)
        for name, structures in files.items():
            extxyz = io.StringIO()
            write(extxyz, structures, format="extxyz")
            zip_file.writestr(f"{path.stem}/{name}", extxyz.getvalue())


def build_archive(out_dir: Path = BENCHMARK_DATA_DIR) -> tuple[Path, Path]:
    """
    Download the WBM data and pack the selected structures into the archives.

    Parameters
    ----------
    out_dir
        Directory in which to write the archives. Default is the ML-PEG cache.

    Returns
    -------
    tuple[Path, Path]
        Paths to the archives of the unrelaxed and PBE(+U) relaxed structures.
    """
    summary, audit = (
        pd.read_csv(
            io.BytesIO(download(url)), compression="gzip", index_col="material_id"
        )
        for url in (SUMMARY_URL, AUDIT_URL)
    )
    selected = select_entries(summary, audit["bucket"])

    mat_ids = list(selected.index)
    structures = read_zipped_structures(INITIAL_ATOMS_URL, mat_ids)
    for atoms, entry in zip(structures, selected.itertuples(), strict=True):
        atoms.info |= {
            "dft_energy": entry.uncorrected_energy_from_cse,
            "e_above_hull": getattr(entry, E_HULL_COLUMN),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{ARCHIVE_NAME}.zip"
    relaxed_archive = out_dir / f"{RELAXED_ARCHIVE_NAME}.zip"
    write_archive(archive, {"structures.extxyz": structures})
    write_archive(
        relaxed_archive,
        {"relaxed.extxyz": read_zipped_structures(RELAXED_ATOMS_URL, mat_ids)},
    )
    print(f"Written {archive} and {relaxed_archive}")
    return archive, relaxed_archive


if __name__ == "__main__":
    build_archive()
