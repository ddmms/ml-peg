"""Dataset manifest shared by calculation and scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

S3_KEY = "inputs/madbench/errors/errors.zip"
S3_FILENAME = "madbench-v1.zip"

# top folder inside the archive
ARCHIVE_ROOT = "madbench"

# label file and name of each reference, in the order of the paper
REFERENCES = {
    "mad2_r2scan": "MAD-2 r2SCAN",
    "matpes_r2scan": "MatPES r2SCAN",
    "matpes_pbe": "MatPES PBE",
    "omat24": "OMat24 PBE(+U)",
    "alexandria": "sAlex PBE(+U)",
    "mptrj": "MPtrj PBE(+U)",
}


def load_datasets(data_root: Path) -> list[dict[str, Any]]:
    """
    Read the datasets listed in the archive.

    Parameters
    ----------
    data_root
        Directory of the extracted archive, holding datasets.json.

    Returns
    -------
    list[dict[str, Any]]
        Each dataset with its id and label.
    """
    return json.loads((data_root / "datasets.json").read_text())["datasets"]
