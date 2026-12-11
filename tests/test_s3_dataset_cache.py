"""Regression tests for concurrent benchmark input extraction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from ml_peg.calcs.utils import utils


def test_shared_zip_cache(tmp_path, monkeypatch):
    """Concurrent jobs download and extract once, and a missing input is restored."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)

    def download(*, filename: Path, **_):
        with ZipFile(filename, "w") as archive:
            archive.writestr("SSEMD/material/POSCAR", "coordinates")

    fetch = Mock(side_effect=download)
    extract = Mock(wraps=utils.extract_zip)
    monkeypatch.setattr(utils, "download", fetch)
    monkeypatch.setattr(utils, "extract_zip", extract)

    def read_input(_):
        root = utils.download_s3_data("inputs/SSEMD.zip", "SSEMD.zip")
        return (root / "SSEMD/material/POSCAR").read_text()

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(read_input, range(16))) == ["coordinates"] * 16
    assert fetch.call_count == extract.call_count == 1
    (tmp_path / "SSEMD/material/POSCAR").unlink()
    assert read_input(None) == "coordinates"
    assert fetch.call_count == 1
    assert extract.call_count == 2
    utils.download_s3_data("inputs/SSEMD.zip", "SSEMD.zip", force=True)
    assert fetch.call_count == 2
    assert extract.call_count == 3


def test_retry_failed_extraction(tmp_path, monkeypatch):
    """A failed extraction leaves a cached archive eligible for retry."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    with ZipFile(tmp_path / "SSEMD.zip", "w") as archive:
        archive.writestr("SSEMD/POSCAR", "coordinates")
    with monkeypatch.context() as patch:
        patch.setattr(utils, "extract_zip", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            utils.download_s3_data("inputs/SSEMD.zip", "SSEMD.zip")
    root = utils.download_s3_data("inputs/SSEMD.zip", "SSEMD.zip")
    assert (root / "SSEMD/POSCAR").read_text() == "coordinates"
