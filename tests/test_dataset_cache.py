"""Regression tests for concurrent benchmark input extraction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch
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
    monkeypatch.setattr(utils, "download", fetch)

    def read_input(_):
        root = utils.download_s3_data("inputs/SSEMD.zip", "SSEMD.zip")
        return (root / "SSEMD/material/POSCAR").read_text()

    with (
        patch.object(
            ZipFile, "extractall", autospec=True, side_effect=ZipFile.extractall
        ) as extract,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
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
    with monkeypatch.context() as context:
        context.setattr(ZipFile, "extractall", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            utils.download_s3_data("inputs/SSEMD.zip", "SSEMD.zip")
    root = utils.download_s3_data("inputs/SSEMD.zip", "SSEMD.zip")
    assert (root / "SSEMD/POSCAR").read_text() == "coordinates"


def test_direct_and_s3_extraction(tmp_path, monkeypatch):
    """Direct and S3 callers share a lock and detect replaced archives."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    path = tmp_path / "inputs.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("data", "original")

    def read_input(i):
        root = (
            utils.extract_zip(path)
            if i % 2
            else utils.download_s3_data("inputs", path.name)
        )
        return (root / "data").read_text()

    with (
        patch.object(
            ZipFile, "extractall", autospec=True, side_effect=ZipFile.extractall
        ) as extract,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        assert list(pool.map(read_input, range(16))) == ["original"] * 16
        assert extract.call_count == 1

    with ZipFile(path, "w") as archive:
        archive.writestr("data", "replacement")
    assert read_input(1) == "replacement"
    (tmp_path / "data").write_text("modified")
    utils.extract_zip(path, force=True)
    assert (tmp_path / "data").read_text() == "replacement"
