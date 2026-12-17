"""Regression tests for concurrent benchmark input extraction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import multiprocessing
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from filelock import FileLock
import pytest
from requests import ReadTimeout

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


def test_shared_github_cache(tmp_path, monkeypatch):
    """Concurrent GitHub callers download and extract only once."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("data", "coordinates")
    get = Mock(return_value=Mock(content=payload.getvalue()))
    monkeypatch.setattr(utils.requests, "get", get)

    def read_input(_):
        root = utils.download_github_data("nested/inputs.zip", "https://example.org")
        return (root / "data").read_text()

    with (
        patch.object(
            ZipFile, "extractall", autospec=True, side_effect=ZipFile.extractall
        ) as extract,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        assert list(pool.map(read_input, range(16))) == ["coordinates"] * 16
        assert get.call_count == extract.call_count == 1
        utils.download_github_data(
            "nested/inputs.zip", "https://example.org", force=True
        )
        assert get.call_count == extract.call_count == 2


def test_github_timeout_releases_lock(tmp_path, monkeypatch):
    """A stalled refresh preserves cached data and allows another job to retry."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    path = tmp_path / "data.extxyz"
    path.write_bytes(b"original")
    get = Mock(side_effect=[ReadTimeout(), Mock(content=b"updated")])
    monkeypatch.setattr(utils.requests, "get", get)

    with pytest.raises(ReadTimeout):
        utils.download_github_data(path.name, "https://example.org", force=True)
    get.assert_called_once_with("https://example.org/data.extxyz", timeout=(10, 120))
    with FileLock(f"{path}.lock", timeout=1):
        assert path.read_bytes() == b"original"

    utils.download_github_data(path.name, "https://example.org", force=True)
    assert path.read_bytes() == b"updated"


def test_interrupted_github_refresh(tmp_path, monkeypatch):
    """A failed write preserves the previous file and cleans up partial data."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    monkeypatch.setattr(utils.requests, "get", Mock(return_value=Mock(content=b"new")))
    path = tmp_path / "data.extxyz"
    path.write_text("original")

    def interrupt(target, data):
        target.write_text("partial")
        raise OSError("interrupted")

    monkeypatch.setattr(Path, "write_bytes", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        utils.download_github_data(path.name, "https://example.org", force=True)
    assert path.read_text() == "original"
    assert not any(item.is_dir() for item in tmp_path.iterdir())


@pytest.mark.parametrize("partial", [b"", b"coor"])
def test_truncated_member(tmp_path, monkeypatch, partial):
    """Restore truncated files locally, allowing real directories and empty files."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    path = tmp_path / "inputs.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("inputs/", "")
        archive.writestr("inputs/empty", "")
        archive.writestr("inputs/data", "coordinates")
    utils.extract_zip(path)
    member = tmp_path / "inputs/data"
    member.write_bytes(partial)
    fetch = Mock(side_effect=AssertionError("unnecessary download"))
    monkeypatch.setattr(utils, "download", fetch)
    utils.download_s3_data("inputs", path.name)
    assert member.read_bytes() == b"coordinates"
    with patch.object(ZipFile, "extractall") as extract:
        utils.extract_zip(path)
        extract.assert_not_called()


@pytest.mark.parametrize("source", ["s3", "github"])
@pytest.mark.parametrize("valid", [True, False])
def test_corrupt_cached_zip(tmp_path, monkeypatch, source, valid):
    """Replace a broken cached ZIP once, propagating a second failure."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    path = tmp_path / "inputs.zip"
    path.write_bytes(b"broken cache")
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("data", "coordinates")
    content = payload.getvalue() if valid else b"broken response"
    if source == "s3":
        fetch = Mock(side_effect=lambda **kw: kw["filename"].write_bytes(content))
        monkeypatch.setattr(utils, "download", fetch)
        args = ("inputs", path.name)
        retrieve = utils.download_s3_data
    else:
        fetch = Mock(return_value=Mock(content=content))
        monkeypatch.setattr(utils.requests, "get", fetch)
        args = (path.name, "https://example.org")
        retrieve = utils.download_github_data

    if valid:
        assert (retrieve(*args) / "data").read_text() == "coordinates"
        assert retrieve(*args) == tmp_path
    else:
        with pytest.raises(ValueError, match="Unable to unzip"):
            retrieve(*args)
        assert not (tmp_path / "inputs.zip.extracted").exists()
    fetch.assert_called_once()


@pytest.mark.parametrize("cached", [False, True])
def test_interrupted_s3_download(tmp_path, monkeypatch, cached):
    """Never publish partial S3 downloads, even when refreshing a raw file."""
    monkeypatch.setattr(utils, "BENCHMARK_DATA_DIR", tmp_path)
    path = tmp_path / "data.extxyz"
    if cached:
        path.write_bytes(b"original")

    def interrupt(*, filename, **kwargs):
        filename.write_bytes(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(utils, "download", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        utils.download_s3_data("data", path.name, force=cached)
    if cached:
        assert path.read_bytes() == b"original"
    else:
        assert not path.exists()
    assert not any(item.is_dir() for item in tmp_path.iterdir())

    monkeypatch.setattr(
        utils, "download", lambda **kw: kw["filename"].write_bytes(b"complete")
    )
    assert utils.download_s3_data("data", path.name, force=cached) == tmp_path
    assert path.read_bytes() == b"complete"


def _read_shared_input(root, barrier):
    """Start together and fail if two processes extract the same input."""
    original = ZipFile.extractall

    def extract(archive, target):
        (root / "extracted").touch(exist_ok=False)
        original(archive, target)

    with patch.object(ZipFile, "extractall", extract):
        barrier.wait(timeout=20)
        directory = utils.extract_zip(root / "inputs.zip")
        assert (directory / "data").read_text() == "coordinates"


def test_shared_cache_across_processes(tmp_path):
    """Independent array jobs must see the same completed extraction."""
    with ZipFile(tmp_path / "inputs.zip", "w") as archive:
        archive.writestr("data", "coordinates")
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(4)
    jobs = [
        context.Process(target=_read_shared_input, args=(tmp_path, barrier))
        for _ in range(4)
    ]
    try:
        for job in jobs:
            job.start()
        for job in jobs:
            job.join(timeout=30)
            assert job.exitcode == 0
    finally:
        for job in jobs:
            if job.is_alive():
                job.terminate()
                job.join()
