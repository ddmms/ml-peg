"""Focused regression tests for shared calculation utilities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import threading
import zipfile

import pytest

import ml_peg.calcs.utils.utils as calc_utils
from ml_peg.calcs.utils.utils import extract_zip


def make_zip(path: Path) -> None:
    """
    Write a zip of 200 files in nested directories.

    Parameters
    ----------
    path
        Zip file to write.
    """
    with zipfile.ZipFile(path, "w") as zip_file:
        for i in range(200):
            zip_file.writestr(f"bm/d{i % 20}/sub{i % 7}/f{i}.txt", f"{i}" * 10_000)


def test_extract_zip_returns_parent_for_non_zip():
    """A raw file needs no extraction or disk access to resolve its directory."""
    filename = Path(__file__).with_name("example.extxyz")
    assert extract_zip(filename) == filename.parent


def test_download_s3_data_concurrent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Jobs sharing a fresh cache can download and extract at the same time."""
    make_zip(tmp_path / "src.zip")
    monkeypatch.setattr(calc_utils, "BENCHMARK_DATA_DIR", tmp_path / "cache")
    monkeypatch.setattr(
        calc_utils,
        "download",
        lambda key, filename, **kwargs: shutil.copy(tmp_path / "src.zip", filename),
    )
    barrier = threading.Barrier(16)

    def job(_: int) -> Path:
        barrier.wait()  # start every download together
        return calc_utils.download_s3_data(key="key", filename="bm.zip")

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(job, range(16)))
    assert len(list((tmp_path / "cache" / "bm").rglob("*.txt"))) == 200


def test_extract_zip_skips_when_stamped(tmp_path: Path):
    """A zip is extracted again only if it is newer than its last extraction."""
    zip_path = tmp_path / "bm.zip"
    make_zip(zip_path)
    extracted = tmp_path / "bm" / "d0" / "sub0" / "f0.txt"

    extract_zip(zip_path)
    extracted.write_text("edited")
    extract_zip(zip_path)
    assert extracted.read_text() == "edited"

    # A new download is newer than the stamp, so it is extracted again
    newer = zip_path.with_name("bm.zip.extracted").stat().st_mtime + 10
    os.utime(zip_path, (newer, newer))
    extract_zip(zip_path)
    assert extracted.read_text() == "0" * 10_000
