"""Utility functions for running calculations."""

from __future__ import annotations

import contextlib
import os
import pathlib
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
import zipfile

from filelock import FileLock
import requests

from ml_peg.data.data import download

# Local cache directory
BENCHMARK_DATA_DIR = pathlib.Path.home() / ".cache" / "ml_peg"


def download_s3_data(
    key: str,
    filename: str | Path,
    bucket: str = "ml-peg-data",
    endpoint: str = "https://s3.echo.stfc.ac.uk",
    force: bool = False,
) -> Path:
    """
    Download data from an S3 bucket.

    Parameters
    ----------
    key
        Name of file in S3 bucket to download to cache directory.
    filename
        Name of file to save download as locally.
    bucket
        Name of S3 bucket. Default is "ml-peg-data".
    endpoint
        Endpoint URL. Default is "https://s3.echo.stfc.ac.uk".
    force
        Whether to ignore cached download. Default is False.

    Returns
    -------
    Path
        Path to directory containing extracted data.
    """
    local_path = Path(BENCHMARK_DATA_DIR) / filename

    local_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{local_path}.lock"):
        if force or not local_path.exists():
            print(f"[download] Downloading {endpoint}/{bucket}/{key}")
            download(key=key, filename=local_path, bucket=bucket, endpoint=endpoint)
        else:
            print(f"[cache] Found cached file: {local_path.name}")

        return _extract_zip_locked(local_path, force)


def download_github_data(filename: str, github_uri: str, force: bool = False) -> Path:
    """
    Retrieve benchmark data from a GitHub repository.

    If it's a .zip, download and extract it.

    Parameters
    ----------
    filename
        Name of benchmark data file to download to cache directory.
    github_uri
        Name of GitHub URI to download data from.
    force
        Whether to ignore cached download. Default is False.

    Returns
    -------
    Path
        Path to directory containing extracted data.
    """
    uri = f"{github_uri}/{filename}"
    local_path = Path(BENCHMARK_DATA_DIR) / filename

    local_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{local_path}.lock"):
        if force or not local_path.exists():
            print(f"[download] Downloading {filename} from {uri}")
            response = requests.get(uri)
            response.raise_for_status()

            # Publish only a complete file, preserving any previous download.
            with TemporaryDirectory(dir=local_path.parent) as staging:
                part = Path(staging) / local_path.name
                part.write_bytes(response.content)
                part.replace(local_path)
        else:
            print(f"[cache] Found cached file: {local_path.name}")

        return _extract_zip_locked(local_path, force)


def extract_zip(filename: Path, force: bool = False) -> Path:
    """
    Extract a ZIP once across concurrent jobs sharing a cache.

    Parameters
    ----------
    filename
        Path to the cached file. Non-ZIP files are left untouched.
    force
        Re-extract even if the cached contents are complete.

    Returns
    -------
    Path
        Parent directory of the file.
    """
    if filename.suffix != ".zip":
        return filename.parent
    with FileLock(f"{filename}.lock"):
        return _extract_zip_locked(filename, force)


def _extract_zip_locked(filename: Path, force: bool) -> Path:
    """
    Check and extract the archive while the caller holds its download lock.

    Parameters
    ----------
    filename
        Path protected by the caller's lock.
    force
        Ignore any previous successful extraction.

    Returns
    -------
    Path
        Directory containing the cached data.
    """
    root = filename.parent
    if filename.suffix != ".zip":
        return root

    def member_complete(member: zipfile.ZipInfo) -> bool:
        """
        Check the extracted entry against its ZIP metadata.

        Parameters
        ----------
        member
            Entry in the source ZIP.

        Returns
        -------
        bool
            Whether the entry has the expected type and file size.
        """
        path = root / member.filename
        if member.is_dir():
            return path.is_dir()
        try:
            info = path.stat()
        except FileNotFoundError:
            return False
        return S_ISREG(info.st_mode) and info.st_size == member.file_size

    stamp = filename.with_suffix(".zip.extracted")
    stat = filename.stat()
    version = f"{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"
    try:
        with zipfile.ZipFile(filename) as archive:
            if (
                not force
                and stamp.is_file()
                and stamp.read_text() == version
                and all(member_complete(member) for member in archive.infolist())
            ):
                return root

            # An interrupted extraction must be retried by the next job.
            stamp.unlink(missing_ok=True)
            archive.extractall(root)
    except (ValueError, RuntimeError, zipfile.BadZipFile) as err:
        raise ValueError(f"Unable to unzip file: {filename}") from err
    stamp.write_text(version)
    return root


@contextlib.contextmanager
def chdir(path: Path):
    """
    Change working directory and return to previous on exit.

    Parameters
    ----------
    path
        Path to temporarily change to.
    """
    prev_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev_cwd)
