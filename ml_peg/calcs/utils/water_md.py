"""Shared helpers for the water MD benchmark calculations."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import count
from mmap import ACCESS_READ, mmap
import os
from pathlib import Path
import shutil
import tempfile
from warnings import warn

from ase import Atoms
from ase.io import read
from ase.io.extxyz import XYZError
import numpy as np

from ml_peg.calcs.utils.run_log import UNLOGGED_VERSION

# Reference files the analyses read, staged into the calculation outputs.
REFERENCE_FILES = (
    "init.xyz",
    "init.pdb",
    "rdf_reference.pkl",
    "vdos_reference.pkl",
    "vacf_reference.pkl",
)

# Records the protocol version that produced the MD files beside it. The run log
# cannot, as it is overwritten when a rerun starts.
VERSION_FILE = "md-calc-version"


def stage_reference_data(
    source: Path, destination: Path, filenames: Iterable[str] = REFERENCE_FILES
) -> None:
    """
    Copy the analysis reference files out of the downloaded input data.

    Parameters
    ----------
    source
        Extracted benchmark input directory.
    destination
        Directory to copy the reference files into, shared by all models.
    filenames
        Reference files to copy. Default is `REFERENCE_FILES`.
    """
    destination.mkdir(parents=True, exist_ok=True)
    for name in filenames:
        # Copy to a file unique to this writer, then rename, so neither an
        # interrupted copy nor a concurrent one replaces a good file
        handle, partial = tempfile.mkstemp(prefix=f".{name}.", dir=destination)
        os.close(handle)
        try:
            # Copies the mode too, as the temporary file is created owner-only
            shutil.copy(source / name, partial)
            Path(partial).replace(destination / name)
        finally:
            Path(partial).unlink(missing_ok=True)


def _trajectory_end(path: Path, step: int, atom_count: int) -> int:
    """
    Locate the end of the checkpoint frame without loading the trajectory.

    Parameters
    ----------
    path
        Janus production trajectory in extended XYZ format.
    step
        Global MD step recorded in the checkpoint.
    atom_count
        Number of atom records per frame.

    Returns
    -------
    int
        Byte offset immediately after the checkpoint frame.
    """
    # Janus writes the global step in the extxyz comment line. Search backwards
    # since a time-limited job usually stops just beyond its last checkpoint.
    token = f" step={step}".encode()
    with (
        path.open("rb") as stream,
        mmap(stream.fileno(), 0, access=ACCESS_READ) as data,
    ):
        end = len(data)
        while (offset := data.rfind(token, 0, end)) >= 0:
            if data[offset + len(token) : offset + len(token) + 1].isspace():
                data.seek(offset)
                data.readline()
                for _ in range(atom_count):
                    if not data.readline().endswith(b"\n"):
                        raise ValueError(f"Incomplete frame at step {step} in {path}")
                return data.tell()
            end = offset
    raise ValueError(f"Missing frame at step {step} in {path}")


def md_calc_version(directory: Path) -> int:
    """
    Get the protocol version that produced a model's MD outputs.

    Parameters
    ----------
    directory
        Model output directory.

    Returns
    -------
    int
        Recorded version, or `UNLOGGED_VERSION` for outputs from before it was
        recorded.
    """
    path = directory / VERSION_FILE
    return int(path.read_text()) if path.is_file() else UNLOGGED_VERSION


def _set_aside_outdated(directory: Path, calc_version: int) -> None:
    """
    Move MD outputs of another protocol version out of the way of a new run.

    They are kept in a subdirectory rather than deleted, as they are expensive to
    reproduce.

    Parameters
    ----------
    directory
        Model output directory containing files with the Janus prefix `md`.
    calc_version
        Protocol version of the run about to start.
    """
    found = md_calc_version(directory)
    if found != calc_version:
        outputs = [
            path
            for path in sorted(directory.glob("md-*"))
            if path.is_file() and path.name not in ("md-failed", VERSION_FILE)
        ]
        if outputs:
            candidates = (directory / f"outdated-v{found}-{n}" for n in count(1))
            archive = next(path for path in candidates if not path.exists())
            archive.mkdir()
            for path in outputs:
                path.rename(archive / path.name)
            warn(
                f"Moved MD outputs of protocol v{found} to {archive}; starting "
                f"protocol v{calc_version} from the beginning.",
                stacklevel=3,
            )
    # Written last, so an interrupted move is completed by the next attempt
    partial = directory / f".{VERSION_FILE}"
    partial.write_text(f"{calc_version}\n")
    partial.replace(directory / VERSION_FILE)


def water_md_restart(
    initial: Atoms,
    directory: Path,
    equil_steps: int,
    total_steps: int,
    calc_version: int | None = None,
) -> dict:
    """
    Prepare Janus restart arguments and align existing outputs to the checkpoint.

    Parameters
    ----------
    initial
        Initial structure with the model calculator, masses and constraints set.
    directory
        Model output directory containing files with the Janus prefix `md`.
    equil_steps
        Global step at which production recording starts.
    total_steps
        Target number of equilibration and production steps combined.
    calc_version
        Protocol version of the run. Outputs of any other version are set aside, so
        that one trajectory never mixes protocols. Default is `None`, which resumes
        from existing checkpoints without checking their version.

    Returns
    -------
    dict
        Structure, restart flags and local trajectory start for the NVT run.
    """
    if calc_version is not None:
        _set_aside_outdated(directory, calc_version)

    checkpoints = {
        int(path.stem.split("-")[-1]): path
        for path in directory.glob("md-res-*.extxyz")
        if path.stem.removeprefix("md-res-").isdigit()
    }
    for step in sorted(checkpoints, reverse=True):
        if step > total_steps:
            raise ValueError(f"Checkpoint step {step} exceeds target {total_steps}")
        checkpoint = checkpoints[step]
        try:
            saved = read(checkpoint)
            if saved.info.get("step") != step or not saved.has("momenta"):
                raise ValueError("missing checkpoint step or momenta")
            if (
                not np.isfinite(saved.positions).all()
                or not np.isfinite(saved.get_momenta()).all()
            ):
                raise ValueError("non-finite checkpoint positions or momenta")
        except Exception as exc:
            # XYZError (an OSError) means a truncated frame, so quarantine rather
            # than abort as for a genuine filesystem fault.
            if isinstance(exc, OSError) and not isinstance(exc, XYZError):
                raise
            # Janus may append to an existing restart file when replaying this
            # step. Keep the damaged copy outside its checkpoint filename.
            checkpoint.rename(checkpoint.with_suffix(".extxyz.invalid"))
            warn(
                f"Skipping unreadable checkpoint {checkpoints[step]}: {exc}",
                stacklevel=2,
            )
            continue

        if not np.array_equal(saved.numbers, initial.numbers) or not np.allclose(
            saved.cell, initial.cell
        ):
            raise ValueError(
                f"Checkpoint does not match the initial structure: {checkpoints[step]}"
            )

        stats = directory / "md-stats.dat"
        trajectory = directory / "md-traj.extxyz"
        # Janus reads its offset from the last stats row with restart_auto=False.
        with stats.open("r+b") as stream:
            for line in stream:
                if line.split(maxsplit=1)[:1] == [str(step).encode()]:
                    break
            else:
                raise ValueError(f"Missing statistics for checkpoint step {step}")
            end = (
                _trajectory_end(trajectory, step, len(saved))
                if step >= equil_steps
                else 0
            )
            stream.truncate(stream.tell())
        # Janus requires the trajectory file to exist even during equilibration.
        with trajectory.open("ab") as stream:
            stream.truncate(end)

        initial.set_positions(saved.positions, apply_constraint=False)
        initial.set_momenta(saved.get_momenta(), apply_constraint=False)
        return {
            "struct": initial,
            "restart": True,
            "restart_auto": False,
            "traj_start": max(0, equil_steps - step),
        }

    # Restart rotation keeps only a few checkpoints, so exhausting them is possible.
    if checkpoints:
        warn(
            f"No usable checkpoint in {directory}; restarting from the beginning.",
            stacklevel=2,
        )
    return {"struct": initial, "traj_start": equil_steps}
