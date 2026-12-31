"""
Build each Landscape17 landscape from scratch and see how much is found.

The stationary points benchmark hands the model the DFT structures and asks
what survives contact with it. This asks the harder question: given a few starting
conformer and no further reference information, how much of the landscape does
the model discover on its own, compared to DFT.

Nothing here reads the reference network. The search starts from a single
geometry and runs basin hopping to collect minima, then pairs them up and looks
for the transition states between them. Comparing the result with the reference
is the analysis module's job, which is also where a model inventing structures
DFT does not have becomes visible.

A start that finishes writes ``<molecule>_start<i>_found.extxyz``, every
structure it found, and one that fails writes
``<molecule>_start<i>_failed.json`` saying why: the search found nothing, which
is the model's result, or it raised, which is no result. A search that carried
on past an error counts as raised too: topsearch skips a connection attempt
that raises, and a saddle search keeps a guess that raised as a failed one, so
the search can otherwise finish as if that attempt had found nothing. A start
whose results cannot be written leaves neither and stops the run, and the model
scores NaN until a rerun writes them. A success removes the record of an
earlier failure only after its own file is in place, so a run killed in between
can leave both, and the analysis then takes the found file. A second step
judges each found structure under the same model, without moving it, in
``<molecule>_start<i>_checks.npz``. Beside them,
``<molecule>_start<i>_failed_saddle_searches.extxyz`` keeps every saddle guess
that came to nothing, and where Sella left it, for inspection; the analysis
does not read it.

A search or a check that raised fails its test once every other start has been
done, so that ml-peg's run log records the model as failed, the analysis leaves
it out, and a rerun tries again; so does a check step run over searches that
are not all finished. A rerun resumes: it searches only the starts that have
neither a found file nor a record of finding nothing, and checks only what is
unchecked or failed. It resumes only searches run under the same protocol and
model definition, which ``search_record.json`` beside them records; others are
cleared first, and searches without a valid record stop the run.

Notes
-----
``NEIGHBOURS = 6`` is derived rather than tuned. Pair selection runs once, so
each minimum is paired with its six nearest and that is the whole extent of the
search. Six is the worst-case neighbour rank over the DFT reference -- the
furthest a genuine reference saddle ever sits down the neighbour list of the
minima it joins, reached in aspirin -- against the published setting of two.
It counts a conformer and its mirror image as one structure. The search's own
comparison keeps mirror images apart, and under it two of aspirin's saddles sit
eighth and tenth, so a search over exactly the reference minima would not
propose them.

The rank also counts distinct structures, and the search does not quite give it
six. It keeps symmetry copies of a minimum apart, so that a rearrangement
between copies can be found as an ordinary edge, while topsearch ranks
neighbours by a distance under which a copy is zero away. Copies of a minimum
and of its neighbours therefore take some of the six places: in mace-omol's
searches, a minimum's six nearest hold 2.4 distinct structures on average in
aspirin and 1.3 in paracetamol. The search is the same for every model, so the
comparison is even, but saddle coverage stays below what six distinct
neighbours would reach.

Five seeds because coverage saturates there. The transition state search is the
part that benefits from breadth, and breadth comes from pairing, not from
repeating the basin hopping.

Saddles are converged as in the stationary points benchmark, by Sella with
the same checks, but within a hundred steps against its hundred and fifty,
because the two are asking different questions. There, a search is one
measurement of one reference saddle and is worth pursuing. Here it is one
attempt among hundreds, and a failed attempt costs only that guess.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, mkstemp
from typing import Any
from warnings import warn

from ase.atoms import Atoms
from ase.calculators.calculator import Calculator
from ase.io import read, write
import numpy as np
import pytest
from tqdm.auto import tqdm

from ml_peg import models
from ml_peg.calcs.landscapes.stationary_points.calc_stationary_points import (
    _download,
    _fail_if_raised,
    _model_hessian,
    _run_in_fresh_process,
    _SellaSaddleSearch,
)
from ml_peg.calcs.utils.run_log import benchmark_id, model_config, stale_reasons
from ml_peg.calcs.utils.utils import chdir
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

pytest.importorskip("topsearch", reason="Please install the `topsearch` group")

from topsearch.data.coordinates import MolecularCoordinates  # noqa: E402
from topsearch.data.kinetic_transition_network import (  # noqa: E402
    KineticTransitionNetwork,
)
from topsearch.global_optimisation.basin_hopping import BasinHopping  # noqa: E402
from topsearch.global_optimisation.perturbations import (  # noqa: E402
    MolecularPerturbation,
)
from topsearch.potentials.potential import Potential  # noqa: E402
from topsearch.sampling.exploration import NetworkSampling  # noqa: E402
from topsearch.similarity.molecular_similarity import (  # noqa: E402
    MolecularSimilarity,
)
from topsearch.transition_states.nudged_elastic_band import (  # noqa: E402
    NudgedElasticBand,
)
from topsearch.utils.random import set_global_seed  # noqa: E402

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

# Each start of each molecule is one unit, ``<molecule>_start<i>``, and leaves
# one of two files: the structures it found, or a record of why it failed. The
# check step then adds the model's verdict on each found structure.
FOUND_SUFFIX = "_found.extxyz"
FAILED_SUFFIX = "_failed.json"
CHECKS_SUFFIX = "_checks.npz"
# The saddle guesses a start's search could not converge, and where Sella left
# them. Written before the found file, which stays the mark of a finished start.
FAILED_SEARCHES_SUFFIX = "_failed_saddle_searches.extxyz"
UNIT_SUFFIXES = (FOUND_SUFFIX, FAILED_SUFFIX, CHECKS_SUFFIX, FAILED_SEARCHES_SUFFIX)
# Why a start that ran and raised nothing failed: the model's own result.
NOTHING_FOUND = "the search returned no structures"
# Why a model's searches are not current when there are none yet.
NOT_SEARCHED = "nothing has been searched"
# The protocol and model definition a model's searches were run under, beside
# them, as ml-peg's run log records a run. The run log itself cannot say: by
# the time a test starts, its entry is already the new run's.
SEARCH_RECORD = "search_record.json"
# The file creation mask, which outputs are written under. Read once, here:
# reading it means setting it, for every thread of the process, and back.
_UMASK = os.umask(0)
os.umask(_UMASK)
# The starting conformers ship in the same release as the reference, and are
# pinned with it (the stationary points benchmark's ARCHIVE_SHA256).
STARTS_NAME = "landscape17_starts"

CHARGE = 0
SPIN = 1

# Search settings. See the module docstring for why neighbours and seeds are
# what they are; the rest follow the published landscape runs.
# Each search starts from a different rMD17 frame rather than from the same
# geometry with a different random seed. Seeds that share a starting point
# differ only in where their perturbations take them, which makes them
# correlated; different conformers are independent samples of the question the
# benchmark asks, which is what a model finds when handed a structure.
#
# The archive holds twenty per molecule, evenly spaced through the trajectory
# and reordered to Landscape17's atom ordering.
STARTS = 5
NEIGHBOURS = 6
# 100, which is what the published runs used. Against the reference, the four
# models that find most of it miss only malonaldehyde's minimum 2, and only the
# three that do not hold it apart from minimum 1: relaxed under them, it moves
# 0.30 to 0.36 Å towards minimum 1. mace-omol finds all 29.
BASIN_HOPPING_STEPS = 100
# The random seed still varies between runs, so two searches from the same
# conformer are not identical either.
SEED_OFFSETS = (3000, 3017, 3034, 3051, 3068)
BASIN_HOPPING_TEMPERATURE = 100.0
MINIMISE_CONV_CRIT = 1e-3
# topsearch's own default is 200, at which 55% of basin hopping minimisations
# on aspirin ran out of iterations and were discarded wholesale. Raising it to
# 1000 converges all of them, quadrupling the minima found for ~12% more
# L-BFGS iterations, because the capped work was previously spent and binned.
MAX_MINIMISATION_STEPS = 1000
MAX_CONNECTION_ATTEMPTS = 3
# An RMSD, so 0.3 A per atom means the same thing whatever the molecule size.
SAME_STRUCTURE = 0.3
ENERGY_CRITERION = 5e-3
# Symmetry copies -- one minimum with equivalent atoms relabelled -- are kept
# apart rather than merged into one node, so that a saddle between two copies
# can be proposed: pair selection never pairs a node with itself. Of the
# reference's 15 saddles recorded as joining a minimum to itself, 2 end in a
# relabelled copy and need this (azobenzene ts1_1_0, malonaldehyde ts2_2_0);
# the other 13 join a conformer to its mirror image, which the search keeps
# apart anyway, as its comparison does not allow inversion. This departs from
# the published runs, which merged copies.
KEEP_SYMMETRY_COPIES = True

MAX_DISPLACEMENT = 180.0
MAX_BONDS = 2
# The saddle search's settings, as the stationary points benchmark's but for
# the step budget (see the module docstring).
TS_CONV_CRIT = 1e-2
TS_STEPS = 100
PUSHOFF = 0.8
STEEPEST_DESCENT_CONV_CRIT = 1e-3
NEB_FORCE_CONSTANT = 50.0
NEB_IMAGE_DENSITY = 15.0
NEB_MAX_IMAGES = 20
NEB_CONV_CRIT = 1e-2


@dataclass(frozen=True)
class _Molecule:
    """
    One Landscape17 molecule.

    Attributes
    ----------
    key
        Name used for outputs and metrics.
    directory
        Directory name inside the reference archive.
    xyz
        Basename of the structure the search starts from. It does not always
        match the directory name.
    """

    key: str
    directory: str
    xyz: str


MOLECULES: tuple[_Molecule, ...] = (
    _Molecule("ethanol", "ethanol", "ethanol.xyz"),
    _Molecule("malonaldehyde", "malonaldehyde", "malonaldehyde.xyz"),
    _Molecule("salicylic_acid", "salicylic_acid", "salicylic.xyz"),
    _Molecule("paracetamol", "paracetamol", "paracetamol.xyz"),
    _Molecule("azobenzene", "azobenzene", "azobenzene.xyz"),
    _Molecule("aspirin", "aspirin", "aspirin.xyz"),
)


@cache
def _starts_dir() -> Path:
    """
    Fetch and extract the starting conformers, checking the archive is pinned.

    Returns
    -------
    pathlib.Path
        Directory holding one file of frames per molecule.
    """
    return _download(STARTS_NAME)


class _AseCalculatorPotential(Potential):
    """
    A topsearch potential backed by any ASE calculator.

    The stationary points benchmark's adapter, which keeps its own copy:
    topsearch supplies the search algorithms, ml-peg supplies the model. This
    one also notes every error the model raises through it in ``errors``,
    which ``_search_start`` clears before each start: a search can carry on
    past one, as topsearch skips a connection attempt that raises.

    Parameters
    ----------
    symbols
        Chemical symbols, fixing the element order for every position.
    calc
        ASE calculator to evaluate with.
    """

    def __init__(self, symbols: list[str], calc: Calculator) -> None:
        """
        Bind the calculator to a structure of the given composition.

        Parameters
        ----------
        symbols
            Chemical symbols, fixing the element order for every position.
        calc
            ASE calculator to evaluate with.
        """
        super().__init__()
        self.atomistic = True
        self.atoms = Atoms(symbols, positions=np.zeros((len(symbols), 3)))
        self.atoms.info.update(charge=CHARGE, spin=SPIN)
        self.atoms.calc = calc
        self.errors: list[str] = []

    @contextmanager
    def _noting_errors(self) -> Iterator[None]:
        """
        Note any error the model raises in ``errors``, and re-raise it.

        Yields
        ------
        None
            While the model is evaluated.
        """
        try:
            yield
        except Exception as exc:
            self.errors.append(_describe(exc))
            raise

    def function(self, position: np.ndarray) -> float:
        """
        Evaluate the energy at a position.

        Parameters
        ----------
        position
            Flattened coordinates.

        Returns
        -------
        float
            Potential energy in eV.
        """
        with self._noting_errors():
            self.atoms.set_positions(position.reshape(-1, 3))
            return float(self.atoms.get_potential_energy())

    def gradient(self, position: np.ndarray) -> np.ndarray:
        """
        Evaluate the gradient at a position.

        Parameters
        ----------
        position
            Flattened coordinates.

        Returns
        -------
        numpy.ndarray
            Flattened gradient, the negative of the forces.
        """
        with self._noting_errors():
            self.atoms.set_positions(position.reshape(-1, 3))
            return -np.asarray(self.atoms.get_forces(), dtype=float).flatten()

    def function_gradient(self, position: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Evaluate energy and gradient together, which is what the optimisers use.

        Parameters
        ----------
        position
            Flattened coordinates.

        Returns
        -------
        tuple[float, numpy.ndarray]
            Energy in eV and the flattened gradient.
        """
        with self._noting_errors():
            self.atoms.set_positions(position.reshape(-1, 3))
            forces = np.asarray(self.atoms.get_forces(), dtype=float)
            return float(self.atoms.get_potential_energy()), -forces.flatten()


def _search(
    symbols: list[str], start: np.ndarray, potential: Potential, seed: int
) -> tuple[KineticTransitionNetwork, list[Atoms]]:
    """
    Run one landscape search and return the network it found.

    Parameters
    ----------
    symbols
        Chemical symbols.
    start
        Flattened starting coordinates, the single conformer the search is given.
    potential
        Potential to search on.
    seed
        Seed for this run.

    Returns
    -------
    tuple
        The ``KineticTransitionNetwork`` of minima and transition states found,
        and every saddle guess that came to nothing, with where Sella left it.
    """
    # topsearch writes the network it has so far (min.data, ts.data, their
    # coordinates and the pair list) to the working directory as it goes,
    # without being asked, so the search is run in a scratch directory to
    # keep those out of the user's. Nothing the search reads is addressed
    # by a relative path.
    with TemporaryDirectory() as scratch, chdir(Path(scratch)):
        # Building a model can reseed the global generators -- fairchem's does --
        # so the seed is set after the potential exists, not before.
        set_global_seed(seed)

        comparer = MolecularSimilarity(
            distance_criterion=SAME_STRUCTURE,
            energy_criterion=ENERGY_CRITERION,
            weighted=False,
            keep_symmetry_copies=KEEP_SYMMETRY_COPIES,
        )
        network = KineticTransitionNetwork()
        coords = MolecularCoordinates(symbols, start.copy())

        saddle_search = _SellaSaddleSearch(
            potential,
            ts_conv_crit=TS_CONV_CRIT,
            ts_steps=TS_STEPS,
            pushoff=PUSHOFF,
            steepest_descent_conv_crit=STEEPEST_DESCENT_CONV_CRIT,
        )
        explorer = NetworkSampling(
            ktn=network,
            coords=coords,
            global_optimiser=BasinHopping(
                ktn=network,
                potential=potential,
                similarity=comparer,
                step_taking=MolecularPerturbation(
                    max_displacement=MAX_DISPLACEMENT, max_bonds=MAX_BONDS
                ),
                # topsearch minimises through this class's function_gradient,
                # the same route the stationary point benchmark takes, so a
                # minimum here is converged by the same criterion as one there.
                # Its "ase" alternative would instead drive ASE's own LBFGS to
                # an fmax, which is a different quantity from the projected
                # gradient this tolerance refers to.
                opt_method="scipy",
                max_minimisation_steps=MAX_MINIMISATION_STEPS,
            ),
            single_ended_search=saddle_search,
            double_ended_search=NudgedElasticBand(
                potential=potential,
                force_constant=NEB_FORCE_CONSTANT,
                image_density=NEB_IMAGE_DENSITY,
                max_images=NEB_MAX_IMAGES,
                neb_conv_crit=NEB_CONV_CRIT,
            ),
            similarity=comparer,
            max_connection_attempts_per_pair=MAX_CONNECTION_ATTEMPTS,
        )

        explorer.get_minima(
            coords=coords,
            n_steps=BASIN_HOPPING_STEPS,
            conv_crit=MINIMISE_CONV_CRIT,
            temperature=BASIN_HOPPING_TEMPERATURE,
            test_valid=True,
        )
        explorer.get_transition_states(
            method="ClosestEnumeration",
            neighbours=NEIGHBOURS,
            remove_bounds_minima=False,
        )
        return network, saddle_search.failed


def _frames(
    network: KineticTransitionNetwork, symbols: list[str], molecule: str, seed: int
) -> list[Atoms]:
    """
    Convert a found network into structures to write out.

    Every minimum and every transition state the search produced, whether or
    not the reference has anything like it. What the model invents is as much
    the result as what it recovers.

    Parameters
    ----------
    network
        The network found by one search.
    symbols
        Chemical symbols.
    molecule
        Molecule name.
    seed
        Seed this came from.

    Returns
    -------
    list[ase.atoms.Atoms]
        Minima followed by transition states.
    """
    frames: list[Atoms] = []
    for index in list(network.G.nodes):
        atoms = Atoms(symbols, network.get_minimum_coords(index).reshape(-1, 3))
        atoms.info.update(
            molecule=molecule,
            seed=seed,
            kind="minimum",
            label=f"min{index:02d}",
            mlip_energy_ev=float(network.get_minimum_energy(index)),
        )
        frames.append(atoms)
    for plus, minus, edge in list(network.G.edges):
        atoms = Atoms(symbols, network.get_ts_coords(plus, minus, edge).reshape(-1, 3))
        atoms.info.update(
            molecule=molecule,
            seed=seed,
            kind="transition_state",
            label=f"ts{plus}_{minus}_{edge}",
            connects=f"{plus},{minus}",
            mlip_energy_ev=float(network.get_ts_energy(plus, minus, edge)),
        )
        frames.append(atoms)
    return frames


def _unit_path(out_dir: Path, molecule: str, start: int, suffix: str) -> Path:
    """
    Get the path of one of a start's output files.

    Parameters
    ----------
    out_dir
        The model's output directory.
    molecule
        Molecule key.
    start
        Start index.
    suffix
        Which file: ``FOUND_SUFFIX``, ``FAILED_SUFFIX``, ``CHECKS_SUFFIX`` or
        ``FAILED_SEARCHES_SUFFIX``.

    Returns
    -------
    pathlib.Path
        Path of that file.
    """
    return out_dir / f"{molecule}_start{start}{suffix}"


@contextmanager
def _atomic(destination: Path) -> Iterator[Path]:
    """
    Write a file so that it appears whole or not at all.

    The block writes to a new sibling file, which is flushed to disk and then
    replaces ``destination`` once the block finishes. A crash part-way leaves
    nothing at ``destination``, so a half-written file can neither be read as a
    result nor stop the start being rerun. The sibling's name is unique, so two
    runs writing the same file do not share it, and ends in ``.partial``, which
    no output glob matches.

    Parameters
    ----------
    destination
        Final path of the file.

    Yields
    ------
    pathlib.Path
        Path to write the file to.
    """
    descriptor, name = mkstemp(
        dir=destination.parent, prefix=f"{destination.name}.", suffix=".partial"
    )
    os.close(descriptor)
    partial = Path(name)
    try:
        # mkstemp makes the file private to its owner; the output gets the
        # permissions any other file written here would.
        partial.chmod(0o666 & ~_UMASK)
        yield partial
        with partial.open("rb") as written:
            os.fsync(written.fileno())
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def _finished(out_dir: Path, molecule: str, start: int) -> bool:
    """
    Check whether a start's search is done, with a result the analysis scores.

    It is done once its found file has something in it, or, with no found
    file, its failure record says it ran and found nothing, which is the
    model's own result. An empty found file is not done, whatever lies beside
    it: the analysis would read it before any record. A search that raised is
    not done, nor is one whose record cannot say.

    Parameters
    ----------
    out_dir
        The model's output directory.
    molecule
        Molecule key.
    start
        Start index.

    Returns
    -------
    bool
        Whether the start is done.
    """
    found = _unit_path(out_dir, molecule, start, FOUND_SUFFIX)
    if found.exists():
        return found.stat().st_size > 0
    try:
        failure = _unit_path(out_dir, molecule, start, FAILED_SUFFIX).read_text()
        return json.loads(failure)["raised"] is False
    except Exception:
        return False


def _needs_search(out_dir: Path, molecule: str, start: int) -> bool:
    """
    Check whether a start is still to be searched, clearing an empty found file.

    An empty found file is what a write cut short left behind before writes
    were atomic, and it is removed here: the analysis lets a found file outrank
    a failure record, so left beside the record of a rerun that failed, it
    would void the model for good.

    Parameters
    ----------
    out_dir
        The model's output directory.
    molecule
        Molecule key.
    start
        Start index.

    Returns
    -------
    bool
        Whether the start is not ``_finished``.
    """
    found = _unit_path(out_dir, molecule, start, FOUND_SUFFIX)
    if found.exists() and found.stat().st_size == 0:
        found.unlink()
    return not _finished(out_dir, molecule, start)


def _describe(exc: Exception) -> str:
    """
    Describe an exception by its type and message.

    Parameters
    ----------
    exc
        The exception.

    Returns
    -------
    str
        ``"<ExceptionType>: <message>"``.
    """
    return f"{type(exc).__name__}: {exc}"


def _record_failure(
    out_dir: Path, molecule: str, start: int, seed: int, error: str, raised: bool
) -> None:
    """
    Warn that a start failed, and record it in ``<molecule>_start<i>_failed.json``.

    The record is what tells a start that ran and failed apart from one that
    never ran, and says which way it failed. The analysis counts a search that
    found nothing as one, and voids the model's metrics for a search that
    raised, as for a start with no file at all.

    Parameters
    ----------
    out_dir
        The model's output directory, which is named after the model.
    molecule
        Molecule key.
    start
        Start index.
    seed
        Seed the start was given.
    error
        What went wrong.
    raised
        Whether the search raised, rather than finding nothing.
    """
    warn(f"{out_dir.name} {molecule} start {start} failed: {error}", stacklevel=3)
    record = {
        "molecule": molecule,
        "start": start,
        "seed": seed,
        "error": error,
        "raised": raised,
    }
    with _atomic(_unit_path(out_dir, molecule, start, FAILED_SUFFIX)) as partial:
        partial.write_text(json.dumps(record), encoding="utf8")


def _starts(
    molecule: _Molecule, starts_dir: Path, calc: Calculator
) -> tuple[list[str], _AseCalculatorPotential, list[tuple[Atoms, int]]]:
    """
    Read a molecule's starting conformers and build the potential they share.

    Parameters
    ----------
    molecule
        Molecule to search.
    starts_dir
        Directory holding the starting conformers.
    calc
        ASE calculator to search with.

    Returns
    -------
    tuple[list[str], _AseCalculatorPotential, list[tuple[ase.atoms.Atoms, int]]]
        Chemical symbols, the potential, and each start's conformer and seed.
    """
    # The starts are named by the same stem as the reference structure,
    # which is not always the molecule name: salicylic_acid is
    # salicylic.xyz, and so salicylic_starts.xyz.
    stem = Path(molecule.xyz).stem
    conformers = read(starts_dir / f"{stem}_starts.xyz", index=":")[:STARTS]
    symbols = conformers[0].get_chemical_symbols()
    potential = _AseCalculatorPotential(symbols, calc)
    return symbols, potential, list(zip(conformers, SEED_OFFSETS, strict=True))


def _raise_if_carried_on_past_errors(
    errors: list[str], failed_searches: list[Atoms]
) -> None:
    """
    Raise if the search carried on past an error, which leaves it no result.

    topsearch skips a connection attempt that raises, and the saddle search
    keeps a guess that raised as a failed one, so a search can finish after
    an error. What the attempt would have found is unknown, so the search
    counts as one that raised rather than as one that found less. The saddle
    search does not tell the model's errors from Sella's own, so either
    counts. A saddle search that failed without an error -- out of steps,
    say -- is the model's result.

    Parameters
    ----------
    errors
        The errors the model raised during the search, described.
    failed_searches
        Every saddle guess that came to nothing, as ``_search`` returns them.

    Raises
    ------
    RuntimeError
        If the search carried on past any error.
    """
    passed_over = errors + [
        f"a saddle search on {atoms.info['tag']} raised (see its warning)"
        for atoms in failed_searches
        if atoms.info["failure"] == "error"
    ]
    if passed_over:
        raise RuntimeError(f"the search carried on past an error: {passed_over[0]}")


def _search_start(
    out_dir: Path,
    molecule: str,
    start: int,
    seed: int,
    conformer: Atoms,
    symbols: list[str],
    potential: _AseCalculatorPotential,
) -> bool:
    """
    Search from one start, and write what it found or why it failed.

    A search or a conversion of its network that raises fails the start, as do
    a search that carried on past an error (``_raise_if_carried_on_past_errors``)
    and one that finds nothing at all. A start whose results cannot be
    written is not failed but left missing, and the run stops. Both that and a
    success remove any failure record left by an earlier run.

    Parameters
    ----------
    out_dir
        The model's output directory.
    molecule
        Molecule key.
    start
        Start index.
    seed
        Seed for this start.
    conformer
        The conformer the search starts from.
    symbols
        Chemical symbols.
    potential
        Potential to search on, shared by the molecule's starts.

    Returns
    -------
    bool
        Whether the search raised.

    Raises
    ------
    RuntimeError
        If the start's results cannot be written.
    """
    potential.errors.clear()
    try:
        network, failed_searches = _search(
            symbols, conformer.get_positions().flatten(), potential, seed
        )
        _raise_if_carried_on_past_errors(potential.errors, failed_searches)
        frames = _frames(network, symbols, molecule, seed)
        for atoms in frames + failed_searches:
            atoms.info["start"] = start
            atoms.info["start_frame"] = int(conformer.info.get("frame", -1))
        for atoms in failed_searches:
            atoms.info["molecule"] = molecule
    except Exception as exc:
        _record_failure(out_dir, molecule, start, seed, _describe(exc), raised=True)
        return True
    try:
        failed = _unit_path(out_dir, molecule, start, FAILED_SEARCHES_SUFFIX)
        if failed_searches:
            with _atomic(failed) as partial:
                write(partial, failed_searches, format="extxyz")
        else:
            # Nor is one left from an earlier run, which it would misrepresent.
            failed.unlink(missing_ok=True)
        if frames:
            found = _unit_path(out_dir, molecule, start, FOUND_SUFFIX)
            with _atomic(found) as partial:
                write(partial, frames, format="extxyz")
    except Exception as exc:
        # Like starts that cannot be read, this says nothing about the model, so
        # nothing is recorded as if the search had failed. Left missing, with
        # nothing of it beside -- an earlier run's failure record goes too --
        # the model scores NaN until a rerun searches it again. The run stops,
        # as when a failure cannot be recorded: the next start would most likely
        # meet the same full disk, after hours of searching. The message carries
        # the cause, which does not survive the trip back from a fresh process.
        for suffix in (FAILED_SUFFIX, FAILED_SEARCHES_SUFFIX):
            _unit_path(out_dir, molecule, start, suffix).unlink(missing_ok=True)
        raise RuntimeError(
            f"{out_dir.name} {molecule} start {start}: results not written, "
            f"left missing to be searched again: {_describe(exc)}"
        ) from exc
    if not frames:
        _record_failure(out_dir, molecule, start, seed, NOTHING_FOUND, raised=False)
        return False
    _unit_path(out_dir, molecule, start, FAILED_SUFFIX).unlink(missing_ok=True)
    return False


def _search_record(model_name: str) -> dict[str, Any]:
    """
    Describe what a model's searches depend on, as ml-peg's run log would.

    Parameters
    ----------
    model_name
        Name of the model.

    Returns
    -------
    dict[str, Any]
        The benchmark, the model, the protocol version and the model's
        definition, in the fields ``stale_reasons`` reads.
    """
    return {
        "benchmark": benchmark_id(Path(__file__)),
        "model": model_name,
        "protocol": {"version": CALC_VERSION},
        "model_config": model_config(model_name),
    }


def _valid_record(model_name: str, out_dir: Path) -> dict[str, Any] | None:
    """
    Read a model's search record, if it is a whole one, of this model.

    ``stale_reasons`` skips any comparison whose field is missing, so a record
    without one would pass as current for good. A record of another model or
    benchmark, as one copied with its folder would be, is not this one's.

    Parameters
    ----------
    model_name
        Name of the model.
    out_dir
        The model's output directory.

    Returns
    -------
    dict[str, Any] | None
        The record; None if there is none, or it cannot be read, is not shaped
        as one, names another model or benchmark, lacks an integer protocol
        version, or lacks the model definition's digest while the model has
        one.
    """
    try:
        record = json.loads((out_dir / SEARCH_RECORD).read_text())
    except (OSError, ValueError):
        return None
    if not (
        isinstance(record, dict)
        and isinstance(record.get("protocol"), dict)
        and isinstance(record.get("model_config"), dict)
    ):
        return None
    current = _search_record(model_name)
    version = record["protocol"].get("version")
    if not (
        record.get("benchmark") == current["benchmark"]
        and record.get("model") == model_name
        # A string would compare unequal to the integer, and clear them.
        and isinstance(version, int)
        and not isinstance(version, bool)
    ):
        return None
    digest = record["model_config"].get("config_sha256")
    if digest is None and current["model_config"]["config_sha256"] is not None:
        return None
    return record


def _stale(model_name: str, out_dir: Path) -> list[str]:
    """
    Say what has changed since a model's searches were run.

    Parameters
    ----------
    model_name
        Name of the model.
    out_dir
        The model's output directory.

    Returns
    -------
    list[str]
        Each change to the protocol or the model's definition, empty if there
        is none; ``NOT_SEARCHED`` alone if nothing has been searched.

    Raises
    ------
    RuntimeError
        If the directory holds searches without a valid record: they are
        neither resumed nor deleted.
    """
    record = _valid_record(model_name, out_dir)
    if record is not None:
        # Judged against the models file in use, not the one the record names.
        return stale_reasons(record, models.models_file)
    if _unit_files(out_dir):
        raise RuntimeError(
            f"{out_dir} holds searches without a valid {SEARCH_RECORD} (missing, "
            "unreadable, incomplete, or of another model or benchmark), so they "
            "are neither resumed nor deleted: delete them to search again."
        )
    return [NOT_SEARCHED]


def _unit_files(out_dir: Path) -> list[Path]:
    """
    List every file the searches and checks of a model wrote.

    Parameters
    ----------
    out_dir
        The model's output directory.

    Returns
    -------
    list[pathlib.Path]
        Found files, failure records, checks and failed saddle searches.
    """
    return sorted(
        path for suffix in UNIT_SUFFIXES for path in out_dir.glob(f"*{suffix}")
    )


def _resume_or_clear(model_name: str, out_dir: Path) -> None:
    """
    Keep a model's searches to resume, if this protocol and model ran them.

    Searches run under another are cleared, with their checks, so that a
    rerun never pools them with its own. Searches without a valid record stop
    the run (``_stale``).

    Parameters
    ----------
    model_name
        Name of the model.
    out_dir
        The model's output directory.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    reasons = _stale(model_name, out_dir)
    if not reasons:
        return
    outputs = _unit_files(out_dir)
    if outputs:
        warn(
            f"{model_name}: cleared {len(outputs)} files of searches run under "
            f"another protocol or model: {'; '.join(reasons)}",
            stacklevel=2,
        )
        for path in outputs:
            path.unlink()
    record = json.dumps(_search_record(model_name), default=str)
    with _atomic(out_dir / SEARCH_RECORD) as partial:
        partial.write_text(record, encoding="utf8")


@pytest.mark.multi_day
@pytest.mark.parametrize("mlip", MODELS.items())
def test_landscape_search(mlip: tuple[str, Any]) -> None:
    """
    Search each molecule's landscape from a single starting conformer.

    Multi-day: on an NVIDIA H200, one search takes ten minutes to seven and a
    half hours with the MACE models measured, and the thirty searches of one
    model add up to 45 to 78 hours run four to a GPU. The searches are
    independent, so the wall time is a scheduling question rather than a
    floor.

    The searches run in a process of their own, which builds the model's
    calculator again, so that Sella is never imported into this one (see
    ``_run_in_fresh_process``). Searches left by a run under another protocol
    or model are cleared here first.

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    _resume_or_clear(mlip[0], OUT_PATH / mlip[0])
    _run_in_fresh_process(_landscape_search, *mlip, _starts_dir())


def _landscape_search(model_name: str, model: Any, starts_dir: Path) -> None:
    """
    Search each molecule's landscape, for ``test_landscape_search``.

    Parameters
    ----------
    model_name
        Name of the model, which names its output folder.
    model
        Model from the registry, whose calculator is built here.
    starts_dir
        Directory holding the starting conformers (see ``_starts_dir``).

    Raises
    ------
    RuntimeError
        Once every other start is done, if any start could not be read, and
        through ``_fail_if_raised`` if any search raised.
    """
    calc = model.get_calculator(precision="high")
    out_dir = OUT_PATH / model_name
    unread: list[str] = []
    searched = raised = 0

    for molecule in MOLECULES:
        # One file per start, not one per molecule. The searches are
        # independent and comparing them is part of reading the result, so
        # they are kept apart here and merged in the analysis. A start that
        # fails leaves a record saying so, rather than silently fewer rows; one
        # whose results cannot be written stops the run instead. A start whose
        # structures are written, or that found nothing, is done; one that
        # raised, an unwritten one, or one that left an empty file, is tried
        # again.
        try:
            symbols, potential, starts = _starts(molecule, starts_dir, calc)
        except Exception as exc:
            # The starts could not be read: the data or the environment, not
            # the model, and no search ran, so none is recorded. Left missing,
            # the model scores NaN until a rerun finds them.
            warn(
                f"{model_name} {molecule.key}: starts not read, no search run: "
                f"{_describe(exc)}",
                stacklevel=2,
            )
            unread.append(molecule.key)
            continue

        for start, (conformer, seed) in enumerate(
            tqdm(
                starts,
                desc=f"{model_name} {molecule.key} search",
                unit="start",
                disable=not sys.stderr.isatty(),
            )
        ):
            if not _needs_search(out_dir, molecule.key, start):
                continue
            searched += 1
            raised += _search_start(
                out_dir, molecule.key, start, seed, conformer, symbols, potential
            )
    if unread:
        raise RuntimeError(
            f"{model_name}: the starts of {', '.join(unread)} could not be read, "
            "so were not searched; a rerun searches them."
        )
    _fail_if_raised(model_name, raised, searched, "searches")


def _check(calc: Calculator, atoms: Atoms) -> tuple[float, np.ndarray]:
    """
    Evaluate one found structure under the model, where it is.

    Parameters
    ----------
    calc
        ASE calculator to evaluate with.
    atoms
        The structure.

    Returns
    -------
    tuple[float, numpy.ndarray]
        The largest force on any atom, in eV/A, and the model's Cartesian
        Hessian in eV/A^2.
    """
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    gradient = _AseCalculatorPotential(symbols, calc).gradient(positions.flatten())
    max_force = float(np.linalg.norm(gradient.reshape(-1, 3), axis=1).max())
    return max_force, _model_hessian(calc, symbols, positions)


def _checks(
    calc: Calculator,
    frames: list[Atoms],
    labels: list[str],
    where: str,
    stored: dict[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    """
    Evaluate every structure of one start, each on its own.

    A structure the model fails on is flagged, with a NaN force and an all-NaN
    Hessian; the others are unaffected. A structure that earlier checks of the
    same found file evaluated without failing keeps that result, so a model
    that always fails on one structure costs that structure on each run, not
    the whole file.

    Parameters
    ----------
    calc
        ASE calculator to evaluate with.
    frames
        The structures, as the found file holds them.
    labels
        Each structure's label.
    where
        Model and file, for warnings.
    stored
        Earlier checks of this same found file, or None.

    Returns
    -------
    dict[str, numpy.ndarray]
        ``max_force`` and ``failed``, one entry per structure in file order,
        and ``hessian_<label>`` for every structure.
    """
    max_force = np.full(len(frames), np.nan)
    failed = np.zeros(len(frames), dtype=bool)
    hessians: dict[str, np.ndarray] = {}
    for index, (atoms, label) in enumerate(zip(frames, labels, strict=True)):
        if stored is not None and not stored["failed"][index]:
            max_force[index] = stored["max_force"][index]
            hessians[f"hessian_{label}"] = stored[f"hessian_{label}"]
            continue
        try:
            max_force[index], hessian = _check(calc, atoms)
        except Exception as exc:
            warn(f"{where}: check failed on {label}: {_describe(exc)}", stacklevel=2)
            failed[index] = True
            hessian = np.full((3 * len(atoms),) * 2, np.nan)
        hessians[f"hessian_{label}"] = hessian
    return {"max_force": max_force, "failed": failed, **hessians}


def _stored_checks(checks: Path, digest: str) -> dict[str, np.ndarray] | None:
    """
    Read a start's earlier checks, if they were made of this found file.

    Parameters
    ----------
    checks
        The start's checks file.
    digest
        SHA-256 of its found file as it is now.

    Returns
    -------
    dict[str, numpy.ndarray] | None
        Every array the checks hold; None if there are none, they cannot be
        read, or they were made of a different found file or before checks
        carried a fingerprint.
    """
    try:
        with np.load(checks) as data:
            stored = {key: data[key] for key in data.files}
        same = str(stored["found_sha256"]) == digest and "failed" in stored
    except Exception:
        return None
    return stored if same else None


@pytest.mark.multi_day
@pytest.mark.parametrize("mlip", MODELS.items())
def test_check_found_structures(mlip: tuple[str, Any]) -> None:
    """
    Evaluate every structure the search found, under the model that found it.

    The search keeps what its own convergence tests accept, which is looser
    than what the analysis counts as a minimum or a saddle. For each structure,
    in found-file order, this records the largest force on any atom and the
    model's Cartesian Hessian, computed as the stationary points benchmark
    computes it, for the analysis to judge the structure by. Structures are
    evaluated where they are and never moved.

    The results go to ``<molecule>_start<i>_checks.npz`` beside each found
    file, with the SHA-256 of the found file they were made from. A start is
    redone when that no longer matches; when it matches, only the structures
    that failed are tried again. A structure the model raises on, a file that
    cannot be read or whose checks cannot be saved, or a search that is not
    finished, fails the test once every other file is checked, so that the
    step is rerun with the search. Searches run under another protocol or
    model, or without a valid record of what they ran under, are not checked
    at all.

    Marked multi-day with the search it judges, since the analysis voids a
    model without its checks, so that one flag runs the benchmark end to end.
    On its own it takes roughly one to five hours per model: each structure
    costs a finite-difference Hessian of 6N force calls, the 3 Nov searches
    found 690 to 966 structures per model, and the stationary points
    benchmark's Hessians took 5.5 to 18 s each on an H200, MACE to UMA.

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    model_name, model = mlip
    out_dir = OUT_PATH / model_name
    reasons = _stale(model_name, out_dir)
    if reasons:
        raise RuntimeError(
            f"{model_name}'s searches are not current ({'; '.join(reasons)}): "
            "run the search, which clears stale ones, then this step."
        )
    calc = model.get_calculator(precision="high")
    found_files = sorted(out_dir.glob(f"*{FOUND_SUFFIX}"))
    unreadable: list[str] = []
    corrupt: list[str] = []
    unsaved: list[str] = []
    structures = failed = 0

    for found in tqdm(
        found_files,
        desc=f"{model_name} checks",
        unit="start",
        disable=not sys.stderr.isatty(),
    ):
        checks = found.with_name(found.name.removesuffix(FOUND_SUFFIX) + CHECKS_SUFFIX)
        where = f"{model_name} {found.name}"
        try:
            # Hashed and parsed from the same bytes, so the fingerprint is of
            # exactly what was checked.
            content = found.read_bytes()
        except OSError as exc:
            # Perhaps passing, as a network filesystem's can be: kept.
            warn(f"{where}: not read, not checked: {_describe(exc)}", stacklevel=2)
            unreadable.append(found.name)
            continue
        try:
            digest = hashlib.sha256(content).hexdigest()
            # A failure may be transient -- a GPU out of memory, say -- so
            # checks with one are not final: the structures that failed are
            # tried again.
            stored = _stored_checks(checks, digest)
            if stored is not None and not stored["failed"].any():
                continue
            frames = read(StringIO(content.decode()), index=":", format="extxyz")
            if not frames:
                raise ValueError("it holds no structures")
            labels = [atoms.info["label"] for atoms in frames]
            kinds = [atoms.info["kind"] for atoms in frames]
        except Exception as exc:
            warn(f"{where}: corrupt, not checked: {_describe(exc)}", stacklevel=2)
            corrupt.append(found.name)
            continue
        arrays = _checks(calc, frames, labels, where, stored)
        structures += len(frames)
        failed += int(np.count_nonzero(arrays["failed"]))
        try:
            with _atomic(checks) as partial, partial.open("wb") as handle:
                np.savez(
                    handle,
                    labels=np.array(labels, dtype=str),
                    kinds=np.array(kinds, dtype=str),
                    found_sha256=np.array(digest),
                    **arrays,
                )
        except Exception as exc:
            warn(f"{where}: checks not written: {_describe(exc)}", stacklevel=2)
            unsaved.append(found.name)

    units = [(m.key, start) for m in MOLECULES for start in range(STARTS)]
    unfinished = [unit for unit in units if not _finished(out_dir, *unit)]
    problems = []
    if unreadable:
        problems.append(
            f"{len(unreadable)} of {len(found_files)} found files could not be "
            f"read, such as {unreadable[0]}; a rerun checks them"
        )
    if corrupt:
        problems.append(
            f"{len(corrupt)} of {len(found_files)} found files are corrupt, such "
            f"as {corrupt[0]}; delete them, then rerun the search and this step"
        )
    if unsaved:
        problems.append(
            f"the checks of {len(unsaved)} of {len(found_files)} found files were "
            f"not saved, such as {unsaved[0]}; a rerun checks them"
        )
    if unfinished:
        (key, start), count = unfinished[0], len(unfinished)
        problems.append(
            f"{count} of {len(units)} searches are not finished, such as {key} "
            f"start {start}; rerun the search, then this step"
        )
    if failed:
        problems.append(
            f"raised on {failed} of {structures} found structures; their checks "
            "say which, and a rerun tries them again"
        )
    if problems:
        raise RuntimeError(f"{model_name}: {'; '.join(problems)}.")
