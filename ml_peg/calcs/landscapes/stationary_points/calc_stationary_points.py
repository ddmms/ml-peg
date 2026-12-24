"""
Evaluate MLIPs on the DFT stationary points of Landscape17.

Hands a model the reference minima and transition states, with the DFT Hessian
of each, and measures what survives contact with it: forces there, how far each
structure drifts when reconverged, whether its saddles still connect the same
minima, and how its curvature compares. Nothing here searches for new
structures -- the companion ``landscape_search`` benchmark asks whether a model
can find the landscape unaided.

Every model is requested in float64, via
``get_calculator(precision="high")``. That matters rather than being a
preference: the saddle search takes its curvature from finite differences of
forces, which in float32 are dominated by noise. A backend that cannot run in
float64 ignores the request and is held to the same criteria at its own
precision, as the user guide says.

See the Landscapes benchmark documentation for what each test measures and
why the results are reported as distributions, per molecule.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
import hashlib
from importlib.util import find_spec
import multiprocessing
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import shutil
import sys
from threading import Thread
from traceback import format_exception
from typing import Any
from warnings import catch_warnings, simplefilter, warn, warn_explicit

from ase.atoms import Atoms
from ase.io import read, write
import numpy as np
import pytest
from scipy.spatial.distance import pdist
from tqdm.auto import tqdm

from ml_peg.analysis.landscapes.stationary_points.hessian_metrics import (
    SETTLED_FORCE,
    internal_basis,
    internal_curvatures,
    is_first_order,
    is_minimum,
)
from ml_peg.analysis.landscapes.stationary_points.records import (
    CONNECTIVITY,
    RELAXATION,
    SAME_STRUCTURE,
    SEARCH,
)
from ml_peg.calcs.utils.utils import download_github_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

pytest.importorskip("topsearch", reason="Please install the `topsearch` group")
# Sella is looked for here but imported only in the process the saddle searches
# run in (see ``_run_in_fresh_process``): importing it reconfigures JAX for the
# whole process, and a pytest session runs every benchmark, JAX models included.
if find_spec("sella") is None:
    pytest.skip("Please install the `topsearch` group", allow_module_level=True)

from topsearch.data.coordinates import MolecularCoordinates  # noqa: E402
from topsearch.data.kinetic_transition_network import (  # noqa: E402
    KineticTransitionNetwork,
)
from topsearch.minimisation import lbfgs  # noqa: E402
from topsearch.potentials.potential import Potential  # noqa: E402
from topsearch.similarity.molecular_similarity import (  # noqa: E402
    MolecularSimilarity,
)
from topsearch.transition_states.hybrid_eigenvector_following import (  # noqa: E402
    HybridEigenvectorFollowing,
)
from topsearch.utils.random import set_global_seed  # noqa: E402

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 2

DATA_URI = (
    "https://github.com/VladCarare/mlp-landscapes/releases/download/"
    "landscape17-data-v3-omol-level"
)
# Each archive unpacks to a directory of its own name.
DATA_NAME = "Landscape17_v3_omol_level"
HESSIAN_NAME = "landscape17_hessians_v3_omol_level"
# Each archive's SHA-256, as GitHub reports it for the release's asset, checked
# whenever the archive is used: a release's assets can be replaced under the
# same tag.
ARCHIVE_SHA256 = {
    DATA_NAME: "b26deefcb0c066ed55852b11395a7032d85227da70e4a9ea4af13e44b6a8dbe4",
    HESSIAN_NAME: "51281d20dbfbb3d5fbd700c61f1827b64ad846a969719cf38fdcb62a6238642d",
    # The landscape search's starting conformers.
    "landscape17_starts": (
        "06551a231b536193ccb082c28833408003a5ecdf4a4bdf26a29bef1febd15e4e"
    ),
}

# Every Landscape17 molecule is a neutral closed-shell singlet.
CHARGE = 0
SPIN = 1


@dataclass(frozen=True)
class _Molecule:
    """
    One Landscape17 molecule.

    Attributes
    ----------
    key
        Name used for outputs and metrics.
    directory
        Directory name inside the archive.
    xyz
        Basename of the reference structure, which supplies the element order.
        It does not always match the directory name.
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


def _download(name: str) -> Path:
    """
    Fetch and extract one of the release's archives, checking it is the release's.

    Parameters
    ----------
    name
        The archive's name, which is also the directory it unpacks to.

    Returns
    -------
    pathlib.Path
        The directory it unpacked to.

    Raises
    ------
    RuntimeError
        If the archive's SHA-256 is not ``ARCHIVE_SHA256``'s. The archive, the
        shared downloader's stamp and what it unpacked are removed first, so
        the next run downloads it again.
    """
    # The shared downloader returns the folder it keeps the archive in.
    directory = download_github_data(filename=f"{name}.zip", github_uri=DATA_URI)
    archive = directory / f"{name}.zip"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256[name]:
        shutil.rmtree(directory / name, ignore_errors=True)
        archive.with_suffix(".zip.extracted").unlink(missing_ok=True)
        archive.unlink(missing_ok=True)
        raise RuntimeError(
            f"{archive} had SHA-256 {digest}, not the release's "
            f"{ARCHIVE_SHA256[name]}; removed, with what it unpacked, to be "
            "downloaded again. If that fails too, the release has changed and "
            "this benchmark was not built on it."
        )
    return directory / name


# Cached because this is called once per molecule per model, and each call
# would otherwise check every file the archive unpacked, and hash it.
@cache
def _data_dir() -> Path:
    """
    Fetch and extract the Landscape17 archive.

    Returns
    -------
    pathlib.Path
        Directory holding the six molecule directories.
    """
    return _download(DATA_NAME)


def _stationary_points(data_dir: Path, molecule: _Molecule) -> list[Atoms]:
    """
    Read a molecule's minima and transition states from the reference network.

    Parameters
    ----------
    data_dir
        Directory holding the extracted archive.
    molecule
        Molecule to read.

    Returns
    -------
    list[ase.atoms.Atoms]
        Minima followed by transition states, each carrying its reference
        energy and its role in ``atoms.info``.
    """
    path = data_dir / molecule.directory
    symbols = read(path / molecule.xyz).get_chemical_symbols()

    network = KineticTransitionNetwork()
    network.read_network(text_path=f"{path}/", text_string="")

    frames: list[Atoms] = []
    for index in list(network.G.nodes):
        atoms = Atoms(symbols, network.get_minimum_coords(index).reshape(-1, 3))
        atoms.info.update(
            molecule=molecule.key,
            kind="minimum",
            label=f"min{index:02d}",
            ref_energy_ev=float(network.get_minimum_energy(index)),
        )
        frames.append(atoms)

    for plus, minus, edge in list(network.G.edges):
        atoms = Atoms(symbols, network.get_ts_coords(plus, minus, edge).reshape(-1, 3))
        atoms.info.update(
            molecule=molecule.key,
            kind="transition_state",
            label=f"ts{plus}_{minus}_{edge}",
            connects=f"{plus},{minus}",
            ref_energy_ev=float(network.get_ts_energy(plus, minus, edge)),
        )
        frames.append(atoms)

    return frames


def _finite(values: object, what: str) -> np.ndarray:
    """
    Get a model's output as floats, raising if any is NaN or infinite.

    A model that returns one is broken there, as one that raises is, and it is
    recorded the same way: as an error, which is no result and fails the run,
    so that it is rerun.

    Parameters
    ----------
    values
        The energy, forces or Hessian.
    what
        Which, for the error.

    Returns
    -------
    numpy.ndarray
        The values, as floats.
    """
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"the model gave a non-finite value in its {what}")
    return values


def _evaluate(calc, frames: list[Atoms], description: str) -> tuple[list[Atoms], int]:
    """
    Run single points over a set of frames, recording failures as NaN.

    The energy and the forces fail apart, so that a model that gives one and
    raises on the other loses only the metric built on the other.

    Parameters
    ----------
    calc
        ASE calculator to evaluate with.
    frames
        Structures to evaluate.
    description
        Label for the progress bar.

    Returns
    -------
    tuple[list[ase.atoms.Atoms], int]
        Copies of the inputs with ``mlip_energy_ev`` and ``mlip_forces`` set;
        and how many structures the model raised on.
    """
    iterator = frames
    if sys.stderr.isatty():
        iterator = tqdm(frames, desc=description, unit="pt", leave=False)

    results: list[Atoms] = []
    errors = 0
    for atoms in iterator:
        predicted = atoms.copy()
        predicted.calc = calc
        predicted.info["charge"] = CHARGE
        predicted.info["spin"] = SPIN

        out_atoms = atoms.copy()
        label = atoms.info["label"]
        failed = False
        try:
            energy = _finite(predicted.get_potential_energy(), "energy")
            out_atoms.info["mlip_energy_ev"] = float(energy)
        except Exception as exc:
            warn(f"{description}: energy failed on {label}: {exc}", stacklevel=2)
            out_atoms.info["mlip_energy_ev"] = np.nan
            failed = True
        try:
            forces = _finite(predicted.get_forces(), "forces")
        except Exception as exc:
            warn(f"{description}: forces failed on {label}: {exc}", stacklevel=2)
            forces = np.full((len(atoms), 3), np.nan)
            failed = True
        out_atoms.arrays["mlip_forces"] = forces
        errors += failed
        results.append(out_atoms)
    return results, errors


def _fail_if_raised(model_name: str, n_raised: int, total: int, what: str) -> None:
    """
    Fail the test, once its outputs are written, if the model raised anywhere.

    An error is no result: each is recorded where it happened, for the analysis
    to void the metrics it touches, and the rest of the run carries on. Failing
    at the end then makes ml-peg's run log say the calculation failed, so the
    analysis leaves the model out until it is rerun, and ``--skip-completed``
    reruns it. A model that raises at a structure every time stays out.

    Parameters
    ----------
    model_name
        The model.
    n_raised
        How many of the structures it raised on.
    total
        How many structures there were.
    what
        What the structures are, plural.

    Raises
    ------
    RuntimeError
        If ``n_raised`` is not zero.
    """
    if n_raised:
        raise RuntimeError(
            f"{model_name} raised on {n_raised} of {total} {what}; their records "
            "say where, and a rerun tries them again."
        )


@pytest.mark.slow
@pytest.mark.parametrize("mlip", MODELS.items())
def test_stationary_points(mlip: tuple[str, Any]) -> None:
    """
    Evaluate MLIP energies and residual forces at the DFT stationary points.

    DFT forces are zero at these geometries to within the reference's
    convergence (an RMS of 2.6 meV/A), so the model's own
    force magnitude is the quantity of interest: it says how far the DFT
    structure is from being stationary under the model, which is what decides
    whether it will survive reconvergence.

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    data_dir = _data_dir()
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    n_raised = total = 0
    for molecule in MOLECULES:
        frames = _stationary_points(data_dir, molecule)
        results, errors = _evaluate(calc, frames, f"{model_name} {molecule.key} points")
        write(out_dir / f"{molecule.key}_stationary_points.extxyz", results)
        n_raised, total = n_raised + errors, total + len(frames)
    _fail_if_raised(model_name, n_raised, total, "stationary points")


# Reconvergence settings. These are the search's parameters, not the model's,
# and every number reported below depends on them, so they are stated here
# rather than left to defaults.
SEED = 0
# pgtol on the largest gradient component, so this is about a thousand times
# tighter than an ordinary geometry optimisation, and it has to be. The metric
# is how far a structure travels, and a loose criterion stops it before it has
# finished travelling, which flatters the model: on mace-off-23-L, relaxing this
# to 1e-3 cuts paracetamol's median drift from 0.057 to 0.006 A, because most of
# the journey happens along soft torsions at gradients below 1e-3. In practice
# L-BFGS-B usually stops just short of it, once the energy no longer decreases
# at machine precision, which scipy also reports as convergence; on the MACE
# models that leaves forces of at most 5.3e-5 eV/A.
MINIMISE_CONV_CRIT = 1e-6
# topsearch defaults this to 200, which is not enough: on Landscape17 v3 the
# five MACE models tested need up to 780 iterations to reach the criterion
# above (medians 223 to 349), so at 200 most minima stop on the iteration limit
# instead -- reporting a converged minimum from an optimisation that never
# converged. None needs more than 780, so a larger budget changes no minimum's
# result: 1000 is the budget rather than the ceiling.
MINIMISE_STEPS = 1000
# Saddles are converged by Sella (see ``_SellaSaddleSearch``). From the
# Landscape17 v3 saddles, none of the five MACE models tested needed more than
# 63 steps: Sella took a median of 1 on four of them (at most 49), and 13 on
# mace-mp-0a. ``steps`` is recorded per saddle, so this can be checked from the
# output.
TS_STEPS = 150
# Largest force left on any atom at a converged saddle, in eV/A.
TS_CONV_CRIT = 1e-2
# From a saddle, the descents push off along the reaction mode in growing
# steps scaled by PUSHOFF, until the energy falls (topsearch's
# ``HybridEigenvectorFollowing.find_pushoff``), and minimise to a gradient
# criterion of STEEPEST_DESCENT_CONV_CRIT.
PUSHOFF = 0.8
STEEPEST_DESCENT_CONV_CRIT = 1e-3
# Two atoms closer than this, in A, have collapsed onto each other: no bond is
# that short, H-H being 0.74 A. topsearch checks a band for such clashes as it
# interpolates it, but not after relaxing it under the model, and Sella can
# converge a guess from such a band into a saddle the model really has, far
# from any chemistry: landscape searches found some on mace-omol with atoms
# 0.39 to 0.61 A apart,
# whose descents fuse atoms outright. On these geometries Sella also slows to
# an hour or two per guess. So a guess this close is refused, and a search
# that gets this close is stopped.
MIN_SEPARATION = 0.7
# Sella takes a fresh finite-difference Hessian, 6N force calls, at its first
# step, each time it rebuilds its internal coordinates, and when its updated
# Hessian loses the downhill mode it climbs along; on a distorted geometry that
# can be almost every step. Over the 4,779 guesses of the first Sella landscape
# searches of five MACE models, at most 15 Hessians' worth of force calls went
# on any guess but two, which took about 86 and 52 -- two hours each -- and
# failed anyway. A search that would need more than this is stopped.
MAX_HESSIANS = 20


class _AseCalculatorPotential(Potential):
    """
    A topsearch potential backed by any ASE calculator.

    topsearch ships its own model loaders, but ml-peg has a model registry
    already and it is the one under test. The search algorithms need only
    three methods, so this adapter lets topsearch supply the algorithms while
    ml-peg supplies the model.

    Parameters
    ----------
    symbols
        Chemical symbols, fixing the element order for every position passed in.
    calc
        ASE calculator to evaluate with.
    """

    def __init__(self, symbols: list[str], calc) -> None:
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
        self.atoms.set_positions(position.reshape(-1, 3))
        forces = np.asarray(self.atoms.get_forces(), dtype=float)
        return float(self.atoms.get_potential_energy()), -forces.flatten()


def _comparer() -> MolecularSimilarity:
    """
    Build the structure comparison used for every distance in this module.

    ``distance_criterion`` is zero deliberately. It is an early-exit threshold:
    the alignment stops optimising once it is under it, so any non-zero value
    returns a distance that is merely below the threshold rather than the
    smallest one. That is harmless for a yes/no test and wrong for a reported
    RMSD, and these distances are reported.

    Returns
    -------
    topsearch.similarity.molecular_similarity.MolecularSimilarity
        Permutation- and inversion-aware comparison.
    """
    return MolecularSimilarity(
        distance_criterion=0.0,
        energy_criterion=1e8,
        weighted=False,
        allow_inversion=True,
    )


def _network(data_dir: Path, molecule: _Molecule) -> tuple:
    """
    Read a molecule's reference network and element order.

    Parameters
    ----------
    data_dir
        Directory holding the extracted archive.
    molecule
        Molecule to read.

    Returns
    -------
    tuple
        The symbols and the ``KineticTransitionNetwork``.
    """
    path = data_dir / molecule.directory
    symbols = read(path / molecule.xyz).get_chemical_symbols()
    network = KineticTransitionNetwork()
    network.read_network(text_path=f"{path}/", text_string="")
    return symbols, network


def _identify(
    position: np.ndarray, minima: list[np.ndarray], symbols: list[str]
) -> int:
    """
    Find which reference minimum a structure corresponds to.

    Needed only for connectivity. Nothing else in reconvergence matches
    anything: a minimum is compared with the reference minimum it started
    from, and a saddle with the saddle it started from. The two structures
    the saddle search reaches by steepest descent are different -- the
    search produced them, so they carry no index, and identifying them is the
    only way to ask whether the model joined the same pair of basins.

    The nearest reference minimum wins rather than the first one inside the
    threshold. On this reference the closest distinct pair is paracetamol 2-3
    at 0.3401 A, only just clear of ``SAME_STRUCTURE``, so a structure can lie
    within the threshold of both and only the ordering is meaningful.

    Parameters
    ----------
    position
        Flattened coordinates to identify.
    minima
        Reference minima, in network order.
    symbols
        Chemical symbols.

    Returns
    -------
    int
        Index of the matching reference minimum, or -1 if none is within
        ``SAME_STRUCTURE``. A model can descend into a basin the reference
        does not contain, and that is a result rather than an error.
    """
    comparer = _comparer()
    distances = [
        float(
            comparer.closest_distance(
                MolecularCoordinates(symbols, np.asarray(reference).copy()),
                np.asarray(position).copy(),
            )
        )
        for reference in minima
    ]
    best = int(np.argmin(distances))
    return best if distances[best] < SAME_STRUCTURE else -1


def _judge(
    potential: _AseCalculatorPotential, position: np.ndarray
) -> tuple[float, float, bool]:
    """
    Judge whether a relaxation ended at a minimum of the model.

    By ``is_minimum``: at most ``SETTLED_FORCE`` of force left on any atom, and
    the model's own curvature that of a minimum. The relaxation still aims for
    ``MINIMISE_CONV_CRIT``; this only decides whether one that stopped short of
    it is at a minimum. A reference minimum's drift needs the relaxation to have
    finished travelling too, so scipy must also report convergence there; a
    saddle endpoint needs only to lie in a real basin, and identification then
    decides which.

    Parameters
    ----------
    potential
        The potential it relaxed on, backed by the model's calculator.
    position
        Where it ended, flattened.

    Returns
    -------
    tuple[float, float, bool]
        The largest force left on any atom, in eV/A; the lowest internal
        curvature, in eV/A^2, NaN unless the force passed, as the Hessian costs
        6N force calls; and whether ``is_minimum`` holds it a minimum.
    """
    position = np.asarray(position, dtype=float)
    gradient = np.reshape(potential.gradient(position), (-1, 3))
    force = float(np.linalg.norm(gradient, axis=1).max())
    if not force <= SETTLED_FORCE:
        return force, np.nan, False
    symbols = potential.atoms.get_chemical_symbols()
    atoms = Atoms(symbols, position.reshape(-1, 3))
    hessian = _model_hessian(potential.atoms.calc, symbols, atoms.get_positions())
    curvatures = internal_curvatures(hessian, atoms)
    lowest = np.nan if curvatures is None else float(curvatures[0])
    return force, lowest, is_minimum(force, curvatures)


def _settle(
    potential: _AseCalculatorPotential, position: np.ndarray, symbols: list[str]
) -> tuple[np.ndarray, float, float, bool]:
    """
    Relax a saddle endpoint as the minima are, and check that it reached one.

    The saddle search descends only to ``STEEPEST_DESCENT_CONV_CRIT``, which
    is looser than ``MINIMISE_CONV_CRIT``, and within topsearch's budget of 200
    iterations, which more than half of the descents use up. The endpoints are
    therefore relaxed here as far as the minima are; whether they arrived is
    judged by ``_judge`` alone, as identifying one needs only that it lies in a
    real basin.

    Measured on malonaldehyde, this takes the endpoints a further 51 to 490
    iterations, and it can change the answer: of 36 endpoints over five MACE
    models, one of mace-omol's, left more than 0.3 A from every reference
    minimum by its descent, settled into minimum 2.

    Whether it got there is checked rather than assumed, and from where the
    relaxation ended rather than from scipy's report, which is wrong both ways
    here. A descent can end where the model has no minimum at all. topsearch
    bounds every coordinate, so L-BFGS-B's first step moves each atom by its
    force, read in A, and when that lands in a hole in the model the energy
    there is lower, so the step is kept. mace-off-23-L has one: along the lines
    its descents took, its energy falls below its minima's once an O-H bond is
    shortened to about half its length. On Landscape17 v3 its descents from 14
    saddles end with an H collapsed onto its own O and forces of up to
    5e12 eV/A, and mace-mp-0a's from 2 with other atoms collapsed, and L-BFGS-B
    has reported convergence on such structures. One can still lie within
    ``SAME_STRUCTURE`` of a reference minimum and so credit a connection the
    model does not make. And an endpoint at the right minimum can run out of
    steps creeping along a soft torsion, which would deny a connection the
    model does make.

    Parameters
    ----------
    potential
        Potential to minimise on.
    position
        Endpoint as the saddle search's descent returned it.
    symbols
        Chemical symbols.

    Returns
    -------
    tuple[numpy.ndarray, float, float, bool]
        The settled position, then what ``_judge`` says of it: the largest
        force left, the lowest internal curvature, and whether it is a minimum.
    """
    coords = MolecularCoordinates(symbols, np.asarray(position, dtype=float).copy())
    settled, _, _ = lbfgs.minimise(
        func_grad=potential.function_gradient,
        initial_position=coords.position,
        bounds=coords.bounds,
        conv_crit=MINIMISE_CONV_CRIT,
        n_steps=MINIMISE_STEPS,
    )
    settled = np.asarray(settled, dtype=float)
    return (settled, *_judge(potential, settled))


# Seconds a fresh process is given to end once it has reported back (see
# ``_run_in_fresh_process``). It normally takes one or two; the teardown of
# torch, CUDA or JAX could hang it, and with the work done it is then killed.
FRESH_PROCESS_EXIT_WAIT = 60

# What a saddle search returns when it finds no saddle.
_NO_SADDLE = (None,) * 7


def _sella() -> type:
    """
    Import Sella's optimiser, which is deferred until a saddle search is built.

    Importing Sella reconfigures JAX for the whole process: CPU only unless
    ``JAX_PLATFORMS`` is set, float64, and a persistent compilation cache under
    ``~/.cache/sella`` unless ``JAX_COMPILATION_CACHE_DIR`` is set. Rather than
    undo that afterwards, which reaches into JAX's internals, the benchmarks
    import it only in a process of their own (see ``_run_in_fresh_process``),
    and deferring it keeps it out of the session that collects them.

    Sella is also kept off the GPU unless ``SELLA_DISABLE_GPU`` is set
    otherwise. It would move its linear algebra onto the model's GPU for
    matrices 200 wide or more, which here only an over-bonded geometry
    produces, and the memory would stay held for the rest of the process.

    Returns
    -------
    type
        ``sella.Sella``.
    """
    os.environ.setdefault("SELLA_DISABLE_GPU", "1")
    from sella import Sella

    return Sella


def _run_in_fresh_process(function: Callable[..., Any], *args: Any) -> Any:
    """
    Call ``function(*args)`` in a fresh Python process and return its result.

    A pytest session runs every benchmark it collected in one process, JAX
    models included, and importing Sella reconfigures JAX for the whole of it
    (see ``_sella``). So the saddle searches run in a process of their own,
    and this one never imports Sella. The process is spawned rather than
    forked: a fork would inherit the CUDA context this one may hold, and any
    JAX backend an earlier model started, which Sella's settings would then
    come too late to change.

    The warnings the call issued are issued here, at the file and line they
    came from, so that pytest reports them; a filter naming a module does not
    match them, as only the file is known here. Then what it raised is raised
    here, with the traceback from there as a note. A report that would not
    survive pickling comes as text instead: a RuntimeError holding the
    traceback, and the warnings as UserWarnings. The fresh process is killed
    if this one is interrupted while it waits, or if it has not ended
    ``FRESH_PROCESS_EXIT_WAIT`` seconds after reporting back, and ends itself
    if this one dies (see ``_exit_with_parent``), rather than run on unwatched.

    Everything crossing between the two is pickled. ``function`` must be
    importable by name, and a model is sent rather than its calculator. The
    fresh process imports this module afresh, so what this one has already
    worked out, such as the data folder, is passed in rather than redone. What
    comes back imports the module of any exception or warning class it
    carries, so no error of Sella's may escape the searches, which turn theirs
    into warnings.

    Parameters
    ----------
    function
        Function to call, defined at the top level of a module.
    *args
        Its arguments.

    Returns
    -------
    Any
        What ``function`` returned.

    Raises
    ------
    RuntimeError
        If the fresh process ended without reporting back.
    """
    spawn = multiprocessing.get_context("spawn")
    receiver, sender = spawn.Pipe(duplex=False)
    process = spawn.Process(target=_call_and_report, args=(sender, function, *args))
    process.start()
    # Closed here, so that the fresh process ending makes ``recv`` fail.
    sender.close()
    try:
        result, error, caught = receiver.recv()
    except EOFError:
        process.join()
        raise RuntimeError(
            f"The fresh process ended with exit code {process.exitcode} "
            "without reporting back."
        ) from None
    except BaseException:
        process.kill()
        raise
    finally:
        receiver.close()
        try:
            process.join(timeout=FRESH_PROCESS_EXIT_WAIT)
        finally:
            # Also if this one is interrupted while it waits: left alive, the
            # fresh process would keep it from exiting.
            process.kill()
            process.join()
    for message, category, filename, lineno in caught:
        warn_explicit(message, category, filename, lineno)
    if error is not None:
        raise error
    return result


def _call_and_report(
    sender: Connection, function: Callable[..., Any], *args: Any
) -> None:
    """
    Call ``function(*args)``, and send back its outcome and the warnings issued.

    Runs in the process ``_run_in_fresh_process`` starts, where no pytest is
    listening for the warnings. A warning repeated from one line is sent once,
    as the session would show it once, and none is hidden by its category, as
    Python hides deprecations by default but pytest shows them.

    Parameters
    ----------
    sender
        End of the pipe to the process that started this one.
    function
        Function to call.
    *args
        Its arguments.
    """
    _exit_with_parent()
    # JAX reserves 75% of the GPU in the first process to use it, which may be
    # the session, and would fail to reserve as much again here.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    result = error = trace = None
    with catch_warnings(record=True) as caught:
        simplefilter("default")
        try:
            result = function(*args)
        except Exception as exc:
            trace = "In the fresh process:\n" + "".join(format_exception(exc))
            exc.add_note(trace)
            error = exc
    warned = [
        (str(item.message), item.category, item.filename, item.lineno)
        for item in caught
    ]
    report = (result, error, warned)
    try:
        pickle.loads(pickle.dumps(report))
    except Exception as exc:
        # Sent as text, rather than lost to an error about pickling.
        if trace is None:
            trace = "In the fresh process:\n" + "".join(format_exception(exc))
        report = (
            None,
            RuntimeError(trace),
            [(message, UserWarning, path, line) for message, _, path, line in warned],
        )
    sender.send(report)


def _exit_with_parent() -> None:
    """
    End this process as soon as the one that started it ends.

    Otherwise a session stopped by its process ID would leave its searches
    running on the GPU for hours, to write their results over a later run's.
    """
    parent = multiprocessing.parent_process()

    def exit_once_parent_has() -> None:
        """Wait for the parent to end, then end this process at once."""
        parent.join()
        os._exit(1)

    Thread(target=exit_once_parent_has, daemon=True).start()


def _collapsed(atoms: Atoms) -> bool:
    """
    Say whether two atoms of a structure have collapsed onto each other.

    Parameters
    ----------
    atoms
        The structure.

    Returns
    -------
    bool
        True if any two atoms are closer than ``MIN_SEPARATION``.
    """
    return bool(pdist(atoms.get_positions()).min() < MIN_SEPARATION)


class _HessianBudgetError(Exception):
    """Raised to stop Sella once a search has taken ``MAX_HESSIANS``."""


class _SellaSaddleSearch:
    """
    Converge a saddle with Sella and descend from it to the minima it joins.

    It stands in for topsearch's ``HybridEigenvectorFollowing``: ``run`` takes
    the same coordinates and returns the same seven values -- the saddle, its
    energy, the two minima and theirs, and the reaction mode -- or seven Nones,
    with ``failure`` saying why. The landscape search hands it to topsearch's
    network sampling as the single-ended search, which calls ``run`` on each
    guess and reads ``failure`` when it fails.

    One run:

    1. Refuses a guess with two atoms closer than ``MIN_SEPARATION``
       ("collapsed").
    2. Runs Sella towards a first-order saddle, in internal coordinates and
       from the model's finite-difference Hessian, until no atom has more than
       ``ts_conv_crit`` of force left. It stops at ``ts_steps`` steps
       ("steps"), as soon as two atoms collapse ("collapsed"), or when it would
       take more than ``MAX_HESSIANS`` Hessians ("hessians"). Where Sella
       reports convergence, the model's own forces must meet the criterion too
       ("force"): Sella's are projected onto its internal coordinates, which
       leave out any net force or torque on the molecule.
    3. Takes the model's Hessian where Sella stopped and keeps the point only
       if ``is_first_order`` accepts its curvatures ("not_first_order").
    4. Descends along the lowest mode with topsearch's own steepest descent, as
       eigenvector following does. As there, a pushoff that needed its
       fallback still succeeds, with failure "pushoff".

    Where Sella stopped is kept in ``end``, None until it starts; the three
    lowest curvatures there in ``curvatures``, NaN until they are taken; the
    Hessians Sella took in ``n_hessians``; and the first-order saddle and its
    energy in ``saddle`` once step 3 accepts it, None until then. Every guess
    that finds no saddle is kept in ``failed`` to be written out: the guess,
    then where Sella stopped if it started, each carrying the failure.

    An error anywhere costs only that run ("error"), with a warning. One that
    escaped ``run`` would make topsearch drop every saddle already found for
    the pair of minima being connected. An error in the descents still leaves
    the saddle found in ``saddle``, for a caller that can use it without them.

    Parameters
    ----------
    potential
        Potential to search on, backed by an ASE calculator held in its
        ``atoms``, as ``_AseCalculatorPotential`` is.
    ts_conv_crit
        Most force left on any atom at a saddle, in eV/A.
    ts_steps
        Most Sella steps in one run.
    pushoff
        Scale of the descents' pushoff off the saddle, as topsearch's
        ``HybridEigenvectorFollowing`` takes it.
    steepest_descent_conv_crit
        Gradient criterion the descents minimise to.
    """

    def __init__(
        self,
        potential: Potential,
        ts_conv_crit: float,
        ts_steps: int,
        pushoff: float,
        steepest_descent_conv_crit: float,
    ) -> None:
        """
        Set the search up on a potential.

        Parameters
        ----------
        potential
            Potential to search on, backed by an ASE calculator held in its
            ``atoms``.
        ts_conv_crit
            Most force left on any atom at a saddle, in eV/A.
        ts_steps
            Most Sella steps in one run.
        pushoff
            Scale of the descents' pushoff off the saddle, as topsearch's
            ``HybridEigenvectorFollowing`` takes it.
        steepest_descent_conv_crit
            Gradient criterion the descents minimise to.
        """
        self.potential = potential
        self.ts_conv_crit = ts_conv_crit
        self.ts_steps = ts_steps
        # Only its steepest descent is used, which follows no eigenvector: the
        # pushoff along the mode it is given, and the two minimisations.
        self._descents = HybridEigenvectorFollowing(
            potential=potential,
            ts_conv_crit=ts_conv_crit,
            ts_steps=ts_steps,
            pushoff=pushoff,
            steepest_descent_conv_crit=steepest_descent_conv_crit,
        )
        # Imported here, so that a missing or broken Sella fails the benchmark
        # at once rather than every search as an error.
        self._sella = _sella()
        self.failure: str | None = None
        self.n_steps = self.n_hessians = self.n_guesses = 0
        self.end: np.ndarray | None = None
        self.saddle: tuple[np.ndarray, float] | None = None
        self.curvatures = np.full(3, np.nan)
        self.failed: list[Atoms] = []

    def run(self, coords: MolecularCoordinates, tag: str = "") -> tuple:
        """
        Search from one guess.

        Parameters
        ----------
        coords
            The guess. It is left at the saddle when one is found.
        tag
            What the guess is, for the warning should the search raise.

        Returns
        -------
        tuple
            The saddle and its energy, the two minima and their energies, and
            the reaction mode as a unit vector; seven Nones without a saddle.
        """
        self.failure, self.n_steps, self.n_hessians = None, 0, 0
        self.end, self.saddle, self.curvatures = None, None, np.full(3, np.nan)
        self.n_guesses += 1
        guess = np.asarray(coords.position, dtype=float).copy()
        try:
            result = self._search(coords)
        except Exception as exc:
            where = f" on {tag}" if tag else ""
            warn(f"Saddle search failed{where}: {exc}", stacklevel=2)
            self.failure, result = "error", _NO_SADDLE
        if result[0] is None:
            self._keep_failed(guess, tag)
        return result

    def _keep_failed(self, guess: np.ndarray, tag: str) -> None:
        """
        Keep a guess that found no saddle, and where Sella stopped, in ``failed``.

        Parameters
        ----------
        guess
            The guess's flattened coordinates.
        tag
            What the guess is.
        """
        symbols = self.potential.atoms.get_chemical_symbols()
        info = {
            "guess": self.n_guesses,
            # Never an empty string, which extxyz cannot read back.
            "tag": tag or "none",
            "failure": self.failure,
            "steps": self.n_steps,
            "hessians": self.n_hessians,
            "lowest_curvatures": self.curvatures,
        }
        frames = [("saddle_guess", guess)]
        if self.end is not None:
            frames.append(("saddle_search_end", self.end))
        for kind, positions in frames:
            atoms = Atoms(symbols, positions.reshape(-1, 3))
            atoms.info.update(info, kind=kind)
            self.failed.append(atoms)

    def _search(self, coords: MolecularCoordinates) -> tuple:
        """
        Search from one guess, raising on any error.

        Parameters
        ----------
        coords
            The guess. It is left at the saddle when one is found.

        Returns
        -------
        tuple
            As ``run`` returns it.
        """
        calc = self.potential.atoms.calc
        symbols = self.potential.atoms.get_chemical_symbols()
        atoms = Atoms(symbols, np.asarray(coords.position, dtype=float).reshape(-1, 3))
        atoms.info.update(charge=CHARGE, spin=SPIN)
        atoms.calc = calc
        if _collapsed(atoms):
            self.failure = "collapsed"
            return _NO_SADDLE

        def hessian(image: Atoms) -> np.ndarray:
            """
            Take the model's Hessian for Sella, while the search has any left.

            Parameters
            ----------
            image
                Sella's structure.

            Returns
            -------
            numpy.ndarray
                The Hessian in eV/A^2.
            """
            if self.n_hessians == MAX_HESSIANS:
                raise _HessianBudgetError
            self.n_hessians += 1
            return _model_hessian(calc, symbols, image.get_positions())

        optimiser = self._sella(
            atoms, order=1, internal=True, logfile=None, hessian_function=hessian
        )
        try:
            for _ in optimiser.irun(fmax=self.ts_conv_crit, steps=self.ts_steps):
                self.n_steps = optimiser.nsteps
                self.end = atoms.get_positions().flatten()
                if _collapsed(atoms):
                    self.failure = "collapsed"
                    return _NO_SADDLE
        except _HessianBudgetError:
            # Sella moves to its next geometry before it asks for the Hessian
            # there, so that is where it stopped, a step past the last one seen.
            self.end = atoms.get_positions().flatten()
            self.failure = "hessians"
            return _NO_SADDLE
        if not optimiser.converged():
            self.failure = "steps"
            return _NO_SADDLE
        # Sella's forces leave out any net force or torque, which a model that
        # predicts forces directly need not keep at zero.
        force = np.linalg.norm(atoms.get_forces(), axis=1).max()
        if not force < self.ts_conv_crit:
            self.failure = "force"
            return _NO_SADDLE

        position = atoms.get_positions().flatten()
        basis = internal_basis(atoms)
        hessian = _model_hessian(calc, symbols, atoms.get_positions())
        curvatures, modes = np.linalg.eigh(basis.T @ hessian @ basis)
        self.curvatures = curvatures[:3]
        if not is_first_order(curvatures):
            self.failure = "not_first_order"
            return _NO_SADDLE

        energy = self.potential.function(position)
        self.saddle = (position.copy(), energy)
        # A unit vector already: the basis and the eigenvectors are orthonormal.
        mode = basis @ modes[:, 0]
        # The eigensolver's choice of sign is arbitrary, and topsearch's pushoff
        # treats the two directions differently, so the sign is fixed -- the
        # largest component positive -- lest another LAPACK reach other minima.
        mode *= np.sign(mode[np.argmax(np.abs(mode))])
        coords.position = position.copy()
        self._descents.failure = None
        plus, e_plus, minus, e_minus = self._descents.steepest_descent(coords, mode)
        self.failure = self._descents.failure
        return position, energy, plus, e_plus, minus, e_minus, mode


@pytest.mark.slow
@pytest.mark.parametrize("mlip", MODELS.items())
def test_reconverge_minima(mlip: tuple[str, Any]) -> None:
    """
    Relax each reference minimum under the model and record how far it moves.

    A model that agrees with the reference leaves the structure where it is.
    The distance it travels is the metric, and it is not the same question as
    the residual force: a stiff disagreement moves a structure barely at all,
    while a mild one along a soft mode can move it a long way.

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    data_dir = _data_dir()
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    n_raised = total = 0
    for molecule in MOLECULES:
        set_global_seed(SEED)
        symbols, network = _network(data_dir, molecule)
        potential = _AseCalculatorPotential(symbols, calc)
        comparer = _comparer()

        results: list[Atoms] = []
        for index in tqdm(
            list(network.G.nodes),
            desc=f"{model_name} {molecule.key} minima",
            unit="min",
            disable=not sys.stderr.isatty(),
        ):
            label = f"min{index:02d}"
            start = network.get_minimum_coords(index)
            coords = MolecularCoordinates(symbols, start.copy())
            # The reference geometry stands until a relaxation replaces it, so
            # one that raised leaves the furthest it got.
            position = np.asarray(start, dtype=float)
            try:
                relaxed, energy, info = lbfgs.minimise(
                    func_grad=potential.function_gradient,
                    initial_position=coords.position,
                    bounds=coords.bounds,
                    conv_crit=MINIMISE_CONV_CRIT,
                    n_steps=MINIMISE_STEPS,
                )
                position = np.asarray(relaxed, dtype=float)
                force, lowest, held = _judge(potential, position)
                error = "none"
            except Exception as exc:
                warn(
                    f"{model_name} {molecule.key} minima: failed on {label}: {exc}",
                    stacklevel=2,
                )
                energy, info, force, lowest, held = np.nan, {}, np.nan, np.nan, False
                error = RELAXATION
            # scipy's warnflag is 0 when L-BFGS-B converged, 1 when it stopped
            # on the iteration limit and 2 when it stopped for any other reason,
            # such as a line search that could go no further.
            warnflag = int(info.get("warnflag", -1))
            finished = warnflag == 0 and held
            coords.position = start.copy()
            drift = float(comparer.closest_distance(coords, position.copy()))

            atoms = Atoms(symbols, position.reshape(-1, 3))
            atoms.info.update(
                molecule=molecule.key,
                kind="minimum",
                label=label,
                ref_energy_ev=float(network.get_minimum_energy(index)),
                mlip_energy_ev=float(energy),
                # A relaxation that did not finish at a minimum -- scipy did not
                # report convergence, or the model does not hold where it ended
                # as one -- has not arrived, so how far it travelled is not a
                # measurement of anything (see MINIMISE_STEPS). NaN here counts
                # it against Minima converged, and as a failure in the drift.
                drift=drift if finished else np.nan,
                held_minimum=held,
                max_force=force,
                lowest_curvature=lowest,
                # The stage the model raised in, "none" if it did not: an error
                # is no result either way, and voids the minima's metrics.
                error=error,
                # -1 when the relaxation raised. The iteration limit is kept
                # apart, being a protocol result rather than a model one.
                warnflag=warnflag,
                iterations=int(info.get("nit", -1)),
                hit_budget=warnflag == 1,
            )
            results.append(atoms)
            n_raised, total = n_raised + (error != "none"), total + 1

        write(out_dir / f"{molecule.key}_reconverged_minima.extxyz", results)
    _fail_if_raised(model_name, n_raised, total, "minima")


@pytest.mark.slow
@pytest.mark.parametrize("mlip", MODELS.items())
def test_reconverge_transition_states(mlip: tuple[str, Any]) -> None:
    """
    Reconverge each reference saddle and record where it lands and what it joins.

    Harder than the minima: a saddle has one direction of negative curvature,
    and the model may have no saddle nearby at all. The search descends from
    each saddle it finds to the two minima it joins, so connectivity is
    recorded here rather than in a separate search -- a model can place a
    saddle correctly and still rewire the network, which changes the kinetics
    while leaving every structure looking right.

    Where the reference records a saddle joining a minimum to itself, a
    degenerate rearrangement between symmetry-equivalent copies, the model is
    counted correct when both of its endpoints match that minimum. Either way
    both endpoints must settle into minima: one the model sends where it has
    no minimum identifies nothing (see ``_settle``).

    Where the saddle search finds nothing, the record keeps the reference
    geometry, and the search's guess and where Sella stopped go to
    ``<molecule>_failed_saddle_searches.extxyz``.

    The searches run in a process of their own, which builds the model's
    calculator again, so that Sella is never imported into this one (see
    ``_run_in_fresh_process``).

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    _run_in_fresh_process(_reconverge_transition_states, *mlip, _data_dir())


def _reconverge_transition_states(model_name: str, model: Any, data_dir: Path) -> None:
    """
    Reconverge the reference saddles, for ``test_reconverge_transition_states``.

    Parameters
    ----------
    model_name
        Name of the model, which names its output folder.
    model
        Model from the registry, whose calculator is built here.
    data_dir
        Directory holding the six molecule directories (see ``_data_dir``).
    """
    calc = model.get_calculator(precision="high")
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    n_raised = total = 0
    for molecule in MOLECULES:
        set_global_seed(SEED)
        symbols, network = _network(data_dir, molecule)
        potential = _AseCalculatorPotential(symbols, calc)
        comparer = _comparer()
        minima = [network.get_minimum_coords(i) for i in list(network.G.nodes)]

        results: list[Atoms] = []
        endpoints: list[Atoms] = []
        failed_searches: list[Atoms] = []
        for plus, minus, edge in tqdm(
            list(network.G.edges),
            desc=f"{model_name} {molecule.key} saddles",
            unit="ts",
            disable=not sys.stderr.isatty(),
        ):
            start = network.get_ts_coords(plus, minus, edge)
            searcher = _SellaSaddleSearch(
                potential,
                ts_conv_crit=TS_CONV_CRIT,
                ts_steps=TS_STEPS,
                pushoff=PUSHOFF,
                steepest_descent_conv_crit=STEEPEST_DESCENT_CONV_CRIT,
            )
            label = f"ts{plus}_{minus}_{edge}"
            # Never raises: an error anywhere in it is warned about and comes
            # back as failure "error".
            found, energy, plus_min, _, minus_min, _, _ = searcher.run(
                MolecularCoordinates(symbols, start.copy()),
                tag=f"{model_name} {molecule.key} {label}",
            )
            failure = searcher.failure or "none"
            # The stage the model raised in, "none" if it did not. An error is
            # no result: the analysis voids the metrics it touches.
            error = "none"
            # The frames ``run`` kept of a guess that found no saddle.
            failed_frames = searcher.failed
            if found is None and searcher.saddle is not None:
                # The descent raised after Sella's saddle was accepted: the
                # saddle stands, found, and only its connection is unknown.
                found, energy = searcher.saddle
                failure, error, failed_frames = "none", CONNECTIVITY, []
            elif failure == "error":
                error = SEARCH
            if found is not None:
                found = np.asarray(found, dtype=float)
            if error == "none" and found is not None:
                try:
                    settled = [
                        _settle(potential, end, symbols)
                        for end in (plus_min, minus_min)
                    ]
                    identified = [
                        _identify(end, minima, symbols) for end, *_ in settled
                    ]
                except Exception as exc:
                    warn(
                        f"{model_name} {molecule.key} saddles: failed settling the "
                        f"endpoints of {label}: {exc}",
                        stacklevel=2,
                    )
                    error = CONNECTIVITY
            if found is not None:
                # After the identifications, which draw from the same random
                # generator, as the comparisons have always been made.
                drift = float(
                    comparer.closest_distance(
                        MolecularCoordinates(symbols, start.copy()), found.copy()
                    )
                )

            atoms = Atoms(symbols, np.asarray(start).reshape(-1, 3))
            atoms.info.update(
                molecule=molecule.key,
                kind="transition_state",
                label=label,
                connects=f"{plus},{minus}",
                ref_energy_ev=float(network.get_ts_energy(plus, minus, edge)),
                converged=found is not None,
                # Never an empty string: extxyz writes that as a bare
                # "key=" and the reader then takes the NEXT key as its
                # value, silently losing that key.
                failure=failure,
                error=error,
                steps=int(searcher.n_steps),
                hit_budget=bool(searcher.n_steps >= TS_STEPS),
                hessians=int(searcher.n_hessians),
                # The model's three lowest curvatures where Sella stopped, the
                # evidence for a "not_first_order" failure; NaN where the
                # search stopped before taking them.
                lowest_curvatures=searcher.curvatures,
            )
            # A saddle with no known connection: none found, or none whose
            # minima could be reached.
            atoms.info.update(
                mlip_energy_ev=np.nan,
                drift=np.nan,
                model_connects="none",
                endpoints_settled=False,
                connectivity_preserved=False,
            )
            if found is not None:
                atoms.set_positions(found.reshape(-1, 3))
                atoms.info.update(mlip_energy_ev=float(energy), drift=drift)
            if found is not None and error == "none":
                # Sorted only to compare with the reference pair, whose order
                # means nothing; each endpoint keeps its own identification.
                reached = sorted(identified)
                both_settled = all(held for *_, held in settled)
                # The endpoints are the evidence for the connectivity result --
                # an endpoint identified as -1 is a basin the reference does not
                # contain, and that claim should be inspectable as a structure.
                for (end, force, lowest, held), index in zip(
                    settled, identified, strict=True
                ):
                    endpoint = Atoms(symbols, end.reshape(-1, 3))
                    endpoint.info.update(
                        molecule=molecule.key,
                        kind="saddle_endpoint",
                        label=label,
                        reference_minimum=index,
                        settled=held,
                        residual_force=force,
                        lowest_curvature=lowest,
                    )
                    endpoints.append(endpoint)
                atoms.info.update(
                    model_connects=f"{reached[0]},{reached[1]}",
                    endpoints_settled=both_settled,
                    connectivity_preserved=(
                        both_settled and reached == sorted((plus, minus))
                    ),
                )
            for frame in failed_frames:
                frame.info.update(molecule=molecule.key, label=label)
                failed_searches.append(frame)
            results.append(atoms)
            n_raised, total = n_raised + (error != "none"), total + 1

        write(out_dir / f"{molecule.key}_reconverged_saddles.extxyz", results)
        # Written even when empty: ml-peg checks the mock wrote every file a
        # model did before trusting it as the reference, and a file left from
        # an earlier run would misrepresent this one.
        write(out_dir / f"{molecule.key}_saddle_endpoints.extxyz", endpoints)
        write(
            out_dir / f"{molecule.key}_failed_saddle_searches.extxyz", failed_searches
        )
    _fail_if_raised(model_name, n_raised, total, "saddles")


# Displacement for the finite-difference Hessian, in A. Small enough that the
# third-order term stays negligible, large enough that the force difference is
# not dominated by the model's own numerical noise. Each structure costs 6N
# force evaluations, so the whole reference set is a few thousand calls.
HESSIAN_STEP = 1e-3


def _hessian_dir() -> Path:
    """
    Fetch and extract the reference Hessians.

    Returns
    -------
    pathlib.Path
        Directory holding one subdirectory per molecule.
    """
    return _download(HESSIAN_NAME)


def _reference_hessian(folder: Path, atoms: Atoms) -> np.ndarray:
    """
    Read the reference Hessian for a structure, checking it is that structure.

    The directory is found by name, because the archive's directories carry the
    same labels this module uses. That was not always so: the original archive
    numbered transition states by a position in the edge list that networkx
    does not reproduce, so names could not be trusted and the pairing had to be
    recovered from the coordinates.

    The geometry check is what makes the name safe to rely on. It costs one
    array comparison and turns a renumbered or rebuilt reference from a silent
    comparison against the wrong Hessian into an error.

    Parameters
    ----------
    folder
        Reference directory for this structure.
    atoms
        The structure it should contain.

    Returns
    -------
    numpy.ndarray
        The reference Hessian in eV/A^2.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"No reference Hessian at {folder}")

    reference = read(folder / "geometry.xyz")
    difference = np.abs(reference.get_positions() - atoms.get_positions()).max()
    if difference > 1e-4:
        raise ValueError(
            f"{folder} holds a different structure from the one labelled "
            f"{atoms.info['label']}: coordinates differ by {difference:.3g} A."
        )
    return np.load(folder / "hessian_eV_per_A2.npy")


def _model_hessian(calc, symbols: list[str], positions: np.ndarray) -> np.ndarray:
    """
    Compute the model's Hessian by central differences of its forces.

    Parameters
    ----------
    calc
        ASE calculator to evaluate with.
    symbols
        Chemical symbols.
    positions
        Atomic positions, N by 3.

    Returns
    -------
    numpy.ndarray
        Symmetrised Hessian in eV/A^2.
    """
    flat = np.asarray(positions, dtype=float).flatten()
    hessian = np.zeros((flat.size, flat.size))
    for i in range(flat.size):
        gradients = []
        for sign in (1, -1):
            shifted = flat.copy()
            shifted[i] += sign * HESSIAN_STEP
            atoms = Atoms(symbols, shifted.reshape(-1, 3))
            atoms.info.update(charge=CHARGE, spin=SPIN)
            atoms.calc = calc
            gradients.append(-np.asarray(atoms.get_forces(), dtype=float).flatten())
        hessian[i] = (gradients[0] - gradients[1]) / (2 * HESSIAN_STEP)
    # The two halves differ only by finite-difference error; a Hessian is
    # symmetric by construction, so averaging them is free accuracy.
    return 0.5 * (hessian + hessian.T)


@pytest.mark.slow
@pytest.mark.parametrize("mlip", MODELS.items())
def test_hessians(mlip: tuple[str, Any]) -> None:
    """
    Save the model's Hessian at each reference stationary point, beside DFT's.

    Both Hessians are taken at the same DFT geometry, so the comparison is of
    the curvature the model assigns to the reference structure rather than at
    some nearby structure the model happened to find. That keeps it a test of
    the potential and not of the search.

    The raw Cartesian matrices are saved, in eV/A^2 and keyed by structure
    label, in ``<molecule>_model_hessians.npz`` and, as a copy of the verified
    reference, ``<molecule>_reference_hessians.npz``. Projection, eigenvalues and
    mode matching all happen in the analysis, so they can change without
    rerunning this. A structure whose matrices could not be produced is
    recorded with its failure and saved without them.

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    hessian_dir = _hessian_dir()
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = _data_dir()

    n_raised = total = 0
    for molecule in MOLECULES:
        records: list[Atoms] = []
        model_hessians: dict[str, np.ndarray] = {}
        reference_hessians: dict[str, np.ndarray] = {}
        frames = _stationary_points(data_dir, molecule)
        for atoms in tqdm(
            frames,
            desc=f"{model_name} {molecule.key} hessians",
            unit="pt",
            disable=not sys.stderr.isatty(),
        ):
            label = atoms.info["label"]
            symbols = atoms.get_chemical_symbols()
            positions = atoms.get_positions()

            record = Atoms(symbols, positions)
            record.info.update(
                molecule=molecule.key,
                kind=atoms.info["kind"],
                label=label,
                failure="none",
            )
            try:
                reference = _reference_hessian(
                    hessian_dir / molecule.key / label, atoms
                )
                predicted = _finite(_model_hessian(calc, symbols, positions), "Hessian")
            except Exception as exc:
                warn(
                    f"{model_name} {molecule.key} hessians: failed on {label}: {exc}",
                    stacklevel=2,
                )
                record.info["failure"] = type(exc).__name__
            else:
                reference_hessians[label] = reference
                model_hessians[label] = predicted
            records.append(record)
            n_raised += record.info["failure"] != "none"
            total += 1

        write(out_dir / f"{molecule.key}_hessians.extxyz", records)
        np.savez(out_dir / f"{molecule.key}_model_hessians.npz", **model_hessians)
        np.savez(
            out_dir / f"{molecule.key}_reference_hessians.npz", **reference_hessians
        )
    _fail_if_raised(model_name, n_raised, total, "Hessians")
