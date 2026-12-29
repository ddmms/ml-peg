"""Run calculations for Li diffusion barriers in Wadsley-Roth oxides."""

from __future__ import annotations

from pathlib import Path
import shutil
from warnings import warn

from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io import read, write
from ase.mep.neb import NEB
from ase.optimize import FIRE, LBFGS
from ase.optimize.precon import PreconLBFGS
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

S3_KEY = "inputs/nebs/wadsley_roth_li_diffusion/wadsley_roth_li_diffusion.zip"
S3_FILENAME = "wadsley_roth_li_diffusion.zip"

# Each material is a separate case, so that interrupted runs can be resumed
MATERIALS = (
    "FeNb11O29",
    "H-Nb2O5_3by4block",
    "H-Nb2O5_3by5_block",
    "Mo3Nb14O44",
    "MoNb12O33",
    "PNb9O25",
    "Ti2Nb10O29",
    "TiNb24O62",
    "TiNb2O7",
    "VNb9O25",
    "W3Nb14O44",
    "W5Nb16O55",
    "W8Nb18O69",
    "WNb12O33",
)

# MLIP images per DFT image, giving a fine enough band not to need a climbing image
IMAGE_MULTIPLIER = 4
SPRING_CONSTANT = 5.0
RELAX_FMAX = 0.01
RELAX_STEPS = 300
# Relaxation is handed to FIRE after this many steps without a lower maximum force
STALL_STEPS = 30
# End points relaxing to within this distance (in Å) are the same minimum
COLLAPSE_TOL = 0.05
# Optimiser, maximum step (in Å), force threshold (in eV/Å), and maximum steps
NEB_STAGES = ((FIRE, 0.25, 0.25, 800), (LBFGS, 0.1, 0.1, 1000))


class _StoppedError(Exception):
    """Raised to stop an optimisation that cannot make further progress."""


def max_displacement(initial: Atoms, final: Atoms) -> float:
    """
    Get the largest minimum-image displacement of any atom.

    Parameters
    ----------
    initial
        Structure to measure displacements from.
    final
        Structure to measure displacements to.

    Returns
    -------
    float
        Largest displacement, in Å.
    """
    _, distances = find_mic(
        final.positions - initial.positions, initial.cell, pbc=initial.pbc
    )
    return float(distances.max())


def relax_end_point(struct: Atoms) -> bool:
    """
    Relax an end point in place, with a fixed cell.

    The line search in PreconLBFGS needs energy changes above the numerical noise, so
    can fail or stall near convergence for single precision models. FIRE, which only
    uses forces, then completes the relaxation.

    Parameters
    ----------
    struct
        Structure to relax, with a calculator attached.

    Returns
    -------
    bool
        Whether the relaxation converged.
    """
    optimizer = PreconLBFGS(struct, logfile=None)
    best_fmax, best_step = np.inf, 0

    def check_progress() -> None:
        """Stop once the maximum force no longer decreases."""
        nonlocal best_fmax, best_step
        fmax = np.linalg.norm(struct.get_forces(), axis=1).max()
        if fmax < best_fmax - 1e-4:
            best_fmax, best_step = fmax, optimizer.nsteps
        elif optimizer.nsteps - best_step >= STALL_STEPS:
            raise _StoppedError

    optimizer.attach(check_progress, interval=1)
    try:
        if optimizer.run(fmax=RELAX_FMAX, steps=RELAX_STEPS):
            return True
    except _StoppedError:
        pass
    except RuntimeError as exc:
        if "linesearch" not in str(exc).lower():
            raise
    return bool(FIRE(struct, logfile=None).run(fmax=RELAX_FMAX, steps=RELAX_STEPS))


def run_neb(images: list[Atoms]) -> bool:
    """
    Optimise a band in place.

    Parameters
    ----------
    images
        Images of the band, which share a calculator.

    Returns
    -------
    bool
        Whether the final stage converged. If the band diverges, the last images with
        finite positions are restored.
    """
    neb = NEB(
        images,
        k=SPRING_CONSTANT,
        climb=False,
        method="improvedtangent",
        allow_shared_calculator=True,
    )
    neb.interpolate("idpp", mic=True)
    finite = [image.positions.copy() for image in images]

    def check_finite() -> None:
        """Store the current band, or stop if it has diverged."""
        positions = [image.positions.copy() for image in images]
        if not np.isfinite(positions).all():
            raise _StoppedError
        finite[:] = positions

    converged = False
    for optimizer_class, maxstep, fmax, steps in NEB_STAGES:
        optimizer = optimizer_class(neb, maxstep=maxstep, logfile=None)
        optimizer.attach(check_finite, interval=1)
        try:
            converged = bool(optimizer.run(fmax=fmax, steps=steps))
        except _StoppedError:
            for image, positions in zip(images, finite, strict=True):
                image.positions = positions
            return False
    return converged


def calculate_band(dft_band: list[Atoms], calc: Calculator) -> list[Atoms]:
    """
    Relax the end points of a hop, and run a NEB between them.

    Parameters
    ----------
    dft_band
        Reference DFT band, of which only the first and last images are used.
    calc
        Calculator to use.

    Returns
    -------
    list[Atoms]
        Images of the final band, with energies and forces attached, and convergence
        stored in ``info``.
    """
    end_points = []
    relaxed = []
    for reference in (dft_band[0], dft_band[-1]):
        struct = Atoms(
            numbers=reference.numbers,
            positions=reference.positions,
            cell=reference.cell,
            pbc=True,
        )
        struct.info = {
            "material": reference.info["material"],
            "path": reference.info["path"],
            "charge": 0,
            "spin": 1,
        }
        struct.calc = calc
        relaxed.append(relax_end_point(struct))
        end_points.append(struct)
    initial, final = end_points

    # A model may have no minimum at one of the sites, leaving no path to optimise
    collapsed = max_displacement(initial, final) < COLLAPSE_TOL
    if collapsed:
        images, converged = [initial, final], True
    else:
        n_images = IMAGE_MULTIPLIER * len(dft_band)
        images = [initial.copy() for _ in range(n_images - 1)] + [final.copy()]
        for image in images:
            image.calc = calc
        converged = run_neb(images)

    band = []
    for index, image in enumerate(images):
        result = image.copy()
        result.info |= {
            "image": index,
            "converged": converged,
            "end_points_relaxed": all(relaxed),
            "end_points_collapsed": collapsed,
        }
        result.calc = SinglePointCalculator(
            result, energy=image.get_potential_energy(), forces=image.get_forces()
        )
        band.append(result)
    return band


@pytest.mark.very_slow
@pytest.mark.parametrize("material", MATERIALS)
@pytest.mark.parametrize("model_name", MODELS)
def test_wadsley_roth_li_diffusion(model_name: str, material: str) -> None:
    """
    Run NEBs for all Li hops in a material.

    Parameters
    ----------
    model_name
        Name of model to use.
    material
        Name of material to run hops for.
    """
    data_path = (
        download_s3_data(key=S3_KEY, filename=S3_FILENAME) / "wadsley_roth_li_diffusion"
    )
    calc = MODELS[model_name].get_calculator(precision="high")

    # The analysis reads references from here, so all are copied before any NEB is run
    dft_dir = OUT_PATH / "DFT"
    dft_dir.mkdir(parents=True, exist_ok=True)
    for dft_file in data_path.glob("*.xyz"):
        shutil.copyfile(dft_file, dft_dir / dft_file.name)

    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    dft_files = sorted(data_path.glob(f"{material}__*.xyz"))
    n_failed = 0
    for dft_file in dft_files:
        print(f"{dft_file.stem} {model_name}")
        dft_band = read(dft_file, index=":")
        try:
            band = calculate_band(dft_band, calc)
        except Exception as exc:
            n_failed += 1
            warn(
                f"Error running NEB for {dft_file.stem} with {model_name}: {exc}",
                stacklevel=2,
            )
            # Without energies, the analysis treats this hop as failed
            band = [dft_band[0].copy(), dft_band[-1].copy()]
            for struct in band:
                struct.info["converged"] = False
        write(out_dir / dft_file.name, band, format="extxyz")

    # Logs the case as failed, so that it is not skipped when resuming
    if n_failed == len(dft_files):
        raise RuntimeError(f"All hops failed for {material} with {model_name}")
