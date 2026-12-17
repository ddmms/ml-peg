"""Batched fixed-cell OC20NEB optimisation with NVIDIA ALCHEMI."""

from __future__ import annotations

from ase.constraints import FixAtoms
import numpy as np


def _fixed_indices(image):
    """
    Only FixAtoms can be represented by ALCHEMI's fixed-atom mask.

    Parameters
    ----------
    image
        ASE image with optional FixAtoms constraints.

    Returns
    -------
    tuple[int, ...]
        Sorted fixed atom indices.
    """
    indices = set()
    for constraint in image.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError(f"Unsupported OC20NEB constraint: {constraint!r}")
        indices.update(map(int, constraint.get_indices()))
    return tuple(sorted(indices))


def _update_images(images, positions):
    """
    Validate the returned band before changing any ASE images.

    Parameters
    ----------
    images
        ASE images in reaction order, including both endpoints.
    positions
        Optimised coordinates with shape (images, atoms, 3).
    """
    if (
        positions.shape != (len(images), len(images[0]), 3)
        or not np.isfinite(positions).all()
    ):
        raise ValueError("Invalid ALCHEMI NEB positions")
    for index in (0, -1):
        if not np.allclose(
            images[index].positions, positions[index], rtol=0, atol=1e-5
        ):
            raise ValueError("ALCHEMI moved a fixed endpoint")
    fixed = list(_fixed_indices(images[0]))
    for image, xyz in zip(images[1:-1], positions[1:-1], strict=True):
        if not np.allclose(image.positions[fixed], xyz[fixed], rtol=0, atol=1e-5):
            raise ValueError("ALCHEMI moved a fixed atom")
    for image, xyz in zip(images[1:-1], positions[1:-1], strict=True):
        image.set_positions(xyz)


def optimize(bands, calculator, fmax):
    """
    Run regular and climbing-image FIRE2 together, then return positions to ASE.

    Parameters
    ----------
    bands
        Equal-length lists of ASE images, one per reaction.
    calculator
        Single-head CUDA MACE calculator shared by the batch.
    fmax
        Climbing-image force threshold in eV/Å.
    """
    from nvalchemi.data import AtomicData, Batch
    from nvalchemi.dynamics.mep import NEB, ClimbingImageConfig
    from nvalchemi.models.mace import MACEWrapper
    import torch

    model = calculator.models[0]
    dtype = next(model.parameters()).dtype
    device = calculator.device
    fixed = {}
    data = []
    for index, images in enumerate(bands):
        mask = _fixed_indices(images[0])
        if any(_fixed_indices(image) != mask for image in images[1:]):
            raise ValueError("OC20NEB requires the same fixed atoms in every image")
        if mask:
            fixed[index] = mask
        data.extend(
            AtomicData.from_atoms(image, device=device, dtype=dtype) for image in images
        )

    batch = Batch.from_data_list(data)
    batch.set_group_layout(
        torch.arange(len(bands), device=device).repeat_interleave(len(bands[0]))
    )
    batch.energy = batch.positions.new_zeros(batch.num_graphs)
    batch.forces = torch.zeros_like(batch.positions)
    batch.velocities = torch.zeros_like(batch.positions)
    neb = NEB(
        model=MACEWrapper(model).eval().to(device),
        spring=0.1,
        climbing=ClimbingImageConfig(
            selection="dynamic",
            regular_fmax=0.45,
            max_regular_steps=200,
            max_climbing_steps=300,
        ),
        fmax=fmax,
        n_steps=500,
        fixed_atom_indices=fixed,
    )
    positions = neb.run(batch).positions.detach().cpu().numpy()
    offset = 0
    for images in bands:
        end = offset + len(images) * len(images[0])
        _update_images(images, positions[offset:end].reshape(len(images), -1, 3))
        offset = end


def get_calculator(spec):
    """
    Skip unsupported models before downloading or relaxing any reactions.

    Parameters
    ----------
    spec
        ML-PEG model registry entry.

    Returns
    -------
    MACECalculator
        Validated calculator at the benchmark precision.
    """
    import pytest

    if getattr(spec, "class_name", None) != "mace_mp":
        pytest.skip("ALCHEMI OC20NEB supports only mace_mp calculators")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("ALCHEMI OC20NEB requires CUDA")
    pytest.importorskip(
        "nvalchemi.dynamics.mep", reason="Install --group nvalchemi-neb"
    )
    from mace.calculators import MACECalculator

    calc = spec.get_calculator(precision="high")
    if (
        not isinstance(calc, MACECalculator)
        or calc.model_type != "MACE"
        or len(calc.models) != 1
        or len(calc.available_heads) != 1
        or torch.device(calc.device).type != "cuda"
    ):
        pytest.skip("ALCHEMI OC20NEB requires one single-head CUDA MACE model")
    return calc


def _optimize_batch(bands, calculator, fmax):
    """
    Retry large paths individually only when CUDA runs out of memory.

    Parameters
    ----------
    bands
        Equal-length lists of ASE images, one per reaction.
    calculator
        Single-head CUDA MACE calculator shared by the batch.
    fmax
        Climbing-image force threshold in eV/Å.
    """
    import torch

    try:
        optimize(bands, calculator, fmax)
        return
    except torch.cuda.OutOfMemoryError:
        if len(bands) == 1:
            raise
    # Leave the exception handler before retrying to release the failed batch.
    for band in bands:
        optimize([band], calculator, fmax)


def run(jobs, calculator, fmax):
    """
    Keep Janus endpoint relaxation, IDPP interpolation and ASE scoring.

    Parameters
    ----------
    jobs
        Janus NEB calculations with endpoint structures and output paths.
    calculator
        Single-head CUDA MACE calculator shared by the batch.
    fmax
        Climbing-image force threshold in eV/Å.
    """
    from ase.io import write
    from janus_core.calculations.geom_opt import GeomOpt
    from matplotlib import pyplot as plt

    for job in jobs:
        GeomOpt(job.init_struct, **job.minimize_kwargs).run()
        job.minimize_kwargs["write_kwargs"]["filename"] = job.final_struct_min_path
        GeomOpt(job.final_struct, **job.minimize_kwargs).run()
        job.interpolate()

    _optimize_batch([job.images for job in jobs], calculator, fmax)
    for job in jobs:
        job.neb.climb = True
        # Re-evaluate with ASE. ALCHEMI's stopping rule and raw barrier differ.
        job.run_nebtools()
        for image in job.images:
            image.info["mlip_energy"] = image.get_potential_energy()
            image.info["converged"] = bool(job.results["max_force"] < fmax)
        write(job.write_kwargs["filename"], job.images)
        job.plot_band = True
        plt.close(job.plot())
