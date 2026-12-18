"""Tools for the brittle_crack calculation: cases, constants, clusters and traces."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
from warnings import warn

from ase import Atoms
from ase.units import GPa, J, m
import numpy as np
import yaml

CASES_PATH = Path(__file__).with_name("cases.yml")
S3_KEY = "inputs/fracture/brittle_crack/brittle_crack.zip"
S3_FILENAME = "brittle_crack.zip"
REFERENCE_DIR = "reference"  # DFT references copied into each model's outputs
# step limit of the bulk and ordering relaxations (a model that cannot relax in this
# many steps fails the constants, or leaves that ordering frame unscored)
MAX_STEPS = 500
# vacuum between periodic images when a partly periodic cluster has to be passed to a
# model as fully periodic (A); larger than twice the cutoff of the models that need it
VACUUM = 20.0
TRACE = {
    "ftol": 2e-3,
    "dr_cap": 0.05,
    "max_points": 600,
    "k_window": (0.3, 3.0),
    "stop_after_folds": 2,
    "extra_after_last_fold": 1.15,
    "max_calls_per_point": 60,
    "start_max_iter": 300,
}


def load_cases(path: Path = CASES_PATH) -> dict[str, dict]:
    """
    Load the benchmark cases.

    Parameters
    ----------
    path
        Path to cases.yml.

    Returns
    -------
    dict[str, dict]
        Case settings by case name.
    """
    return yaml.safe_load(Path(path).read_text())["cases"]


def load_orderings(path: Path = CASES_PATH) -> dict[str, dict]:
    """
    Load the branch-ordering checks.

    Parameters
    ----------
    path
        Path to cases.yml.

    Returns
    -------
    dict[str, dict]
        Ordering settings (``label``, ``states``) by name.
    """
    return yaml.safe_load(Path(path).read_text()).get("orderings", {})


def pair_distance_z(atoms: Atoms, i: int, j: int) -> float:
    """
    Return the distance of two atoms with the minimum image along the front (z).

    Parameters
    ----------
    atoms
        Structure (periodic along the cell's third vector).
    i, j
        Atom indices.

    Returns
    -------
    float
        Distance (A).
    """
    v = atoms.positions[j] - atoms.positions[i]
    fz = float(atoms.cell[2, 2])
    v[2] -= fz * np.round(v[2] / fz)
    return float(np.linalg.norm(v))


def vacuum_padded(calc, vacuum: float = VACUUM):
    """
    Wrap a calculator so a model that needs full periodicity can run the clusters.

    Some models reject structures that are periodic along a subset of axes. The wrapped
    calculator first hands a partly periodic structure to the model as it is. Only if
    the model raises is the structure passed with all axes periodic and each
    non-periodic cell vector lengthened to the extent of the atoms plus ``vacuum``, so
    that periodic images along it do not interact; the model is then given padded
    cells from there on, with a warning. A model that accepts partial periodicity,
    and any fully periodic or non-periodic structure, is evaluated unchanged.

    Parameters
    ----------
    calc
        ASE calculator of the model.
    vacuum
        Vacuum between periodic images along each non-periodic axis (A).

    Returns
    -------
    Calculator
        Calculator giving the model's energy and forces.
    """
    from ase.calculators.calculator import Calculator, all_changes

    def padded_copy(atoms: Atoms) -> Atoms:
        """
        Return a fully periodic copy with vacuum along the non-periodic axes.

        Parameters
        ----------
        atoms
            Partly periodic structure in an orthorhombic cell.

        Returns
        -------
        Atoms
            The fully periodic copy.
        """
        if not np.allclose(atoms.cell, np.diag(np.diag(atoms.cell)), atol=1e-8):
            raise NotImplementedError("vacuum padding needs an orthorhombic cell")
        padded = atoms.copy()
        cell = np.array(padded.cell)
        for axis in np.flatnonzero(~padded.pbc):
            cell[axis, axis] = np.ptp(padded.positions[:, axis]) + vacuum
        padded.set_cell(cell, scale_atoms=False)
        padded.set_pbc(True)
        return padded

    def evaluate(atoms: Atoms) -> dict:
        """
        Return the model's energy and forces on a structure.

        Parameters
        ----------
        atoms
            Structure to evaluate.

        Returns
        -------
        dict
            Results with ``energy`` and ``forces``.
        """
        return {
            "energy": float(calc.get_potential_energy(atoms)),
            "forces": np.array(calc.get_forces(atoms)),
        }

    class VacuumPadded(Calculator):
        """Energy and forces of ``calc``, on a padded structure if it needs one."""

        implemented_properties = ["energy", "forces", "stress"]
        # None until the model has seen a partly periodic structure
        needs_padding: bool | None = None

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            """
            Evaluate the wrapped calculator, padding ``atoms`` only if it must.

            Parameters
            ----------
            atoms
                Structure to evaluate.
            properties
                Properties requested (energy and forces are always computed; no
                stress for a padded structure).
            system_changes
                Changes since the last call.
            """
            super().calculate(atoms, properties, system_changes)
            structure = self.atoms.copy()
            structure.set_constraint()
            partly = bool(structure.pbc.any() and not structure.pbc.all())
            padded = partly and self.needs_padding is True
            if padded:
                self.results = evaluate(padded_copy(structure))
            elif partly and self.needs_padding is None:
                try:
                    self.results = evaluate(structure)
                    self.needs_padding = False
                except Exception as exc:
                    # raises again if the padded structure fails too
                    self.results = evaluate(padded_copy(structure))
                    self.needs_padding = padded = True
                    warn(
                        f"model rejected a partly periodic structure ({exc}); "
                        f"using fully periodic cells with {vacuum:g} A of vacuum",
                        stacklevel=2,
                    )
            else:
                self.results = evaluate(structure)
            if "stress" in (properties or []):
                if padded:
                    raise NotImplementedError("no stress for a vacuum-padded structure")
                self.results["stress"] = np.array(calc.get_stress(structure))

    return VacuumPadded()


def ordering_relaxations(
    frames: list[Atoms],
    calc,
    q_triple,
    fmax: float = 0.01,
    steps: int = MAX_STEPS,
) -> list[Atoms]:
    """
    Relax the DFT states of an ordering-over-load check at fixed K with a model.

    Each frame's clamped atoms (array ``fixed`` = 1) hold its K field; the other atoms
    relax with LBFGS from the DFT geometry.

    Parameters
    ----------
    frames
        DFT states (info ``state``, ``K_over_KG``, ``REF_energy``; array ``fixed``).
    calc
        ASE calculator of the model.
    q_triple
        Atoms (i, j, l) of the state coordinate q = d(j, l) - d(i, l), which tells the
        states apart.
    fmax
        Force tolerance of the relaxation (eV/A).
    steps
        Step limit of each relaxation.

    Returns
    -------
    list[Atoms]
        Relaxed copies with info ``model_energy`` (relaxed), ``model_energy_dft_geom``
        (at the DFT geometry), ``model_q`` and ``model_converged`` (not ``energy``,
        which the extxyz reader moves to a calculator).
    """
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS

    a, b, c = (int(x) for x in q_triple)
    out = []
    for frame in frames:
        atoms = neutral_lowest_spin(frame.copy())
        if "fixed" in atoms.arrays:
            atoms.set_constraint(FixAtoms(mask=atoms.arrays["fixed"] != 0))
        atoms.calc = calc
        e_dft_geom = float(atoms.get_potential_energy())
        converged = bool(LBFGS(atoms, logfile=None).run(fmax=fmax, steps=steps))
        energy = float(atoms.get_potential_energy())
        atoms.calc = None
        atoms.set_constraint()
        atoms.info.update(
            model_energy=energy,
            model_energy_dft_geom=e_dft_geom,
            model_q=pair_distance_z(atoms, b, c) - pair_distance_z(atoms, a, c),
            model_converged=converged,
        )
        out.append(atoms)
    return out


def neutral_lowest_spin(atoms: Atoms) -> Atoms:
    """
    Mark a structure as neutral and in its lowest spin state for the model.

    The multiplicity is 1 for an even electron count and 2 for an odd one, as the DFT
    references: the (110)[1-10] cluster (96 Si, 39 H) is a doublet; the other clusters,
    bulk and slabs have no net moment.

    Parameters
    ----------
    atoms
        Structure (modified in place).

    Returns
    -------
    Atoms
        The same structure, with info ``charge`` 0 and ``spin`` (multiplicity) 1 or 2.
    """
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1 + int(atoms.numbers.sum()) % 2
    return atoms


def _checked_lbfgs():
    """
    Return an LBFGS that raises when a run does not converge.

    matscipy's ``fit_elastic_constants`` discards the optimiser's return value, so a
    strained cell that hits the step limit would otherwise be fitted silently.

    Returns
    -------
    type
        LBFGS subclass whose ``run`` raises ``RuntimeError`` on non-convergence.
    """
    from ase.optimize import LBFGS

    class CheckedLBFGS(LBFGS):
        """LBFGS whose ``run`` raises if it does not converge."""

        def run(self, **kwargs):
            """
            Run, raising if the step limit is hit first.

            Parameters
            ----------
            **kwargs
                Optimiser run arguments.

            Returns
            -------
            bool
                True (the run converged).

            Raises
            ------
            RuntimeError
                If the run did not converge.
            """
            if not super().run(**kwargs):
                raise RuntimeError(
                    "elastic-constant relaxation did not converge in "
                    f"{kwargs.get('steps')} steps"
                )
            return True

    return CheckedLBFGS


def material_constants(calc, symbol: str = "Si") -> dict:
    """
    Compute the lattice constant and relaxed-ion cubic elastic constants of a model.

    Parameters
    ----------
    calc
        ASE calculator.
    symbol
        Element of the diamond lattice.

    Returns
    -------
    dict
        Lattice constant ``a0`` (A) and ``C11``, ``C12``, ``C44`` (eV/A^3).
    """
    from ase.build import bulk
    from ase.filters import StrainFilter
    from ase.optimize import LBFGS
    from matscipy.elasticity import fit_elastic_constants

    cell = neutral_lowest_spin(bulk(symbol, "diamond", cubic=True))
    cell.calc = calc
    if not LBFGS(StrainFilter(cell), logfile=None).run(fmax=1e-5, steps=MAX_STEPS):
        raise RuntimeError(f"lattice relaxation did not converge in {MAX_STEPS} steps")
    a0 = float(cell.cell.lengths()[0])
    c, _ = fit_elastic_constants(
        cell,
        symmetry="cubic",
        delta=1e-3,
        N_steps=5,
        optimizer=_checked_lbfgs(),
        fmax=1e-5,
        steps=MAX_STEPS,
        verbose=False,
    )
    return {
        "a0": float(a0),
        "C11": float(c[0, 0]),
        "C12": float(c[0, 1]),
        "C44": float(c[3, 3]),
    }


def cleavage_energy(calc, a0: float, surface, front, symbol: str = "Si") -> float:
    """
    Compute the relaxed energy of the surface the crack opens.

    The slab is built in the crack's own orientation and cut at the widest interlayer
    gap nearest the cell middle (the shuffle plane for (111)).

    Parameters
    ----------
    calc
        ASE calculator.
    a0
        Lattice constant (A).
    surface
        Crack plane normal (Miller indices).
    front
        Crack front direction.
    symbol
        Element.

    Returns
    -------
    float
        Surface energy (eV/A^2).

    Raises
    ------
    RuntimeError
        If the slab relaxation does not converge.
    """
    from ase.optimize import LBFGS
    from matscipy.fracture_mechanics.clusters import diamond

    slab = neutral_lowest_spin(
        diamond(symbol, a0, [2, 6, 1], list(surface), list(front))
    )
    slab.set_pbc(True)
    slab.wrap()
    slab.calc = calc
    e_bulk = slab.get_potential_energy()
    y = np.sort(np.unique(np.round(slab.positions[:, 1], 4)))
    gaps, centres = np.diff(y), 0.5 * (y[1:] + y[:-1])
    widest = gaps > gaps.max() - 1e-3
    mid = slab.cell.lengths()[1] / 2
    y_cut = centres[widest][np.argmin(np.abs(centres[widest] - mid))]
    slab.translate([0, -y_cut, 0])
    slab.wrap()
    cell = slab.cell.copy()
    cell[1, 1] += 15.0
    slab.set_cell(cell)
    if not LBFGS(slab, logfile=None).run(fmax=1e-5, steps=2000):
        raise RuntimeError("cleavage slab relaxation did not converge in 2000 steps")
    area = np.linalg.norm(np.cross(slab.cell[0], slab.cell[2]))
    return float((slab.get_potential_energy() - e_bulk) / (2 * area))


def crack(case: dict, consts: dict):
    """
    Build the anisotropic crack of a case for given elastic constants.

    Parameters
    ----------
    case
        Case settings.
    consts
        Elastic constants ``C11``, ``C12``, ``C44`` (eV/A^3).

    Returns
    -------
    CubicCrystalCrack
        The crack.
    """
    from matscipy.fracture_mechanics.crack import CubicCrystalCrack

    return CubicCrystalCrack(
        case["crack_surface"],
        case["crack_front"],
        C11=consts["C11"],
        C12=consts["C12"],
        C44=consts["C44"],
    )


def topology_constants(case: dict) -> dict:
    """
    Return the reference (DFT) constants of a case in eV/A units.

    Parameters
    ----------
    case
        Case settings.

    Returns
    -------
    dict
        ``a0`` (A), ``C11``, ``C12``, ``C44`` (eV/A^3) and ``gamma`` (eV/A^2).
    """
    t = case["topology"]
    return {
        "a0": t["a0"],
        "C11": t["C11"] * GPa,
        "C12": t["C12"] * GPa,
        "C44": t["C44"] * GPa,
        "gamma": t["surface_energy"] * J / m**2,
    }


def reference_cluster(case: dict) -> Atoms:
    """
    Build the DFT-topology cluster of a case.

    Parameters
    ----------
    case
        Case settings.

    Returns
    -------
    Atoms
        The reference cluster (``clamped_cluster`` with the topology constants).
    """
    from matscipy.fracture_mechanics.clusters import clamped_cluster

    t = topology_constants(case)
    crk = crack(case, t)
    k_g = crk.k1g(t["gamma"])
    return clamped_cluster(
        crk,
        case["topology"].get("k", 1.0) * k_g,
        tuple(case["n"]),
        tuple(case["skin"]),
        a0=t["a0"],
        crack_surface=case["crack_surface"],
        crack_front=case["crack_front"],
        symbol=case["symbol"],
        tip_offset=case["tip_offset"],
        stagger_caps=case["stagger_caps"],
        passivate=case["passivate"],
    )


def model_problem(case: dict, calc, consts: dict):
    """
    Set up a model's clamped problem on the case's reference topology.

    Parameters
    ----------
    case
        Case settings.
    calc
        ASE calculator of the model.
    consts
        Model constants: ``a0``, ``C11``, ``C12``, ``C44`` (eV/A^3), ``gamma`` (eV/A^2).

    Returns
    -------
    tuple
        The ``ClampedProblem``, the model cluster and K_G (eV/A^2.5).
    """
    from matscipy.fracture_mechanics.clusters import cluster_like
    from matscipy.fracture_mechanics.continuation import ClampedProblem
    from matscipy.fracture_mechanics.crack import SinclairCrack, regions_from_groups

    ref = reference_cluster(case)
    crk = crack(case, consts)
    k_g = crk.k1g(consts["gamma"])
    k0 = case["start_k"]
    atoms = neutral_lowest_spin(cluster_like(ref, crk, k0 * k_g, consts["a0"]))
    cryst = atoms.copy()
    cryst.positions = atoms.arrays["reference"]
    regions_from_groups(cryst)
    sinclair = SinclairCrack(
        crk,
        cryst,
        calc,
        k0 * k_g,
        alpha=atoms.info["tip_x"] - cryst.cell[0, 0] / 2,
        vacuum=0.0,
        variable_alpha=False,
        variable_k=True,
        energy="total",
    )
    return ClampedProblem(sinclair, k_g, atoms=atoms), atoms, k_g


def precon_calculator(name: str):
    """
    Build the many-body potential of the corrector's surrogate Jacobian.

    Parameters
    ----------
    name
        Potential name from cases.yml.

    Returns
    -------
    Calculator
        A matscipy Manybody calculator with a Hessian.
    """
    from matscipy.calculators.manybody import Manybody

    if name == "stillinger_weber":
        from matscipy.calculators.manybody.explicit_forms.stillinger_weber import (
            Stillinger_Weber_PRB_31_5262_Si,
            StillingerWeber,
        )

        return Manybody(**StillingerWeber(Stillinger_Weber_PRB_31_5262_Si))
    raise ValueError(f"unknown preconditioner potential {name!r}")


def _ran_down_from_start(frames: list[Atoms], status: str, start_k: float) -> bool:
    """
    Return whether a trace left the load window downwards without meeting a fold.

    Parameters
    ----------
    frames
        Traced frames (info ``K_over_KG``, ``branch``).
    status
        Trace status.
    start_k
        Start load of the trace (K/K_G).

    Returns
    -------
    bool
        True if the trace only moved down in load along its starting branch.
    """
    return (
        status == "window"
        and len(frames) > 1
        and frames[-1].info["K_over_KG"] < start_k
        and all(f.info["branch"] == "stable" for f in frames)
        and max(f.info["K_over_KG"] for f in frames) < start_k + 0.01
    )


@contextmanager
def _first_step_in_load(cont):
    """
    Make the tracer's first predictor step a step in the load alone.

    ``trace_s_curve`` takes its first tangent from one ``bordered_solve`` call with the
    surrogate Jacobian; within this context that first call returns the unit load
    direction it was asked for, and later calls (the correctors') are unchanged.

    Parameters
    ----------
    cont
        The ``matscipy.fracture_mechanics.continuation`` module.

    Yields
    ------
    None
        Control, with the first tangent replaced.
    """
    original, first = cont.bordered_solve, [True]

    def bordered_solve(jac, tangent, rhs_f, rhs_g):
        """
        Return the requested direction on the first call, else the bordered solve.

        Parameters
        ----------
        jac
            Jacobian of the residual.
        tangent
            Tangent bordering the system (on the first call, the load direction).
        rhs_f
            Right-hand side of the residual rows.
        rhs_g
            Right-hand side of the border row.

        Returns
        -------
        np.ndarray
            The load direction on the first call, else the solution.
        """
        if first[0]:
            first[0] = False
            return np.array(tangent, float)
        return original(jac, tangent, rhs_f, rhs_g)

    cont.bordered_solve = bordered_solve
    try:
        yield
    finally:
        cont.bordered_solve = original


def trace_case(case: dict, calc, consts: dict, **settings) -> tuple[list[Atoms], str]:
    """
    Trace a model's S-curve on a case.

    Parameters
    ----------
    case
        Case settings.
    calc
        ASE calculator of the model.
    consts
        Model constants (``a0``, ``C11``, ``C12``, ``C44``, ``gamma``).
    **settings
        Overrides of the trace settings (``TRACE``).

    Returns
    -------
    tuple[list[Atoms], str]
        Traced frames (with info ``REF_energy``) and the trace status;
        ``"failed: <message>"`` if the tracer raised.
    """
    from matscipy.fracture_mechanics import continuation as cont

    problem, _, _ = model_problem(case, calc, consts)
    surrogate = cont.HessianSurrogate(problem, precon_calculator(case["precon"]))
    trace_settings = cont.TraceSettings(**{**TRACE, **settings})
    try:
        frames, status = cont.trace_s_curve(
            problem, surrogate, case["start_k"], settings=trace_settings
        )
        if _ran_down_from_start(frames, status, case["start_k"]):
            # The first step follows the surrogate's tangent, and for some models the
            # corrected point lands below the start load; the secant steps then run
            # down to the bottom of the window without meeting a fold. Retrace with a
            # first step in the load alone, which fixes the direction.
            problem, _, _ = model_problem(case, calc, consts)
            surrogate = cont.HessianSurrogate(
                problem, precon_calculator(case["precon"])
            )
            with _first_step_in_load(cont):
                frames, status = cont.trace_s_curve(
                    problem, surrogate, case["start_k"], settings=trace_settings
                )
    except RuntimeError as exc:
        return [], f"failed: {exc}"
    for f in frames:
        f.info["REF_energy"] = f.info["energy"]
    return frames, status


def copy_references(data_dir: Path, out_dir: Path, names) -> None:
    """
    Copy the DFT reference files into a model's outputs, so the analysis runs offline.

    Parameters
    ----------
    data_dir
        Directory of the downloaded reference data.
    out_dir
        Output directory of the model.
    names
        Case and ordering names; each file is ``<name>.extxyz``.
    """
    dest = Path(out_dir) / REFERENCE_DIR
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(Path(data_dir) / f"{name}.extxyz", dest / f"{name}.extxyz")
