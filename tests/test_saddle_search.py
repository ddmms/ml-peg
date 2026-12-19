"""Unit tests for the saddle search the Landscape17 benchmarks share."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import warnings

from ase import Atoms
from ase.calculators.calculator import all_changes
from ase.calculators.lj import LennardJones
from ase.io import read
import numpy as np
import pytest

from ml_peg.analysis.landscapes.stationary_points.hessian_metrics import (
    REACTION_MODE,
    SETTLED_FORCE,
    internal_basis,
)
from ml_peg.calcs.landscapes.stationary_points import calc_stationary_points as calc
from ml_peg.models.mock import MockCalculator

SYMBOLS = ["Ar"] * 5
# A first-order saddle of the Lennard-Jones pentamer (sigma 1 A, epsilon
# 1 eV): the square pyramid joining two copies of the trigonal bipyramid,
# found with Sella from the bipyramid. Lowest curvatures -1.47 and +35.2
# eV/A^2.
LJ5_SADDLE = np.array(
    [
        [-0.0890047599, 0.1210677242, -0.5949092871],
        [-0.5085338387, -0.1727734495, 0.3997114448],
        [-0.0034947763, 0.8238465853, 0.2713503343],
        [0.8841801415, -0.395433616, -0.7761209839],
        [0.6010161118, -0.1175190146, 0.2675653548],
    ]
)
LJ5_SADDLE_ENERGY = -8.19785
# A trigonal bipyramid, relaxed from beside the saddle.
LJ5_MINIMUM = np.array(
    [
        [-0.2114397778, -0.1234169502, -0.5707071328],
        [-0.5755678138, 0.0753792715, 0.4697461769],
        [0.2410787299, 0.7075980670, 0.0361103090],
        [0.8904960086, 0.0717681098, -0.6185878767],
        [0.4427533383, -0.3634600484, 0.3113342724],
    ]
)
LJ5_MINIMUM_ENERGY = -9.10381
FAILED = (None,) * 7


def _potential() -> calc._AseCalculatorPotential:
    """Build the Lennard-Jones pentamer's potential, cut off far beyond it."""
    return calc._AseCalculatorPotential(
        SYMBOLS, LennardJones(sigma=1.0, epsilon=1.0, rc=10.0)
    )


def _search(
    potential: calc._AseCalculatorPotential, **changes
) -> calc._SellaSaddleSearch:
    """Build the search with the benchmark's settings, bar any ``changes``."""
    settings = {
        "ts_conv_crit": calc.TS_CONV_CRIT,
        "ts_steps": calc.TS_STEPS,
        "pushoff": calc.PUSHOFF,
        "steepest_descent_conv_crit": calc.STEEPEST_DESCENT_CONV_CRIT,
    }
    return calc._SellaSaddleSearch(potential, **{**settings, **changes})


def _coords(positions: np.ndarray) -> calc.MolecularCoordinates:
    """Wrap positions as the coordinates topsearch hands a saddle search."""
    return calc.MolecularCoordinates(
        SYMBOLS, np.asarray(positions, dtype=float).flatten()
    )


def _with_clash(positions: np.ndarray) -> np.ndarray:
    """Copy ``positions`` with the second atom moved to 0.6 A from the first."""
    moved = positions.copy()
    moved[1] = moved[0] + np.array([0.6, 0.0, 0.0])
    return moved


def _stand_in(monkeypatch: pytest.MonkeyPatch, sella: object) -> None:
    """Have the search build ``sella`` where it builds Sella."""
    monkeypatch.setattr(calc, "_sella", lambda: sella)


class _ScriptedSella:
    """
    Stand in for Sella, walking the atoms through set geometries.

    One geometry per step. With ``converges``, the search reports convergence
    on the last one; otherwise it holds the last one until the step budget runs
    out, as a search that never converges. With ``rebuilds``, it asks for a
    Hessian before every step, as Sella does on a distorted geometry. It
    records how it was built.

    Parameters
    ----------
    script
        Geometries, N by 3, one per step.
    converges
        Whether the search converges on the last geometry.
    rebuilds
        Whether to ask for a Hessian before every step.
    """

    def __init__(
        self, script: list[np.ndarray], converges: bool, rebuilds: bool = False
    ) -> None:
        """Set the geometries to walk through."""
        self.script = script
        self.converges = converges
        self.rebuilds = rebuilds
        self.built: list[dict] = []
        self.nsteps = 0

    def __call__(self, atoms: Atoms, **settings) -> _ScriptedSella:
        """Be built on ``atoms``, as Sella is, recording the settings."""
        self.atoms, self.nsteps = atoms, 0
        self.built.append(settings)
        return self

    def converged(self) -> bool:
        """Say whether the search has converged, as Sella does after a run."""
        return self.converges and self.nsteps >= len(self.script)

    def irun(self, fmax: float, steps: int) -> Iterator[bool]:
        """Step through the script, yielding convergence as ASE's ``irun`` does."""
        self.fmax, self.steps = fmax, steps
        yield False
        while self.nsteps < steps:
            if self.rebuilds:
                self.built[-1]["hessian_function"](self.atoms)
            self.atoms.set_positions(
                self.script[min(self.nsteps, len(self.script) - 1)]
            )
            self.nsteps += 1
            yield self.converged()
            if self.converged():
                return


def test_importing_the_benchmark_leaves_jax_alone() -> None:
    """
    Sella, which reconfigures JAX for the whole process, waits for a search.

    A pytest session collects every benchmark, and a JAX model elsewhere in it
    must not be moved to the CPU, or to float64, because this one was imported.
    """
    code = (
        "import sys; "
        "import ml_peg.calcs.landscapes.stationary_points.calc_stationary_points; "
        "assert 'sella' not in sys.modules, 'sella was imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _reconverged_saddle_energy() -> float:
    """Reconverge a displaced pentamer saddle and return its energy."""
    rng = np.random.default_rng(0)
    start = LJ5_SADDLE + rng.normal(scale=0.02, size=LJ5_SADDLE.shape)
    _, energy, *_ = _search(_potential()).run(_coords(start))
    return float(energy)


def _warn_twice_then_fail() -> None:
    """Issue one deprecation warning twice, from one line, then fail."""
    for _ in range(2):
        warnings.warn("from the fresh process", DeprecationWarning, stacklevel=1)
    raise ZeroDivisionError("after warning")


class _TwoPartError(Exception):
    """An error pickling cannot rebuild, as it is made from two parts."""

    def __init__(self, first: str, second: str) -> None:
        super().__init__(f"{first} {second}")


def _fail_beyond_pickling() -> None:
    """Raise an error that does not survive pickling."""
    raise _TwoPartError("kept", "as text")


def _leave_a_thread_running() -> None:
    """Start a thread that would keep this process from ending for an hour."""
    threading.Thread(target=time.sleep, args=(3600,)).start()


def _note_start_then_finish(started: str, finished: str) -> None:
    """Create the file ``started``, then ``finished`` three seconds later."""
    Path(started).touch()
    time.sleep(3)
    Path(finished).touch()


def _note_pid_then_leave_a_thread_running(pid_file: str) -> None:
    """
    Write this process's ID to ``pid_file``, then leave a thread running.

    Parameters
    ----------
    pid_file
        File to write the process ID to.
    """
    Path(pid_file).write_text(str(os.getpid()))
    _leave_a_thread_running()


def test_a_search_in_a_fresh_process_leaves_this_one_alone(tmp_path: Path) -> None:
    """
    A search run in a fresh process reports back, and Sella never comes here.

    Checked from a fresh interpreter, which has certainly not imported Sella
    already. JAX's compilation cache goes to a temporary folder rather than the
    home one.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    code = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(Path(__file__).parent)!r})",
            "import test_saddle_search as tests",
            "run = tests.calc._run_in_fresh_process",
            "energy = run(tests._reconverged_saddle_energy)",
            "assert abs(energy - tests.LJ5_SADDLE_ENERGY) < 1e-4, energy",
            "assert 'sella' not in sys.modules, 'sella was imported'",
        ]
    )
    environment = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(tmp_path)}
    # -P keeps the working directory off the import path.
    subprocess.run([sys.executable, "-P", "-c", code], check=True, env=environment)


def test_a_fresh_process_warns_then_raises_here() -> None:
    """
    What the call in a fresh process warns and then raises happens here.

    A warning repeated from one line arrives once, and a deprecation, which a
    fresh process's default filters would drop, arrives too.
    """
    with (
        pytest.warns(DeprecationWarning, match="from the fresh process") as caught,
        pytest.raises(ZeroDivisionError, match="after warning"),
    ):
        calc._run_in_fresh_process(_warn_twice_then_fail)

    repeats = [item for item in caught if "fresh process" in str(item.message)]
    assert len(repeats) == 1


def test_an_error_that_pickling_cannot_carry_arrives_as_text() -> None:
    """An error the fresh process cannot send as itself still says what it was."""
    with pytest.raises(RuntimeError, match="_TwoPartError: kept as text"):
        calc._run_in_fresh_process(_fail_beyond_pickling)


def test_a_fresh_process_that_does_not_end_is_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A fresh process that has reported back but does not end is killed.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(calc, "FRESH_PROCESS_EXIT_WAIT", 1)
    began = time.monotonic()

    calc._run_in_fresh_process(_leave_a_thread_running)

    assert time.monotonic() - began < 30


def test_a_fresh_process_that_dies_is_an_error_here() -> None:
    """A fresh process that ends without reporting back raises an error here."""
    with pytest.raises(RuntimeError, match="exit code 3"):
        calc._run_in_fresh_process(os._exit, 3)


@pytest.mark.parametrize(
    "stop", [signal.SIGKILL, signal.SIGINT], ids=["killed", "interrupted"]
)
def test_a_fresh_process_ends_with_this_one(tmp_path: Path, stop: int) -> None:
    """
    A fresh process stops when the process that started it is stopped.

    Killed, its parent cannot act, and the fresh process ends itself.
    Interrupted, its parent ends the fresh process before it goes.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    stop
        Signal stopping the parent.
    """
    started, finished = tmp_path / "started", tmp_path / "finished"
    code = "\n".join(
        [
            # Python's own handler, which a shell starting this session in the
            # background may have left ignoring interrupts.
            "import signal",
            "signal.signal(signal.SIGINT, signal.default_int_handler)",
            "import sys",
            f"sys.path.insert(0, {str(Path(__file__).parent)!r})",
            "import test_saddle_search as tests",
            "tests.calc._run_in_fresh_process(",
            f"    tests._note_start_then_finish, {str(started)!r}, {str(finished)!r}",
            ")",
        ]
    )
    parent = subprocess.Popen([sys.executable, "-P", "-c", code])
    try:
        deadline = time.monotonic() + 60
        while not started.exists():
            assert time.monotonic() < deadline, "the fresh process never started"
            time.sleep(0.1)
        parent.send_signal(stop)
        parent.wait(timeout=30)
    finally:
        parent.kill()
    # Long enough for an orphaned process to have finished.
    time.sleep(5)
    assert not finished.exists()


def test_a_fresh_process_is_killed_if_this_one_is_interrupted_waiting_for_it(
    tmp_path: Path,
) -> None:
    """
    A fresh process is killed if this one is interrupted while it waits for it.

    The fresh process has reported back but does not end, and this one is
    interrupted while it gives it time to. Left alive, it would keep this one
    from exiting, each waiting for the other to end.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    pid_file = tmp_path / "pid"
    code = "\n".join(
        [
            # Python's own handler, which a shell starting this session in the
            # background may have left ignoring interrupts.
            "import signal",
            "signal.signal(signal.SIGINT, signal.default_int_handler)",
            "import sys",
            f"sys.path.insert(0, {str(Path(__file__).parent)!r})",
            "import test_saddle_search as tests",
            "tests.calc._run_in_fresh_process(",
            f"    tests._note_pid_then_leave_a_thread_running, {str(pid_file)!r}",
            ")",
        ]
    )
    parent = subprocess.Popen(
        [sys.executable, "-P", "-c", code], stderr=subprocess.PIPE, text=True
    )
    fresh = None
    try:
        deadline = time.monotonic() + 60
        while not pid_file.exists() or not pid_file.read_text():
            assert time.monotonic() < deadline, "the fresh process never started"
            time.sleep(0.1)
        fresh = int(pid_file.read_text())
        # Long enough for the report to have arrived, so that this one waits
        # for the fresh process to end.
        time.sleep(2)
        parent.send_signal(signal.SIGINT)
        _, errors = parent.communicate(timeout=30)
        assert "KeyboardInterrupt" in errors
        with pytest.raises(ProcessLookupError):
            os.kill(fresh, 0)
    finally:
        parent.kill()
        if fresh is not None:
            try:
                os.kill(fresh, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_the_benchmark_searches_in_a_fresh_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    The saddle benchmark hands its model and data to a fresh process to search.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """

    def searches(model_name: str, model: object, data_dir: Path) -> None:
        """Stand in for the searches, which must not run in this process."""
        raise AssertionError("the searches ran in this process")

    calls = []
    monkeypatch.setattr(calc, "_reconverge_transition_states", searches)
    monkeypatch.setattr(calc, "_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        calc,
        "_run_in_fresh_process",
        lambda function, *args: calls.append((function, args)),
    )
    model = object()

    calc.test_reconverge_transition_states(("toy", model))

    assert calls == [(searches, ("toy", model, tmp_path))]


def test_a_displaced_saddle_is_reconverged_and_joined_to_two_minima() -> None:
    """
    Sella walks back to the saddle, and the descents reach both bipyramids.

    In a fresh process, as the benchmark runs Sella, since importing it
    reconfigures JAX for the whole of this one, and other tests use JAX.
    """
    calc._run_in_fresh_process(_reconverge_a_displaced_saddle)
    assert "sella" not in sys.modules


def _reconverge_a_displaced_saddle() -> None:
    """Reconverge a displaced pentamer saddle with real Sella, and check it."""
    rng = np.random.default_rng(0)
    start = LJ5_SADDLE + rng.normal(scale=0.02, size=LJ5_SADDLE.shape)
    potential = _potential()
    search = _search(potential)

    saddle, energy, plus, e_plus, minus, e_minus, mode = search.run(_coords(start))

    assert search.failure is None
    assert 0 < search.n_steps <= calc.TS_STEPS
    assert 1 <= search.n_hessians <= calc.MAX_HESSIANS
    assert search.failed == []
    assert energy == pytest.approx(LJ5_SADDLE_ENERGY, abs=1e-4)
    assert energy == pytest.approx(potential.function(saddle))
    forces = np.linalg.norm(potential.gradient(saddle).reshape(-1, 3), axis=1)
    assert forces.max() <= calc.TS_CONV_CRIT
    # The descents go both ways from the saddle, into two copies of the
    # bipyramid with different atoms at its apices.
    assert e_plus == pytest.approx(LJ5_MINIMUM_ENERGY, abs=1e-4)
    assert e_minus == pytest.approx(LJ5_MINIMUM_ENERGY, abs=1e-4)
    assert np.abs(plus - minus).max() > 0.1
    # The mode handed to the descents is the reaction mode: a unit vector of
    # internal motion along which the model's curvature is the lowest one.
    atoms = Atoms(SYMBOLS, saddle.reshape(-1, 3))
    basis = internal_basis(atoms)
    hessian = calc._model_hessian(potential.atoms.calc, SYMBOLS, atoms.get_positions())
    assert np.linalg.norm(mode) == pytest.approx(1.0)
    assert np.allclose(basis @ (basis.T @ mode), mode)
    assert mode @ hessian @ mode == pytest.approx(search.curvatures[0])
    assert search.curvatures[0] < -REACTION_MODE < 0 < search.curvatures[1]


def test_sella_starts_from_the_models_own_hessian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Sella searches for a first-order saddle, in internal coordinates.

    It is given the same finite-difference Hessian as the Hessian metrics, and
    the search's own convergence criterion and step budget.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    sella = _ScriptedSella([LJ5_SADDLE], converges=True)
    _stand_in(monkeypatch, sella)
    potential = _potential()

    _search(potential).run(_coords(LJ5_SADDLE))

    (settings,) = sella.built
    assert settings["order"] == 1
    assert settings["internal"] is True
    assert (sella.fmax, sella.steps) == (calc.TS_CONV_CRIT, calc.TS_STEPS)
    expected = calc._model_hessian(potential.atoms.calc, SYMBOLS, LJ5_SADDLE)
    given = settings["hessian_function"](Atoms(SYMBOLS, LJ5_SADDLE))
    np.testing.assert_allclose(given, expected)


@pytest.mark.parametrize(
    ("start", "script", "converges", "rebuilds", "failure", "steps"),
    [
        # Out of the step budget, 5 here.
        (LJ5_SADDLE, [LJ5_SADDLE], False, False, "steps", 5),
        # Two atoms already too close: refused before Sella is built.
        (_with_clash(LJ5_SADDLE), [LJ5_SADDLE], True, False, "collapsed", 0),
        # Two atoms driven together on the second step: stopped there.
        (
            LJ5_SADDLE,
            [LJ5_SADDLE, _with_clash(LJ5_SADDLE), LJ5_SADDLE],
            True,
            False,
            "collapsed",
            2,
        ),
        # Converged, but on a minimum.
        (LJ5_SADDLE, [LJ5_MINIMUM], True, False, "not_first_order", 1),
        # Converged, as Sella sees it, where the model still pushes on the atoms.
        (LJ5_SADDLE, [1.02 * LJ5_SADDLE], True, False, "force", 1),
        # A Hessian on every step, until the budget of 3 here is spent.
        (LJ5_SADDLE, [LJ5_SADDLE], False, True, "hessians", 3),
    ],
)
def test_a_search_that_finds_no_saddle_says_why(
    monkeypatch: pytest.MonkeyPatch,
    start: np.ndarray,
    script: list[np.ndarray],
    converges: bool,
    rebuilds: bool,
    failure: str,
    steps: int,
) -> None:
    """
    Each way of finding no saddle is labelled, after as many steps as it took.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    start
        The guess.
    script
        The geometries Sella's stand-in walks through.
    converges
        Whether it converges on the last.
    rebuilds
        Whether it asks for a Hessian every step.
    failure
        The expected label.
    steps
        The steps it should have taken.
    """
    monkeypatch.setattr(calc, "MAX_HESSIANS", 3)
    sella = _ScriptedSella(script, converges=converges, rebuilds=rebuilds)
    _stand_in(monkeypatch, sella)
    search = _search(_potential(), ts_steps=5)

    assert search.run(_coords(start)) == FAILED
    assert (search.failure, search.n_steps) == (failure, steps)
    # Sella is built unless the guess was refused outright.
    assert bool(sella.built) == (steps > 0)


@pytest.mark.parametrize("where", ["sella", "descent"])
def test_an_error_costs_only_that_search_and_is_warned(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """
    An error anywhere in the search is caught, reported, and found nothing.

    The landscape search needs this: an error escaping a saddle search makes
    topsearch drop every saddle already found for that pair of minima.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    where
        Which part of the search raises.
    """

    def raises(*args, **kwargs) -> None:
        raise RuntimeError("the model failed here")

    if where == "sella":
        _stand_in(monkeypatch, raises)
    else:
        _stand_in(monkeypatch, _ScriptedSella([LJ5_SADDLE], converges=True))
        monkeypatch.setattr(calc.HybridEigenvectorFollowing, "steepest_descent", raises)
    search = _search(_potential())

    with pytest.warns(UserWarning, match="pair 3-4.*the model failed here"):
        result = search.run(_coords(LJ5_SADDLE), tag="pair 3-4")

    assert result == FAILED
    assert search.failure == "error"
    # The saddle Sella found is kept apart when only the descent from it
    # raised, for the stationary points benchmark to keep it.
    if where == "descent":
        position, energy = search.saddle
        np.testing.assert_allclose(position, LJ5_SADDLE.flatten())
        assert energy == pytest.approx(LJ5_SADDLE_ENERGY, abs=1e-4)
    else:
        assert search.saddle is None


def test_one_search_serves_many_guesses(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Nothing from one guess carries into the next.

    topsearch builds the search once and runs it on every guess.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    sella = _ScriptedSella([LJ5_MINIMUM], converges=True, rebuilds=True)
    _stand_in(monkeypatch, sella)
    search = _search(_potential())
    search.run(_coords(LJ5_SADDLE))
    assert (search.failure, search.n_steps, search.n_hessians) == (
        "not_first_order",
        1,
        1,
    )

    search.run(_coords(_with_clash(LJ5_SADDLE)))
    assert (search.failure, search.n_steps, search.n_hessians) == ("collapsed", 0, 0)
    assert search.end is None
    assert np.isnan(search.curvatures).all()

    # A pushoff that needed its fallback labels that saddle alone.
    descend = calc.HybridEigenvectorFollowing.steepest_descent
    labels = iter(["pushoff", None])

    def descends(self, transition_state, eigenvector) -> tuple:
        label = next(labels)
        if label is not None:
            self.failure = label
        return descend(self, transition_state, eigenvector)

    monkeypatch.setattr(calc.HybridEigenvectorFollowing, "steepest_descent", descends)
    sella.script, sella.rebuilds = [LJ5_SADDLE], False
    for expected in ("pushoff", None):
        saddle, *_ = search.run(_coords(LJ5_SADDLE))
        assert saddle is not None
        assert search.failure == expected
        assert search.curvatures[0] < 0

    # Nor does a saddle found on one guess stand for the next.
    search.run(_coords(_with_clash(LJ5_SADDLE)))
    assert search.saddle is None


def test_sella_itself_is_stopped_by_the_hessian_budget() -> None:
    """Real Sella, refused its first Hessian, stops the search as "hessians"."""
    calc._run_in_fresh_process(_search_without_hessians)
    assert "sella" not in sys.modules


def _search_without_hessians() -> None:
    """Search with real Sella and no Hessians allowed, and check where it stops."""
    # Set outright: this runs in a fresh process, which ends with the test.
    calc.MAX_HESSIANS = 0
    rng = np.random.default_rng(0)
    start = LJ5_SADDLE + rng.normal(scale=0.02, size=LJ5_SADDLE.shape)
    search = _search(_potential())

    assert search.run(_coords(start)) == FAILED
    assert (search.failure, search.n_hessians, search.n_steps) == ("hessians", 0, 0)
    np.testing.assert_allclose(search.end, start.flatten())


def test_a_search_out_of_hessians_ends_where_sella_stopped() -> None:
    """
    Real Sella moves to its next geometry before it asks for a Hessian there.

    So a search refused that Hessian stopped at the new geometry, which is the
    one recorded as where it ended, not the step before.
    """
    calc._run_in_fresh_process(_search_out_of_hessians)
    assert "sella" not in sys.modules


def _search_out_of_hessians() -> None:
    """Search from near a minimum with one Hessian allowed; check where it ends."""
    # Set outright: this runs in a fresh process, which ends with the test.
    calc.MAX_HESSIANS = 1
    potential = _potential()
    evaluated = []
    calculate = potential.atoms.calc.calculate

    def recording(atoms=None, *args, **kwargs) -> None:
        """
        Note where the model is evaluated, then evaluate it.

        Parameters
        ----------
        atoms
            Structure to evaluate.
        *args
            Passed on.
        **kwargs
            Passed on.
        """
        evaluated.append(atoms.get_positions().copy())
        calculate(atoms, *args, **kwargs)

    potential.atoms.calc.calculate = recording
    # Near a minimum Sella's Hessian has no downhill mode, so it asks for a new
    # one within a few steps.
    rng = np.random.default_rng(0)
    start = LJ5_MINIMUM + rng.normal(scale=0.02, size=LJ5_MINIMUM.shape)
    search = _search(potential)

    assert search.run(_coords(start)) == FAILED
    assert (search.failure, search.n_hessians) == ("hessians", 1)
    assert search.n_steps >= 1
    np.testing.assert_allclose(search.end, evaluated[-1].flatten())


def test_a_saddle_the_model_still_pushes_on_is_refused() -> None:
    """
    Real Sella converges on its own forces, so the model's are checked as well.

    Sella projects the forces onto its internal coordinates, which leaves out
    any net force or torque on the molecule. With every atom pulled alike by
    twice the force criterion, as a model that predicts forces directly can,
    it converges on the pentamer's saddle with every atom still pulled, and the
    search must not accept that.
    """
    calc._run_in_fresh_process(_search_while_pulled)
    assert "sella" not in sys.modules


def _search_while_pulled() -> None:
    """Search with every atom pulled by twice the force criterion; check the end."""
    pulled = _Pulled(2 * calc.TS_CONV_CRIT, on=range(len(SYMBOLS)))
    potential = calc._AseCalculatorPotential(SYMBOLS, pulled)
    rng = np.random.default_rng(0)
    start = LJ5_SADDLE + rng.normal(scale=0.02, size=LJ5_SADDLE.shape)
    search = _search(potential)

    result = search.run(_coords(start))
    assert search.failure == "force"
    assert result == FAILED
    # Sella stopped of its own accord, on the saddle of the pentamer alone.
    assert search.n_steps < calc.TS_STEPS
    end = Atoms(SYMBOLS, search.end.reshape(-1, 3))
    end.calc = LennardJones(sigma=1.0, epsilon=1.0, rc=10.0)
    assert np.linalg.norm(end.get_forces(), axis=1).max() < calc.TS_CONV_CRIT


class _NonFinite(LennardJones):
    """
    The pentamer's calculator, giving an infinite value for some properties.

    One force component, or the energy, as a model might at a geometry it
    cannot handle.

    Parameters
    ----------
    broken
        The properties it gives an infinite value for.
    """

    def __init__(self, broken: tuple[str, ...] = ("energy", "forces")) -> None:
        """Set what to break."""
        super().__init__(sigma=1.0, epsilon=1.0, rc=10.0)
        self.broken = broken

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> object:
        """Get a property, as ASE does, infinite if this one is broken."""
        value = super().get_property(name, atoms, allow_calculation)
        if name not in self.broken:
            return value
        if name == "forces":
            value = np.array(value, dtype=float)
            value[0, 0] = np.inf
            return value
        return np.inf


def test_failed_guesses_are_kept_with_where_sella_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Each guess that finds no saddle is kept, then where Sella left it, if anywhere.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    stopped = LJ5_SADDLE + 0.05
    sella = _ScriptedSella([stopped], converges=False)
    _stand_in(monkeypatch, sella)
    search = _search(_potential(), ts_steps=2)

    search.run(_coords(LJ5_SADDLE), tag="pair 3-4")
    search.run(_coords(_with_clash(LJ5_SADDLE)), tag="pair 5-6")
    sella.script, sella.converges = [LJ5_SADDLE], True
    search.run(_coords(LJ5_SADDLE), tag="pair 7-8")
    search.run(_coords(_with_clash(LJ5_SADDLE)))

    kept = [
        (a.info["kind"], a.info["guess"], a.info["tag"], a.info["failure"])
        for a in search.failed
    ]
    assert kept == [
        ("saddle_guess", 1, "pair 3-4", "steps"),
        ("saddle_search_end", 1, "pair 3-4", "steps"),
        ("saddle_guess", 2, "pair 5-6", "collapsed"),
        # Never an empty tag, which extxyz cannot read back.
        ("saddle_guess", 4, "none", "collapsed"),
    ]
    np.testing.assert_allclose(search.failed[0].get_positions(), LJ5_SADDLE)
    np.testing.assert_allclose(search.failed[1].get_positions(), stopped)
    np.testing.assert_allclose(
        search.failed[2].get_positions(), _with_clash(LJ5_SADDLE)
    )


class _Model:
    """Stand in for a registry model, giving the Lennard-Jones calculator."""

    def get_calculator(self, precision: str) -> LennardJones:
        """Get the pentamer's calculator, at the precision the benchmark needs."""
        assert precision == "high"
        return LennardJones(sigma=1.0, epsilon=1.0, rc=10.0)


class _ModelOf:
    """
    Stand in for a registry model, giving a set calculator.

    Parameters
    ----------
    calculator
        The calculator to give.
    """

    def __init__(self, calculator: object) -> None:
        """Hold the calculator."""
        self.calculator = calculator

    def get_calculator(self, precision: str) -> object:
        """Get the calculator, at the precision the benchmark needs."""
        assert precision == "high"
        return self.calculator


class _Raising(LennardJones):
    """
    The pentamer's calculator, raising for some properties, or some structures.

    Parameters
    ----------
    failing
        The properties it raises for.
    beyond
        Raise only for a structure whose mean x lies beyond this, in A; None
        to raise for every structure.
    """

    def __init__(
        self,
        failing: tuple[str, ...] = ("energy", "forces"),
        beyond: float | None = None,
    ) -> None:
        """Set what to raise for."""
        super().__init__(sigma=1.0, epsilon=1.0, rc=10.0)
        self.failing, self.beyond = failing, beyond

    def get_property(
        self, name: str, atoms: Atoms | None = None, allow_calculation: bool = True
    ) -> object:
        """Get a property, as ASE does, unless this one is to raise."""
        far = (
            self.beyond is None
            or atoms is None
            or atoms.get_positions()[:, 0].mean() > self.beyond
        )
        if name in self.failing and far:
            raise RuntimeError("the model failed here")
        return super().get_property(name, atoms, allow_calculation)


def _raises(*args: object, **kwargs: object) -> None:
    """Stand in for any step of the search, raising as a model might."""
    raise RuntimeError("the model failed here")


TOY = calc._Molecule(key="toy", directory="toy", xyz="toy.xyz")


def _toy_network(
    minima: list[np.ndarray], saddles: tuple[np.ndarray, ...] = ()
) -> calc.KineticTransitionNetwork:
    """
    Build a reference network of pentamer minima and saddles joining minimum 0.

    Parameters
    ----------
    minima
        Positions of each minimum.
    saddles
        Positions of each saddle, each joining minimum 0 to itself, as two copies
        of the bipyramid are one minimum.

    Returns
    -------
    topsearch.data.kinetic_transition_network.KineticTransitionNetwork
        The network.
    """
    network = calc.KineticTransitionNetwork()
    for minimum in minima:
        network.add_minimum(np.asarray(minimum).flatten(), LJ5_MINIMUM_ENERGY)
    for saddle in saddles:
        network.add_ts(np.asarray(saddle).flatten(), LJ5_SADDLE_ENERGY, 0, 0)
    return network


def _use_toy(
    set_attribute: Callable[[object, str, object], None],
    out: Path,
    network: calc.KineticTransitionNetwork | None,
    symbols: list[str] = SYMBOLS,
) -> None:
    """
    Point the benchmark at one toy molecule, writing into ``out``.

    Parameters
    ----------
    set_attribute
        ``monkeypatch.setattr`` in this process, or ``setattr`` in a fresh one.
    out
        Folder for the outputs, standing in for the data folder too.
    network
        The toy molecule's reference network.
    symbols
        Its chemical symbols.
    """
    set_attribute(calc, "MOLECULES", (TOY,))
    set_attribute(calc, "OUT_PATH", out)
    set_attribute(calc, "_data_dir", lambda: out)
    set_attribute(calc, "_network", lambda data_dir, molecule: (symbols, network))


def _reconverge(
    set_attribute: Callable[[object, str, object], None],
    out: Path,
    saddle: np.ndarray,
    minimum: np.ndarray,
) -> Path:
    """
    Run the benchmark's saddle reconvergence on the pentamer, into ``out``.

    Its reference is one minimum and one saddle joining it to itself, as two
    copies of the bipyramid are one minimum. Returns the model's output folder.
    """
    _use_toy(set_attribute, out, _toy_network([minimum], (saddle,)))
    calc._reconverge_transition_states("toy", _Model(), out)
    return out / "toy"


def test_the_benchmark_reconverges_a_saddle_with_its_settings(tmp_path: Path) -> None:
    """
    The benchmark builds the search with its settings and records the result.

    In a fresh process, as it runs real Sella (see
    ``test_a_displaced_saddle_is_reconverged_and_joined_to_two_minima``).

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    calc._run_in_fresh_process(_reconverge_with_the_settings, str(tmp_path))
    assert "sella" not in sys.modules


def _reconverge_with_the_settings(out: str) -> None:
    """
    Reconverge the pentamer saddle with real Sella into ``out``, and check it.

    Parameters
    ----------
    out
        Folder for the outputs.
    """
    built = []

    class _Recorded(calc._SellaSaddleSearch):
        """The search, recording the settings it is built with."""

        def __init__(self, potential: calc.Potential, **settings) -> None:
            built.append(settings)
            super().__init__(potential, **settings)

    # Set outright: this runs in a fresh process, which ends with the test.
    calc._SellaSaddleSearch = _Recorded
    # An earlier run's failures, which this run must not leave behind.
    stale = Path(out) / "toy" / "toy_failed_saddle_searches.extxyz"
    stale.parent.mkdir()
    stale.write_text("stale")

    folder = _reconverge(setattr, Path(out), LJ5_SADDLE, LJ5_MINIMUM)

    assert built == [
        {
            "ts_conv_crit": calc.TS_CONV_CRIT,
            "ts_steps": calc.TS_STEPS,
            "pushoff": calc.PUSHOFF,
            "steepest_descent_conv_crit": calc.STEEPEST_DESCENT_CONV_CRIT,
        }
    ]
    (record,) = read(folder / "toy_reconverged_saddles.extxyz", index=":")
    info = record.info
    assert (info["converged"], info["failure"], info["error"], info["hit_budget"]) == (
        True,
        "none",
        "none",
        False,
    )
    assert info["lowest_curvatures"][0] < -REACTION_MODE
    assert info["drift"] < 0.01
    # extxyz reads the "0,0" written back as numbers.
    np.testing.assert_array_equal(info["model_connects"], [0, 0])
    assert info["connectivity_preserved"]
    # Every file is written, empty where there is nothing to record: a model's
    # files are then always the mock's, and none from an earlier run survives.
    failed = read(folder / "toy_failed_saddle_searches.extxyz", ":", format="extxyz")
    assert failed == []
    endpoints = read(folder / "toy_saddle_endpoints.extxyz", index=":")
    assert [endpoint.info["settled"] for endpoint in endpoints] == [True, True]
    for endpoint in endpoints:
        assert endpoint.info["residual_force"] <= SETTLED_FORCE
        assert endpoint.info["lowest_curvature"] > REACTION_MODE


def test_a_failed_search_leaves_where_sella_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    A saddle not found keeps the reference geometry, and Sella's end is written.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    stopped = LJ5_SADDLE + 0.05
    _stand_in(monkeypatch, _ScriptedSella([stopped], converges=False, rebuilds=True))
    monkeypatch.setattr(calc, "TS_STEPS", 3)

    out = _reconverge(monkeypatch.setattr, tmp_path, LJ5_SADDLE, LJ5_MINIMUM)

    (record,) = read(out / "toy_reconverged_saddles.extxyz", index=":")
    info = record.info
    assert (info["converged"], info["failure"], info["steps"]) == (False, "steps", 3)
    assert (info["hit_budget"], info["hessians"], info["error"]) == (True, 3, "none")
    assert np.isnan(info["lowest_curvatures"]).all()
    np.testing.assert_allclose(record.get_positions(), LJ5_SADDLE, atol=1e-6)
    guess, end = read(out / "toy_failed_saddle_searches.extxyz", index=":")
    for frame, kind, positions in (
        (guess, "saddle_guess", LJ5_SADDLE),
        (end, "saddle_search_end", stopped),
    ):
        assert (frame.info["kind"], frame.info["molecule"], frame.info["label"]) == (
            kind,
            "toy",
            "ts0_0_0",
        )
        assert (frame.info["failure"], frame.info["steps"]) == ("steps", 3)
        np.testing.assert_allclose(frame.get_positions(), positions, atol=1e-6)
    # No saddle, so no endpoints, but the file is there, as the mock's is.
    assert read(out / "toy_saddle_endpoints.extxyz", ":", format="extxyz") == []


def test_an_error_in_the_search_is_recorded_and_fails_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    A search the model raised in is recorded as such, and the run then fails.

    It is no result, so it is recorded apart from a search that found no saddle,
    for the analysis to void the metrics it touches; and the run fails once
    every saddle has been tried, so that ml-peg's run log says so and
    ``--skip-completed`` tries it again.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    _stand_in(monkeypatch, _raises)

    with (
        pytest.warns(UserWarning, match="ts0_0_0: the model failed here"),
        pytest.raises(RuntimeError, match="raised on 1 of 1 saddles"),
    ):
        _reconverge(monkeypatch.setattr, tmp_path, LJ5_SADDLE, LJ5_MINIMUM)

    (record,) = read(tmp_path / "toy" / "toy_reconverged_saddles.extxyz", index=":")
    info = record.info
    assert (info["converged"], info["failure"], info["error"]) == (
        False,
        "error",
        "search",
    )
    assert np.isnan(info["drift"])


@pytest.mark.parametrize("where", ["descent", "settling"])
def test_an_error_after_the_saddle_keeps_it_and_fails_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, where: str
) -> None:
    """
    A saddle found stands when the model raises on the way to its minima.

    Only its connection is unknown; and the run fails at the end, as for any
    error.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    where
        Which step after the saddle raises: the descents, or settling their ends.
    """
    # Sella walks from the reference saddle, one atom displaced, to the model's.
    displaced = LJ5_SADDLE.copy()
    displaced[0, 0] += 0.1
    _stand_in(monkeypatch, _ScriptedSella([LJ5_SADDLE], converges=True))
    if where == "descent":
        monkeypatch.setattr(
            calc.HybridEigenvectorFollowing, "steepest_descent", _raises
        )
    else:
        monkeypatch.setattr(calc, "_settle", _raises)

    with (
        pytest.warns(UserWarning, match="the model failed here"),
        pytest.raises(RuntimeError, match="raised on 1 of 1 saddles"),
    ):
        _reconverge(monkeypatch.setattr, tmp_path, displaced, LJ5_MINIMUM)

    out = tmp_path / "toy"
    (record,) = read(out / "toy_reconverged_saddles.extxyz", index=":")
    info = record.info
    # Found, so no failure: the error says only the connection is unknown.
    assert (info["converged"], info["failure"], info["error"]) == (
        True,
        "none",
        "connectivity",
    )
    np.testing.assert_allclose(record.get_positions(), LJ5_SADDLE, atol=1e-6)
    assert 0.01 < info["drift"] < 0.1
    assert info["mlip_energy_ev"] == pytest.approx(LJ5_SADDLE_ENERGY, abs=1e-4)
    assert not info["connectivity_preserved"]
    # Nor is the saddle found written among the searches that found nothing.
    assert read(out / "toy_failed_saddle_searches.extxyz", ":", format="extxyz") == []
    assert read(out / "toy_saddle_endpoints.extxyz", ":", format="extxyz") == []


def _relax(
    monkeypatch: pytest.MonkeyPatch,
    out: Path,
    model: object,
    minima: list[np.ndarray],
    symbols: list[str] = SYMBOLS,
) -> list[Atoms]:
    """
    Run the benchmark's minimum reconvergence on toy minima, into ``out``.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    out
        Folder for the outputs.
    model
        The model to relax them with.
    minima
        The reference minima.
    symbols
        Their chemical symbols.

    Returns
    -------
    list[ase.atoms.Atoms]
        The records written, one per minimum.
    """
    _use_toy(monkeypatch.setattr, out, _toy_network(minima), symbols)
    calc.test_reconverge_minima(("toy", model))
    return read(out / "toy" / "toy_reconverged_minima.extxyz", index=":")


def _ends_at(position: np.ndarray) -> Callable[..., tuple]:
    """
    Stand in for topsearch's L-BFGS-B, reporting convergence at ``position``.

    Parameters
    ----------
    position
        Where the relaxation ends, N by 3.

    Returns
    -------
    Callable[..., tuple]
        A stand-in for ``lbfgs.minimise``.
    """

    def minimise(func_grad: Callable, **settings: object) -> tuple:
        """Report convergence at ``position``, as scipy does with warnflag 0."""
        flat = np.asarray(position, dtype=float).flatten()
        return flat, func_grad(flat)[0], {"warnflag": 0, "nit": 1}

    return minimise


# A linear Ar3 chain's spacing, in A, just beyond the stationary one, 1.12103:
# under slight tension, its rotations are no longer flat, and topsearch's
# check, which counts them among the curvatures, then passes the chain.
TAUT_ARGON_SPACING = 1.1211


def _linear_argon_trimer() -> np.ndarray:
    """
    Build a linear Ar3 chain under slight tension, the middle atom nudged.

    A second-order saddle of the Lennard-Jones trimer, all but stationary,
    moved 1e-4 A off its line, as a relaxation that stopped beside it would be.

    Returns
    -------
    numpy.ndarray
        Positions, 3 by 3.
    """
    spacing = TAUT_ARGON_SPACING
    return np.array([[0.0, 0.0, 0.0], [spacing, 1e-4, 0.0], [2 * spacing, 0.0, 0.0]])


class _Pulled(LennardJones):
    """
    The pentamer's calculator, plus a constant force along x on some atoms.

    Parameters
    ----------
    pull
        The force on each, in eV/A: on the first atom alone, past the
        bipyramid's hold on it, it has no minimum short of the coordinate bound.
    on
        The atoms pulled. Every atom pulled alike is a net force on the
        molecule, which a model that predicts forces directly can leave.
    """

    def __init__(self, pull: float, on: Iterable[int] = (0,)) -> None:
        """Set the pull."""
        super().__init__(sigma=1.0, epsilon=1.0, rc=10.0)
        self.pull, self.on = pull, list(on)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        """Calculate as Lennard-Jones does, then add the pull."""
        super().calculate(atoms, properties, system_changes)
        self.results["energy"] -= self.pull * self.atoms.positions[self.on, 0].sum()
        self.results["free_energy"] = self.results["energy"]
        forces = self.results["forces"].copy()
        forces[self.on, 0] += self.pull
        self.results["forces"] = forces


def test_a_relaxed_minimum_is_held_and_how_well_is_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    A minimum the model agrees with stays put, and the evidence is written.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    (record,) = _relax(monkeypatch, tmp_path, _Model(), [LJ5_MINIMUM])
    info = record.info
    assert (info["held_minimum"], info["error"], info["warnflag"]) == (True, "none", 0)
    assert info["drift"] < 1e-3
    assert info["max_force"] <= SETTLED_FORCE
    assert info["lowest_curvature"] > REACTION_MODE


def test_a_minimum_pinned_at_a_bound_has_not_converged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    An atom L-BFGS-B holds at a coordinate bound has force left, so no minimum.

    Pulled harder than the bipyramid holds it, the atom runs to topsearch's
    bound of 100 A. L-BFGS-B projects away its outward force there and
    reports convergence, and topsearch's own check accepts any structure at
    a bound without looking.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    model = _ModelOf(_Pulled(10.0))

    (record,) = _relax(monkeypatch, tmp_path, model, [LJ5_MINIMUM])

    info = record.info
    assert record.get_positions()[0, 0] == pytest.approx(100.0)
    potential = calc._AseCalculatorPotential(SYMBOLS, model.calculator)
    assert potential.check_valid_minimum(_coords(record.get_positions()))
    assert info["warnflag"] == 0
    assert info["max_force"] == pytest.approx(10.0)
    assert not info["held_minimum"]
    assert np.isnan(info["drift"])


def test_a_minimum_with_a_way_down_has_not_converged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    A structure with a downhill direction is no minimum, however small the force.

    The taut linear Ar3 chain has two internal curvatures of about
    -0.21 eV/A^2 and a force under ``SETTLED_FORCE``; topsearch's check, which
    keeps rotation in and ignores the six lowest eigenvalues, passes it.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    chain, symbols = _linear_argon_trimer(), ["Ar"] * 3
    potential = calc._AseCalculatorPotential(symbols, _Model().get_calculator("high"))
    assert potential.check_valid_minimum(
        calc.MolecularCoordinates(symbols, chain.flatten())
    )
    monkeypatch.setattr(calc.lbfgs, "minimise", _ends_at(chain))

    (record,) = _relax(monkeypatch, tmp_path, _Model(), [chain], symbols)

    info = record.info
    assert info["max_force"] <= SETTLED_FORCE
    assert info["lowest_curvature"] < -0.1
    assert not info["held_minimum"]
    assert np.isnan(info["drift"])


def test_a_flat_potential_holds_no_minimum(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    ml-peg's mock model, zero everywhere, leaves a minimum in place but holds nothing.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    (record,) = _relax(monkeypatch, tmp_path, _ModelOf(MockCalculator()), [LJ5_MINIMUM])
    info = record.info
    assert info["max_force"] == 0.0
    assert not info["held_minimum"]
    assert np.isnan(info["drift"])


def test_a_relaxation_the_model_raised_in_is_recorded_and_fails_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    An error is recorded where it happened, the rest kept, and the run then fails.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    far = LJ5_MINIMUM + np.array([10.0, 0.0, 0.0])
    model = _ModelOf(_Raising(beyond=5.0))

    with (
        pytest.warns(UserWarning, match="failed on min01: the model failed here"),
        pytest.raises(RuntimeError, match="raised on 1 of 2 minima"),
    ):
        _relax(monkeypatch, tmp_path, model, [LJ5_MINIMUM, far])

    kept, failed = read(tmp_path / "toy" / "toy_reconverged_minima.extxyz", index=":")
    assert (kept.info["error"], failed.info["error"]) == ("none", "relaxation")
    assert kept.info["held_minimum"]
    assert kept.info["drift"] < 1e-3
    assert np.isnan(failed.info["drift"])


def _stationary_point() -> Atoms:
    """Build the bipyramid as the benchmark reads a reference stationary point."""
    return Atoms(
        SYMBOLS,
        LJ5_MINIMUM,
        info={
            "molecule": "toy",
            "kind": "minimum",
            "label": "min00",
            "ref_energy_ev": 0.0,
        },
    )


# What a broken model does instead of answering, and what the warning says.
BROKEN = {
    "raises": (_Raising, "the model failed here"),
    "infinite": (_NonFinite, "the model gave a non-finite value"),
}


@pytest.mark.parametrize("how", BROKEN)
@pytest.mark.parametrize("failing", ["energy", "forces"])
def test_energy_and_forces_fail_apart(failing: str, how: str) -> None:
    """
    Either can fail without the other, voiding only its own metric.

    An infinite value is an error, as a raise is.

    Parameters
    ----------
    failing
        The one that fails.
    how
        Whether it raises or is infinite.
    """
    model, message = BROKEN[how]
    with pytest.warns(UserWarning, match=f"{failing} failed on min00: {message}"):
        results, errors = calc._evaluate(
            model((failing,)), [_stationary_point()], "toy points"
        )
    (atoms,) = results
    energy, forces = atoms.info["mlip_energy_ev"], atoms.arrays["mlip_forces"]
    assert np.isnan(energy) == (failing == "energy")
    assert np.isnan(forces).all() == (failing == "forces")
    if failing == "forces":
        assert energy == pytest.approx(LJ5_MINIMUM_ENERGY, abs=1e-4)
    assert errors == 1


def test_single_points_the_model_raised_on_fail_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    The points are written, then the run fails.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    _use_toy(monkeypatch.setattr, tmp_path, None)
    monkeypatch.setattr(calc, "_stationary_points", lambda *_: [_stationary_point()])
    model = _ModelOf(_Raising(failing=("forces",)))

    with (
        pytest.warns(UserWarning, match="forces failed on min00"),
        pytest.raises(RuntimeError, match="raised on 1 of 1 stationary points"),
    ):
        calc.test_stationary_points(("toy", model))

    (record,) = read(tmp_path / "toy" / "toy_stationary_points.extxyz", index=":")
    assert np.isfinite(record.info["mlip_energy_ev"])


@pytest.mark.parametrize(
    ("how", "failure"), [("raises", "RuntimeError"), ("infinite", "ValueError")]
)
def test_hessians_the_model_raised_on_fail_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, how: str, failure: str
) -> None:
    """
    The Hessian records are written, the failure on them, then the run fails.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    how
        Whether the model's forces raise or are infinite.
    failure
        The failure recorded.
    """
    _use_toy(monkeypatch.setattr, tmp_path, None)
    monkeypatch.setattr(calc, "_stationary_points", lambda *_: [_stationary_point()])
    monkeypatch.setattr(calc, "_hessian_dir", lambda: tmp_path)
    monkeypatch.setattr(calc, "_reference_hessian", lambda *_: np.eye(15))

    model, message = BROKEN[how]
    with (
        pytest.warns(UserWarning, match=f"hessians: failed on min00: {message}"),
        pytest.raises(RuntimeError, match="raised on 1 of 1 Hessians"),
    ):
        calc.test_hessians(("toy", _ModelOf(model())))

    (record,) = read(tmp_path / "toy" / "toy_hessians.extxyz", index=":")
    assert record.info["failure"] == failure


def test_an_archive_that_differs_from_the_release_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    A downloaded archive must be byte for byte the one the benchmark was built on.

    A release's assets can be replaced under the same tag. One that differs is
    removed, with what it unpacked, so that the next run downloads it again.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory, standing in for ml-peg's download cache.
    """
    content = b"the release"
    archive, stamp, unpacked = (
        tmp_path / "data.zip",
        tmp_path / "data.zip.extracted",
        tmp_path / "data",
    )
    monkeypatch.setattr(calc, "download_github_data", lambda **_: tmp_path)

    def downloaded(data: bytes) -> None:
        """Leave the archive, its stamp and what it unpacked, as ml-peg does."""
        archive.write_bytes(data)
        stamp.write_text("unpacked")
        unpacked.mkdir(exist_ok=True)
        (unpacked / "min.data").write_text("0.0")

    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(calc, "ARCHIVE_SHA256", {"data": digest})
    downloaded(content)
    assert calc._download("data") == unpacked

    downloaded(b"not the release")
    with pytest.raises(RuntimeError, match="SHA-256"):
        calc._download("data")
    assert not archive.exists()
    assert not stamp.exists()
    assert not unpacked.exists()


def test_the_mock_model_runs_the_saddles_without_error(tmp_path: Path) -> None:
    """
    ml-peg's mock model, zero everywhere, finds no saddle, and raises nowhere.

    Its runs must complete, or the analysis, which takes its reference from the
    mock's outputs, never runs. In a fresh process, as it runs real Sella.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    calc._run_in_fresh_process(_reconverge_with_the_mock, str(tmp_path))
    assert "sella" not in sys.modules


def _reconverge_with_the_mock(out: str) -> None:
    """
    Reconverge the pentamer saddle under the mock model into ``out``, and check it.

    Parameters
    ----------
    out
        Folder for the outputs.
    """
    network = _toy_network([LJ5_MINIMUM], (LJ5_SADDLE,))
    _use_toy(setattr, Path(out), network)
    calc._reconverge_transition_states("mock", _ModelOf(MockCalculator()), Path(out))

    folder = Path(out) / "mock"
    (record,) = read(folder / "toy_reconverged_saddles.extxyz", index=":")
    info = record.info
    assert (info["converged"], info["failure"], info["error"]) == (
        False,
        "not_first_order",
        "none",
    )
    for name in ("saddle_endpoints", "failed_saddle_searches"):
        assert (folder / f"toy_{name}.extxyz").exists()


def test_the_mock_model_runs_the_points_and_hessians_without_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    The mock model evaluates every point and Hessian, zero as they are.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    _use_toy(monkeypatch.setattr, tmp_path, None)
    monkeypatch.setattr(calc, "_stationary_points", lambda *_: [_stationary_point()])
    monkeypatch.setattr(calc, "_hessian_dir", lambda: tmp_path)
    monkeypatch.setattr(calc, "_reference_hessian", lambda *_: np.eye(15))
    mock = ("mock", _ModelOf(MockCalculator()))

    calc.test_stationary_points(mock)
    calc.test_hessians(mock)

    (point,) = read(tmp_path / "mock" / "toy_stationary_points.extxyz", index=":")
    assert point.info["mlip_energy_ev"] == 0.0
    (record,) = read(tmp_path / "mock" / "toy_hessians.extxyz", index=":")
    assert record.info["failure"] == "none"
