"""Unit tests for the saddle search the Landscape17 benchmarks share."""

from __future__ import annotations

from collections.abc import Iterator
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import warnings

from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import read
import numpy as np
import pytest

from ml_peg.analysis.landscapes.stationary_points.hessian_metrics import (
    REACTION_MODE,
    internal_basis,
)
from ml_peg.calcs.landscapes.stationary_points import calc_stationary_points as calc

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

    Checked from a fresh interpreter, as this session's own searches import
    Sella. JAX's compilation cache goes to a temporary folder rather than the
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
    """Sella walks back to the saddle, and the descents reach both bipyramids."""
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


def test_sella_itself_is_stopped_by_the_hessian_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Real Sella, refused its first Hessian, stops the search as "hessians".

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(calc, "MAX_HESSIANS", 0)
    rng = np.random.default_rng(0)
    start = LJ5_SADDLE + rng.normal(scale=0.02, size=LJ5_SADDLE.shape)
    search = _search(_potential())

    assert search.run(_coords(start)) == FAILED
    assert (search.failure, search.n_hessians, search.n_steps) == ("hessians", 0, 0)
    np.testing.assert_allclose(search.end, start.flatten())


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


def _reconverge(
    monkeypatch: pytest.MonkeyPatch,
    out: Path,
    saddle: np.ndarray,
    minimum: np.ndarray,
) -> Path:
    """
    Run the benchmark's saddle reconvergence on the pentamer, into ``out``.

    Its reference is one minimum and one saddle joining it to itself, as two
    copies of the bipyramid are one minimum. Returns the model's output folder.
    """
    network = calc.KineticTransitionNetwork()
    network.add_minimum(minimum.flatten(), LJ5_MINIMUM_ENERGY)
    network.add_ts(saddle.flatten(), LJ5_SADDLE_ENERGY, 0, 0)
    toy = calc._Molecule(key="toy", directory="toy", xyz="toy.xyz")
    monkeypatch.setattr(calc, "MOLECULES", (toy,))
    monkeypatch.setattr(calc, "OUT_PATH", out)
    monkeypatch.setattr(calc, "_network", lambda data_dir, molecule: (SYMBOLS, network))
    calc._reconverge_transition_states("toy", _Model(), out)
    return out / "toy"


def test_the_benchmark_reconverges_a_saddle_with_its_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    The benchmark builds the search with its settings and records the result.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path
        Pytest temporary directory.
    """
    built = []

    class _Recorded(calc._SellaSaddleSearch):
        """The search, recording the settings it is built with."""

        def __init__(self, potential: calc.Potential, **settings) -> None:
            built.append(settings)
            super().__init__(potential, **settings)

    monkeypatch.setattr(calc, "_SellaSaddleSearch", _Recorded)
    # An earlier run's failures, which this run must not leave behind.
    stale = tmp_path / "toy" / "toy_failed_saddle_searches.extxyz"
    stale.parent.mkdir()
    stale.write_text("stale")

    out = _reconverge(monkeypatch, tmp_path, LJ5_SADDLE, LJ5_MINIMUM)

    assert built == [
        {
            "ts_conv_crit": calc.TS_CONV_CRIT,
            "ts_steps": calc.TS_STEPS,
            "pushoff": calc.PUSHOFF,
            "steepest_descent_conv_crit": calc.STEEPEST_DESCENT_CONV_CRIT,
        }
    ]
    (record,) = read(out / "toy_reconverged_saddles.extxyz", index=":")
    info = record.info
    assert (info["converged"], info["failure"], info["hit_budget"]) == (
        True,
        "none",
        False,
    )
    assert info["lowest_curvatures"][0] < -REACTION_MODE
    assert info["drift"] < 0.01
    # extxyz reads the "0,0" written back as numbers.
    np.testing.assert_array_equal(info["model_connects"], [0, 0])
    assert info["connectivity_preserved"]
    assert not (out / "toy_failed_saddle_searches.extxyz").exists()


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

    out = _reconverge(monkeypatch, tmp_path, LJ5_SADDLE, LJ5_MINIMUM)

    (record,) = read(out / "toy_reconverged_saddles.extxyz", index=":")
    info = record.info
    assert (info["converged"], info["failure"], info["steps"]) == (False, "steps", 3)
    assert (info["hit_budget"], info["hessians"]) == (True, 3)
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
