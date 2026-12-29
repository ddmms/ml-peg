"""Test the binary mixtures analysis calculations."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock
import warnings
import zipfile

from ase import Atoms
from botocore.exceptions import EndpointConnectionError
import numpy as np
import pandas as pd
import pytest

from ml_peg.analysis.molecular_dynamics.binary_mixtures.mixing import (
    box_result,
    combine,
    component_a_molecules,
    drift_test,
    find_bonds,
    find_molecules,
    frame_checks,
    holm,
    like_fraction,
    missing_box_result,
    mix_product,
    mixing_matrix,
    molecule_centres,
    read_log,
    read_production,
    require_all,
    same_molecules,
    used_columns,
)
from ml_peg.analysis.utils.timeseries import (
    MetricEstimate,
    TimeSeriesEstimate,
    bootstrap_metric,
)
from ml_peg.analysis.utils.utils import calc_table_scores
from ml_peg.calcs.utils import utils as calc_utils


def ar1(n_samples: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    """
    Generate an AR(1) series with unit noise.

    Parameters
    ----------
    n_samples
        Number of samples.
    phi
        Autoregressive coefficient.
    rng
        Random generator.

    Returns
    -------
    np.ndarray
        Time series.
    """
    noise = rng.standard_normal(n_samples)
    series = np.zeros(n_samples)
    for i in range(1, n_samples):
        series[i] = phi * series[i - 1] + noise[i]
    return series


@pytest.fixture
def toy_tables() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Make a one-system set with two compositions.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, list[str]]
        ``systems.csv``, ``boxes.csv`` and the box order.
    """
    systems = pd.DataFrame(
        {
            "system_id": ["a_b", "a_b"],
            "a": ["A", "A"],
            "b": ["B", "B"],
            "x_box": [0.25, 0.5],
        }
    )
    boxes = pd.DataFrame(
        {
            "box_id": ["a_b_x250", "a_b_x500", "pure_a", "pure_b"],
            "kind": ["mixture", "mixture", "pure", "pure"],
            "smiles": ["A;B", "A;B", "A", "B"],
            "temperature": [298.15] * 4,
            "counts": ["6;19", "10;10", "20", "20"],
            "x": [0.24, 0.5, 1.0, 0.0],
        }
    )
    return systems, boxes, ["pure_b", "a_b_x500", "pure_a", "a_b_x250"]


def test_mixing_matrix(toy_tables):
    """ΔHmix from the matrix equals h_mix - x h_a - (1 - x) h_b."""
    systems, boxes, order = toy_tables
    matrix = mixing_matrix(systems, boxes, order)
    h = {"pure_b": -10.0, "a_b_x500": -12.0, "pure_a": -15.0, "a_b_x250": -11.5}
    values = matrix @ np.array([h[b] for b in order])
    # The exact box composition from the counts (6/25 = 0.24), not the nominal
    # x_box, is used
    expected_250 = -11.5 - 0.24 * -15.0 - 0.76 * -10.0
    expected_500 = -12.0 - 0.5 * -15.0 - 0.5 * -10.0
    np.testing.assert_allclose(values, [expected_250, expected_500])


def test_used_columns(toy_tables):
    """Only boxes used by some point are kept, with their columns unchanged."""
    systems, boxes, order = toy_tables
    # Only the x = 0.5 point, so the x = 0.25 box is unused
    matrix = mixing_matrix(systems, boxes, order)[[1]]
    sub, used = used_columns(matrix, order)
    assert used == ["pure_b", "a_b_x500", "pure_a"]
    np.testing.assert_array_equal(sub, [[-0.5, 1.0, -0.5]])
    # A NaN in the unused box no longer reaches the result
    values = np.array([-10.0, -12.0, -15.0, np.nan])
    keep = [order.index(b) for b in used]
    np.testing.assert_allclose(mix_product(sub, values[keep]), [0.5])


def test_mixing_matrix_rejects_counts_not_matching_x(toy_tables):
    """Counts in the wrong order (x = 0.76, labelled 0.24) raise an error."""
    systems, boxes, order = toy_tables
    boxes.loc[boxes.box_id == "a_b_x250", "counts"] = "19;6"
    with pytest.raises(ValueError, match="a_b_x250"):
        mixing_matrix(systems, boxes, order)


def test_combine():
    """Standard errors of a linear combination add in quadrature."""
    estimates = [
        TimeSeriesEstimate(mean=1.0, sem=0.3, n_eff=200, ci_95=0.6),
        TimeSeriesEstimate(mean=2.0, sem=0.4, n_eff=100, ci_95=0.8),
        TimeSeriesEstimate(mean=5.0, sem=9.0, n_eff=10, ci_95=18.0),
    ]
    combined = combine([1.0, -0.5, 0.0], estimates)
    assert combined.mean == pytest.approx(1.0 - 0.5 * 2.0)
    assert combined.sem == pytest.approx(np.sqrt((1.0 * 0.3) ** 2 + (0.5 * 0.4) ** 2))
    assert combined.ci_95 == pytest.approx(1.96 * combined.sem)
    # The zero-weight term does not count
    assert combined.n_eff == 100


def test_missing_box_propagates_nan():
    """A missing box makes only the points and metrics that use it NaN."""
    missing = missing_box_result()
    assert missing.missing
    assert all(np.isnan(e.mean) for e in missing.estimates.values())
    good = TimeSeriesEstimate(mean=1.0, sem=0.1, n_eff=500.0, ci_95=0.196)
    estimates = [good, missing.estimates["h"], good]
    assert np.isnan(combine([1.0, -0.5, 0.0], estimates).mean)
    assert combine([1.0, 0.0, -1.0], estimates).mean == 0.0
    # A zero weight on the NaN box leaves the point finite, unlike mix @ values
    mix = np.array([[1.0, 0.0, -1.0], [1.0, -0.5, 0.0]])
    values = np.array([2.0, np.nan, 3.0])
    np.testing.assert_array_equal(mix_product(mix, values), [-1.0, np.nan])
    np.testing.assert_allclose(
        mix_product(mix, np.array([2.0, 4.0, 3.0])), mix @ np.array([2.0, 4.0, 3.0])
    )
    # A NaN estimate gives a NaN metric with a note explaining why
    metric = bootstrap_metric(
        lambda ref, pred: float(np.mean(np.abs(pred - ref))),
        np.zeros(3),
        estimates,
    )
    assert metric is not None
    assert np.isnan(metric.value)


def test_require_all_blanks_partial_models():
    """A model missing one scored metric gets no score, alone or beside others."""
    hmix = {"partial": MetricEstimate(np.nan), "full": MetricEstimate(0.4)}
    vex = {"partial": MetricEstimate(0.9), "full": MetricEstimate(0.6)}
    new_hmix, new_vex = require_all(hmix, vex)

    assert np.isnan(new_hmix["partial"].value)
    assert np.isnan(new_vex["partial"].value)
    assert new_vex["partial"].note
    assert (new_hmix["full"], new_vex["full"]) == (hmix["full"], vex["full"])
    assert vex["partial"].value == 0.9  # the input is not changed

    def scores(*models: str) -> list:
        """
        Score a table of the given models.

        Parameters
        ----------
        *models
            Models to include.

        Returns
        -------
        list
            Score of each model.
        """
        rows = [
            {"MLIP": m, "hmix": new_hmix[m].value, "vex": new_vex[m].value}
            for m in models
        ]
        return [row["Score"] for row in calc_table_scores(rows)]

    assert scores("partial") == [None]
    assert scores("partial", "full") == ["NaN", pytest.approx(0.5)]


def test_s3_run_dir_repairs_interrupted_extraction(tmp_path: Path, monkeypatch):
    """Runs left half extracted are restored from the cached zip, without S3."""
    # Imported here as it loads the input data, and skips if that is unavailable
    from ml_peg.analysis.molecular_dynamics.binary_mixtures import (
        analyse_binary_mixtures as analysis,
    )

    model = "interrupted-extraction-test"
    runs_cache = tmp_path / analysis.BENCHMARK / "outputs"
    run_dir = runs_cache / model
    run_dir.mkdir(parents=True)
    # The cached zip is complete
    contents = {"box_a.csv": "step\n0\n100\n", "box_b.csv": "step\n0\n"}
    with zipfile.ZipFile(runs_cache / f"{model}.zip", "w") as archive:
        for name, text in contents.items():
            archive.writestr(f"{model}/{name}", text)
    # Interrupted extraction: box_a is cut short, box_b was never written, and there
    # is no .zip.extracted marker, which is only written once extraction finishes
    (run_dir / "box_a.csv").write_text("step\n0")

    def no_s3(*args, **kwargs):
        """
        Fail if S3 is contacted.

        Parameters
        ----------
        *args
            Ignored.
        **kwargs
            Ignored.
        """
        raise AssertionError("S3 was contacted despite the cached zip")

    # Use the temporary cache, and block S3 so only the cached zip can be used
    monkeypatch.setattr(analysis, "RUNS_CACHE", runs_cache)
    monkeypatch.setattr(analysis, "exists", no_s3)
    monkeypatch.setattr(calc_utils, "BENCHMARK_DATA_DIR", tmp_path)
    monkeypatch.setattr(calc_utils, "download", no_s3)

    # The missing marker triggers a new extraction, restoring both files in full
    assert analysis.s3_run_dir(model) == run_dir
    assert {f.name: f.read_text() for f in run_dir.iterdir()} == contents


@pytest.mark.parametrize(
    ("error", "skipped"),
    [
        (FileNotFoundError(), True),
        (EndpointConnectionError(endpoint_url="s3"), False),
    ],
    ids=["no-runs", "s3-down"],
)
def test_load_box_results_skips_models_without_runs(monkeypatch, error, skipped):
    """A model with no runs is skipped, but not one whose runs cannot be checked."""
    # Imported here as it loads the input data, and skips if that is unavailable
    from ml_peg.analysis.molecular_dynamics.binary_mixtures import (
        analyse_binary_mixtures as analysis,
    )

    monkeypatch.setattr(analysis, "model_box_result", Mock(side_effect=error))
    with pytest.warns(UserWarning, match="model"):
        results = analysis.load_box_results(["model"])
    assert ("model" not in results) == skipped


def test_box_level_bootstrap_includes_shared_pure_boxes(toy_tables):
    """Resampling boxes gives a wider CI than treating points as independent."""
    systems, boxes, order = toy_tables
    matrix = mixing_matrix(systems, boxes, order)
    sem = {"pure_b": 0.2, "a_b_x500": 0.01, "pure_a": 0.2, "a_b_x250": 0.01}
    boxes_est = [
        TimeSeriesEstimate(mean=0.0, sem=sem[b], n_eff=500, ci_95=1.96 * sem[b])
        for b in order
    ]
    ref = np.zeros(len(systems))

    def mean_error(reference, h):
        return float(np.mean(matrix @ h - reference))

    box_level = bootstrap_metric(mean_error, ref, boxes_est)
    points = [combine(row, boxes_est) for row in matrix]
    naive = bootstrap_metric(lambda r, p: float(np.mean(p - r)), ref, points)
    # 1.2 is a fairly loose threshold
    assert box_level.ci_high - box_level.ci_low > 1.2 * (naive.ci_high - naive.ci_low)


def test_maze_uses_fixed_sigma(toy_tables):
    """MAZE does not change when the model's own uncertainties change."""
    systems, boxes, order = toy_tables
    matrix = mixing_matrix(systems, boxes, order)
    sigma_ref = np.array([0.1, 0.2])
    ref = np.array([-0.5, -0.8])

    def maze(reference, h):
        return float(np.mean(np.abs(matrix @ h - reference) / sigma_ref))

    means = [-10.0, -12.0, -15.0, -11.5]
    values = [
        bootstrap_metric(
            maze,
            ref,
            [TimeSeriesEstimate(mean=m, sem=s, n_eff=100, ci_95=2 * s) for m in means],
        ).value
        for s in (0.01, 1.0)
    ]
    assert values[0] == values[1]


def test_drift_test():
    """A drifting series is flagged; a stationary AR(1) series is not."""
    rng = np.random.default_rng(0)
    t = np.arange(20_000) * 0.1
    stationary = ar1(len(t), 0.9, rng)
    assert drift_test(t, stationary) > 0.01
    assert drift_test(t, stationary + 0.01 * t) < 1e-4


def test_box_density_is_mass_over_mean_volume():
    """The box density is M/⟨V⟩, below the mean instantaneous density ⟨M/V⟩."""
    # A toy NPT log whose volume flips between 15900 and 16100 Å³, so ⟨V⟩ is
    # exactly 16000 Å³. 100 rows keeps n_eff above the low-sample warning
    n_rows = 100
    volume = np.where(np.arange(n_rows) % 2, 16100.0, 15900.0)
    # The mass is fixed, so ρ·V is the same at every step. Choose it so that
    # M/⟨V⟩ = 0.9 g/cm³ exactly; this needs no unit conversion
    density = 0.9 * 16000.0 / volume
    prod = pd.DataFrame(
        {
            "time_ps": np.arange(1, n_rows + 1) * 0.1,
            # Only needed by the enthalpy; any non-constant series will do
            "epot_eV": np.linspace(-40.0, -39.0, n_rows),
            "volume_A3": volume,
            "density_g_cm3": density,
        }
    )
    # The enthalpy ramp has few effective samples, which warns; that is not
    # what this test checks
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        estimate = box_result(prod, 120).estimates["density"]
    # The estimate is M/⟨V⟩, so it is 0.9 to rounding
    assert estimate.mean == pytest.approx(0.9, rel=1e-12)
    # The old estimator, ⟨M/V⟩, is 0.9 × (1 + 100²/16000²) ≈ 0.900035 here
    # (Jensen: 1/V is convex), so the estimate must be strictly below it
    assert estimate.mean < density.mean()


def test_holm():
    """Holm-adjusted p-values for a worked example, in the input order."""
    # Sorted: 0.005×4 = 0.02, 0.01×3 = 0.03, 0.03×2 = 0.06, 0.04×1 = 0.04 → 0.06
    # (the adjusted values can only increase with rank)
    np.testing.assert_allclose(
        holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]
    )


def test_holm_ignores_nan():
    """NaN p-values stay NaN and do not count towards the number of tests."""
    np.testing.assert_array_equal(holm([np.nan]), [np.nan])
    np.testing.assert_allclose(holm([0.001, np.nan]), [0.001, np.nan])
    # Two finite tests: 0.01×2 = 0.02, then 0.04×1 = 0.04
    np.testing.assert_allclose(holm([0.01, np.nan, 0.04]), [0.02, np.nan, 0.04])


def _log(time_ps: np.ndarray) -> pd.DataFrame:
    """
    Make a scalar log with the given times.

    Parameters
    ----------
    time_ps
        Logged times in ps.

    Returns
    -------
    pd.DataFrame
        Log with constant scalars.
    """
    return pd.DataFrame(
        {"step": np.arange(len(time_ps)), "time_ps": time_ps, "density_g_cm3": 1.0}
    )


def test_read_production(tmp_path: Path):
    """Finished runs are cut to production; unfinished or overlong runs fail."""
    full = tmp_path / "full.csv"
    _log(np.arange(0, 2200.01, 0.1)).to_csv(full, index=False)
    prod = read_production(full, 200.0, 2200.0)
    assert prod.time_ps.min() > 200.0
    assert len(prod) == 20_000
    with pytest.raises(ValueError, match="unfinished or too long"):
        read_production(full, 200.0, 2400.0)
    with pytest.raises(ValueError, match="unfinished or too long"):
        read_production(full, 200.0, 2000.0)
    # A longer run (like the Sage reference runs) can be cut to the protocol
    cut = read_production(full, 200.0, 2000.0, allow_longer=True)
    assert cut.time_ps.max() == pytest.approx(2000.0)
    assert len(cut) == 18_000
    # Logs may start at the first logging step instead of at 0
    late = tmp_path / "late.csv"
    _log(np.arange(0.1, 1200.01, 0.1)).to_csv(late, index=False)
    assert len(read_production(late, 200.0, 1200.0)) == 10_000
    with pytest.raises(FileNotFoundError):
        read_production(tmp_path / "missing.csv", 200.0, 2200.0)


def test_read_log_rejects_invalid_logs(tmp_path: Path):
    """Gaps, repeated or out-of-order times, and cut or non-numeric rows fail."""
    data = _log(np.arange(0.1, 1200.01, 0.1))
    t = data.time_ps
    gappy = {
        "production_gap": data[(t <= 500) | (t > 1000)],
        "equilibration_gap": data[(t <= 50) | (t > 100)],
        "missing_start": data[t > 500],
        "repeated": pd.concat([data.iloc[:5000], data.iloc[4999:]]),
        "out_of_order": data.iloc[[*range(5000), 5001, 5000, *range(5002, len(data))]],
    }
    for name, log in gappy.items():
        path = tmp_path / f"{name}.csv"
        log.to_csv(path, index=False)
        with pytest.raises(ValueError, match="gaps or repeated times"):
            read_log(path)

    corrupt = data.astype({"density_g_cm3": object})
    corrupt.loc[10, "density_g_cm3"] = "-"
    cut = tmp_path / "cut.csv"
    data.iloc[:-1].to_csv(cut, index=False)
    with cut.open("a") as handle:
        handle.write("11999,1200.0000,")  # killed while writing the last row
    invalid = {"corrupt": corrupt, "header_only": data.iloc[:0]}
    for name, log in invalid.items():
        log.to_csv(tmp_path / f"{name}.csv", index=False)
    for name in ("corrupt", "header_only", "cut"):
        with pytest.raises(ValueError, match="empty, cut off or has non-numeric"):
            read_log(tmp_path / f"{name}.csv")


@pytest.fixture
def mixture_box() -> Atoms:
    """
    Make a water and a hydrogen sulfide molecule, the water split by the boundary.

    Returns
    -------
    Atoms
        Periodic box with the mixture metadata (water is component a).
    """
    atoms = Atoms(
        "OH2SH2",
        positions=[
            [0.2, 5.0, 5.0],
            [9.6, 5.0, 5.4],  # bonded to the O at x = 0.2 through the boundary
            [0.5, 5.9, 5.0],
            [5.0, 5.0, 5.0],
            [5.96, 5.0, 5.0],
            [4.7, 5.9, 5.0],
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    atoms.info.update({"smiles_a": "O", "smiles_b": "S", "n_a": 1, "n_b": 1})
    return atoms


def test_find_molecules_and_reaction_flag(mixture_box):
    """Molecules are found across boundaries, and a moved proton is detected."""
    atoms = mixture_box
    labels = find_molecules(atoms)
    np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1, 1])

    moved = atoms.copy()
    moved.positions[4] = [1.1, 5.0, 5.0]  # H of the H2S onto the water
    assert not same_molecules(labels, find_molecules(moved))
    reacted, fraction = frame_checks([atoms, moved], atoms, mixture=True)
    assert reacted
    assert 0.0 <= fraction <= 1.0
    reacted, _ = frame_checks([atoms], atoms, mixture=False)
    assert not reacted


def test_reaction_flag_ring_opening():
    """A ring that loses one bond but stays one molecule is flagged."""
    ring = Atoms(
        "C3",
        positions=[[5.0, 5.0, 5.0], [6.5, 5.0, 5.0], [5.75, 6.3, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    np.testing.assert_array_equal(find_bonds(ring), [[0, 1], [0, 2], [1, 2]])
    opened = ring.copy()
    # C0-C1 becomes 1.99 Å, past the 1.82 Å cutoff; C1-C2 stays 1.35 Å
    opened.positions[1] = [6.9, 5.6, 5.0]
    np.testing.assert_array_equal(find_bonds(opened), [[0, 2], [1, 2]])
    # Still one molecule, so the molecule labels alone would miss it
    assert same_molecules(find_molecules(ring), find_molecules(opened))
    assert frame_checks([ring, opened], ring, mixture=False)[0]
    assert not frame_checks([ring, ring.copy()], ring, mixture=False)[0]


def test_molecule_centres_across_boundary(mixture_box):
    """A molecule split by the boundary gets the centre of mass of the whole one."""
    atoms = mixture_box
    whole = atoms.copy()
    whole.positions[1, 0] -= 10.0  # the H at x = 9.6, moved next to its O
    centres = molecule_centres(atoms, find_molecules(atoms))
    np.testing.assert_allclose(centres[0], whole[:3].get_center_of_mass())
    np.testing.assert_allclose(centres[1], atoms[3:].get_center_of_mass())


def test_component_a_molecules(mixture_box):
    """Components are found by formula, whatever their order in the box."""
    atoms = mixture_box
    np.testing.assert_array_equal(
        component_a_molecules(atoms, find_molecules(atoms)), [True, False]
    )
    swapped = atoms[[3, 4, 5, 0, 1, 2]]  # H2S first
    np.testing.assert_array_equal(
        component_a_molecules(swapped, find_molecules(swapped)), [False, True]
    )
    atoms.info["n_a"] = 2
    with pytest.raises(ValueError, match="expected"):
        component_a_molecules(atoms, find_molecules(atoms))
    atoms.info.update({"n_a": 1, "smiles_b": "N"})
    with pytest.raises(ValueError, match="neither"):
        component_a_molecules(atoms, find_molecules(atoms))


def lattice(spacing: float = 3.0, n: int = 8) -> tuple[Atoms, np.ndarray]:
    """
    Make a simple cubic lattice of single-atom molecules.

    With one molecule per site, the mean intermolecular spacing equals the
    lattice spacing, so the 1.5-spacing cutoff includes the 6 face and 12 edge
    neighbours (at 1 and √2 spacings) and excludes the corners (√3).

    Parameters
    ----------
    spacing
        Lattice spacing in Å.
    n
        Sites per edge.

    Returns
    -------
    tuple[Atoms, np.ndarray]
        Periodic box and the integer (i, j, k) index of each site.
    """
    index = np.indices((n, n, n)).reshape(3, -1).T
    atoms = Atoms(
        f"Ar{n**3}", positions=index * spacing, cell=[n * spacing] * 3, pbc=True
    )
    return atoms, index


def test_like_fraction_analytic_limits():
    """Like-neighbour fractions match hand counts on a cubic lattice."""
    atoms, index = lattice()
    labels = np.arange(len(atoms))
    # One component: every neighbour is alike
    assert like_fraction(atoms, labels, np.ones(len(atoms), bool)) == 1.0
    # Slabs of 4 layers each along x: interface sites have 5 of 18 neighbours
    # in the other slab (1 face, 4 edge), interior sites none, so the mean is
    # (13/18 + 1) / 2
    slabs = index[:, 0] < 4
    assert like_fraction(atoms, labels, slabs) == pytest.approx(31 / 36)
    # Checkerboard: the 6 face neighbours differ, the 12 edge neighbours match
    checkerboard = index.sum(axis=1) % 2 == 0
    assert like_fraction(atoms, labels, checkerboard) == pytest.approx(2 / 3)


def test_like_fraction_invariance():
    """Translating the box or reordering the molecules leaves the value unchanged."""
    atoms, index = lattice()
    labels = np.arange(len(atoms))
    slabs = index[:, 0] < 4
    expected = like_fraction(atoms, labels, slabs)
    rng = np.random.default_rng(0)

    shifted = atoms.copy()
    shifted.translate(rng.uniform(-50.0, 50.0, size=3))
    shifted.wrap()
    assert like_fraction(shifted, labels, slabs) == pytest.approx(expected)

    order = rng.permutation(len(atoms))
    assert like_fraction(atoms[order], labels, slabs[order]) == pytest.approx(expected)
