"""Tests for NCIA HB375x10 reference energy matching."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_peg.calcs.non_covalent_interactions.NCIA_HB375x10.calc_NCIA_HB375x10 import (
    CALC_VERSION,
    KCAL_TO_EV,
    get_ref_energies,
)


def _write_dataset(
    tmp_path: Path,
    xyz_stems: list[str],
    benchmark_lines: list[str],
) -> Path:
    """Create a minimal NCIA_HB375x10 dataset directory for testing."""
    geom_dir = tmp_path / "geometries"
    geom_dir.mkdir(parents=True)
    for stem in xyz_stems:
        (geom_dir / f"{stem}.xyz").write_text("1\n\nH 0 0 0\n")

    header = "# Benchmark CCSD(T)/CBS interaction energies, in kcal/mol"
    (tmp_path / "NCIA_HB375x10_benchmark.txt").write_text(
        "\n".join([header, *benchmark_lines]) + "\n"
    )
    return tmp_path


def test_get_ref_energies_distinguishes_system_ids(tmp_path: Path) -> None:
    """Different system IDs for the same molecule pair must not collide."""
    data_path = _write_dataset(
        tmp_path,
        xyz_stems=[
            "1.010_OH-O__aceticacid--methylcyanate_080",
            "3.008_OH-N__aceticacid--methylcyanate_080",
        ],
        benchmark_lines=[
            "1.010_aceticacid--methylcyanate_0.80\t-4.500",
            "3.008_aceticacid--methylcyanate_0.80\t-2.250",
        ],
    )

    ref_energies = get_ref_energies(data_path)

    assert len(ref_energies) == 2
    assert ref_energies["1.010_OH-O__aceticacid--methylcyanate_080"] == pytest.approx(
        -4.500 * KCAL_TO_EV
    )
    assert ref_energies["3.008_OH-N__aceticacid--methylcyanate_080"] == pytest.approx(
        -2.250 * KCAL_TO_EV
    )


def test_get_ref_energies_raises_on_missing_geometry(tmp_path: Path) -> None:
    """Missing geometry files must raise instead of reusing a previous label."""
    data_path = _write_dataset(
        tmp_path,
        xyz_stems=["1.001_OH-O__aceticacid--acetaldehyde_080"],
        benchmark_lines=[
            "1.001_aceticacid--acetaldehyde_0.80\t-4.591",
            "1.002_aceticacid--acetamide_0.80\t-7.000",
        ],
    )

    with pytest.raises(ValueError, match="1.002_aceticacid--acetamide_0.80"):
        get_ref_energies(data_path)


def test_get_ref_energies_raises_on_duplicate_entry(tmp_path: Path) -> None:
    """Duplicate benchmark entries for the same geometry must raise."""
    data_path = _write_dataset(
        tmp_path,
        xyz_stems=["1.001_OH-O__aceticacid--acetaldehyde_080"],
        benchmark_lines=[
            "1.001_aceticacid--acetaldehyde_0.80\t-4.591",
            "1.001_aceticacid--acetaldehyde_0.80\t-5.000",
        ],
    )

    with pytest.raises(ValueError, match="Duplicate benchmark entry"):
        get_ref_energies(data_path)


def test_calc_version_bumped() -> None:
    """CALC_VERSION reflects the reference-matching fix."""
    assert CALC_VERSION >= 2
