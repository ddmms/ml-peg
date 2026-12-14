"""Utility functions shared by thermodynamic property calculation methods."""

from __future__ import annotations

from pathlib import Path

from ml_peg.calcs.utils.utils import BENCHMARK_DATA_DIR, download_s3_data


def get_config_path() -> Path:
    """
    Get the path to the shared thermodynamic property configurations.

    This is currently used by multiple tests.

    Returns
    -------
    Path
        Path to the directory containing the initial configurations.
    """
    extracted_path = BENCHMARK_DATA_DIR / "thermodynamic_properties"

    if extracted_path.exists():
        return extracted_path

    return (
        download_s3_data(
            filename="thermodynamic_properties.zip",
            key=(
                "inputs/molecular_dynamics/"
                "thermodynamic_properties/"
                "thermodynamic_properties.zip"
            ),
        )
        / "thermodynamic_properties"
    )


def get_available_cas() -> list[str]:
    """
    Return CAS numbers available in the thermodynamic-properties configs.

    Returns
    -------
    list
        List of all CAS numbers available.
    """
    data_path = get_config_path()

    return sorted(
        path.name.removesuffix("-liq.xyz")
        for path in (data_path / "equilibrated_structures_xyz").glob("*-liq.xyz")
    )
