"""Run the MADBench errors by reference app."""

from __future__ import annotations

from ml_peg.app.madbench.tables import ErrorsApp


def get_app() -> ErrorsApp:
    """
    Get the MADBench errors by reference app.

    Returns
    -------
    ErrorsApp
        Benchmark layout and callback registration.
    """
    return ErrorsApp(
        name="Errors by reference",
        description="Compare model predictions with a selected DFT reference.",
    )
