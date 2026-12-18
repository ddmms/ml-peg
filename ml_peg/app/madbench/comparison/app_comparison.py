"""Run the MADBench reference comparison app."""

from __future__ import annotations

from ml_peg.app.madbench.tables import ComparisonApp


def get_app() -> ComparisonApp:
    """
    Get the MADBench reference comparison app.

    Returns
    -------
    ComparisonApp
        Benchmark layout and callback registration.
    """
    return ComparisonApp(
        name="Compare DFT references",
        description="Compare the six DFT references with each other and with models.",
    )
