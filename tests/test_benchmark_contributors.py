"""Tests for the combined benchmark credits in the documentation."""

from __future__ import annotations

from pathlib import Path
import sys

from ml_peg.utils.citations import Contributor

sys.path.append(str(Path(__file__).parents[1] / "docs" / "source" / "_ext"))

from benchmark_contributors import collect_contributors  # noqa: E402


def test_contributors_across_benchmarks(tmp_path: Path) -> None:
    """Combine both roles by account or name, excluding publication authors."""
    first = tmp_path / "first.yml"
    first.write_text(
        """implementers:
  - name: Alex Smith
    github: ASmith
contributors:
  - name: Zoe Allen
citations:
  - key: paper
    title: A paper
    authors: [Another Author]
    role: reference_data
"""
    )
    second = tmp_path / "second.yml"
    second.write_text(
        """contributors:
  - name: Alexandra Smith
    github: asmith
  - name: Zoe Allen
implementers:
  - name: Erin Brown
"""
    )

    expected = [
        Contributor("Zoe Allen"),
        Contributor("Erin Brown"),
        Contributor("Alexandra Smith", github="asmith"),
    ]
    assert collect_contributors([first, second]) == expected
    assert collect_contributors([second, first]) == expected
