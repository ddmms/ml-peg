"""Regression tests for CMRAds200 dispersion labelling (#1039)."""

from __future__ import annotations

import ast
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CALC_FILE = (
    REPO_ROOT / "ml_peg" / "calcs" / "surfaces" / "CMRAds200" / "calc_CMRAds200.py"
)
ANALYSE_FILE = (
    REPO_ROOT
    / "ml_peg"
    / "analysis"
    / "surfaces"
    / "CMRAds200"
    / "analyse_CMRAds200.py"
)
METRICS_FILE = (
    REPO_ROOT / "ml_peg" / "analysis" / "surfaces" / "CMRAds200" / "metrics.yml"
)


def test_cmrads200_uses_pure_pbe_without_dispersion_labels() -> None:
    """CMRAds200 uses PBE without D3 and must not apply dispersion model labels."""
    metrics_cfg = yaml.safe_load(METRICS_FILE.read_text(encoding="utf-8"))
    assert metrics_cfg["metrics"]["MAE"]["level_of_theory"] == "PBE"

    calc_source = CALC_FILE.read_text(encoding="utf-8")
    assert "add_d3_calculator" not in calc_source

    analyse_source = ANALYSE_FILE.read_text(encoding="utf-8")
    assert "build_dispersion_name_map" not in analyse_source

    tree = ast.parse(analyse_source)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "build_table"
        ):
            kw_names = {kw.arg for kw in node.keywords}
            assert "mlip_name_map" not in kw_names
