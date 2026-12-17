"""Small deterministic dataset served through the production app and callbacks.

Run in a separate process so Dash's callback registry and imported benchmark
modules cannot leak between this fixture and the real-data browser tests.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

from dash import Dash
from werkzeug.serving import make_server

from ml_peg.app import APP_ROOT, build_app
from ml_peg.app.base_app import BaseApp
from ml_peg.app.utils import build_components, weight_presets
from ml_peg.app.utils.filtering import subset_values, values_from_json, write_values
from ml_peg.app.utils.head_scripts import inject_head_scripts

# "mace-omat-0" is absent from B2 entirely, so an element filter that empties
# B2 leaves its column holding nothing for any model.
MODELS = ["mace-mp-0a", "mace-mp-0b3", "mace-mpa-0", "mace-omat-0"]

# "mace-omol" failed both oxygen systems, so it has no MAE until they are filtered
PARTIAL_MODELS = [*MODELS, "mace-omol"]

# Absolute errors giving MAEs of 4, 6, 5, 6; dropping oxygen leaves 2, 4, 0, 6,
# and dropping hydrogen leaves them unchanged.
PARTIAL_SYSTEMS = ["s1", "s2", "s3", "s4"]
PARTIAL_ELEMENTS = [["H"], ["H", "O"], ["C"], ["C", "O"]]
PARTIAL_VALUES = {
    "ref": [0.0, 0.0, 0.0, 0.0],
    "mace-mp-0a": [2.0, 6.0, 2.0, 6.0],
    "mace-mp-0b3": [4.0, 8.0, 4.0, 8.0],
    "mace-mpa-0": [0.0, 10.0, 0.0, 10.0],
    "mace-omat-0": [6.0, 6.0, 6.0, 6.0],
    "mace-omol": [1.0, float("nan"), 1.0, float("nan")],
}


class SyntheticBenchmark(BaseApp):
    """Use the normal table, controls, filters, and stores without model runs."""

    def register_callbacks(self):
        """Scoring callbacks are registered by the production layout builder."""


def partial_metrics(values: dict[str, list[float]]) -> dict[str, dict]:
    """
    Get the mean absolute error of each model, as an analysis module would.

    Parameters
    ----------
    values
        Values for each system, keyed by model name, plus a "ref" entry.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    refs = values["ref"]
    return {
        "MAE": {
            model: (
                sum(abs(pred - ref) for pred, ref in zip(preds, refs, strict=True))
                / len(refs)
                if refs
                else None
            )
            for model, preds in values.items()
            if model != "ref"
        }
    }


class PartialBenchmark(SyntheticBenchmark):
    """Recompute metrics over the systems a filter keeps, as real apps do."""

    values_path: Path

    def recompute_metrics(self, keep: list[bool]) -> dict[str, dict] | None:
        """
        Recompute metrics over the systems a filter keeps.

        Parameters
        ----------
        keep
            Whether to keep each system.

        Returns
        -------
        dict[str, dict] | None
            Metric values keyed by metric name then model name.
        """
        _labels, values = values_from_json(self.values_path)
        return partial_metrics(subset_values(values, keep))


def _new_app(root: Path) -> tuple[Dash, Path]:
    """
    Build an empty Dash app over the production assets.

    Parameters
    ----------
    root
        Directory in which to create the fixture assets.

    Returns
    -------
    tuple[Dash, Path]
        App awaiting its benchmarks, and the assets directory.
    """
    assets = root / "assets"
    shutil.copytree(APP_ROOT / "data" / "ui", assets / "ui")
    app = Dash(
        __name__,
        assets_folder=str(assets),
        title="ML-PEG",
        suppress_callback_exceptions=True,
    )
    inject_head_scripts(app)
    build_app.MODELS = MODELS
    build_components.MODELS = MODELS
    return app, assets


def build_partial_app(root: Path) -> Dash:
    """
    Build an app holding one benchmark that supports partial filtering.

    Served separately from the benchmarks above, as any scored benchmark added
    alongside them would change the overall score they assert.

    Parameters
    ----------
    root
        Directory in which to create the fixture assets.

    Returns
    -------
    Dash
        App using the production layout, stores and callbacks.
    """
    app, assets = _new_app(root)
    build_app.MODELS = PARTIAL_MODELS
    build_components.MODELS = PARTIAL_MODELS

    folder = assets / "Gamma" / "B4"
    folder.mkdir(parents=True)
    metrics = partial_metrics(PARTIAL_VALUES)["MAE"]
    (folder / "table.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "MLIP": model,
                        "id": model,
                        "MAE": metrics[model],
                        "Score": 1 - metrics[model] / 10,
                    }
                    for model in PARTIAL_MODELS
                ],
                "columns": [
                    {"id": key, "name": key} for key in ("MLIP", "Score", "MAE")
                ],
                "tooltip_header": {key: key for key in ("MLIP", "Score", "MAE")},
                "thresholds": {"MAE": {"good": 0, "bad": 10, "unit": "eV"}},
                "weights": {"MAE": 1},
            }
        )
    )
    (folder / "info.json").write_text(json.dumps({"elements": PARTIAL_ELEMENTS}))
    write_values(folder / "values.json", PARTIAL_SYSTEMS, PARTIAL_VALUES)

    benchmark = PartialBenchmark(
        name="B4",
        description="Synthetic partial filtering fixture",
        table_path=folder / "table.json",
        extra_components=[],
        info_path=folder / "info.json",
        test_suite_ids=["mlip_audit"],
        include_ml_peg=False,
    )
    benchmark.values_path = folder / "values.json"

    build_app.get_all_tests = lambda **kwargs: (
        {"B4": benchmark},
        {"Gamma": {"B4": benchmark.layout}},
        {"Gamma": {"B4": benchmark.table}},
        {"Gamma": {"B4": ["mlip_audit"]}},
        {"Gamma": {"B4": "B4"}},
    )
    build_app.build_full_app(app)
    return app


def build_synthetic_app(root: Path) -> Dash:
    """
    Build the deterministic app for development or multi-worker WSGI tests.

    Parameters
    ----------
    root
        Directory in which to create the fixture assets.

    Returns
    -------
    Dash
        App using the production layout, stores and callbacks.
    """
    app, assets = _new_app(root)

    # Explicit baseline scores are hand calculated, not produced by the scorer.
    specs = [
        (
            "Alpha",
            "B1",
            ["mace-polar-1", "mace-multihead"],
            ["H"],
            [(2, 8, 0.5), (6, 4, 0.5), (2, None, 0.8), (2, 8, 0.5)],
        ),
        (
            "Alpha",
            "B2",
            ["mace-multihead"],
            ["O"],
            [(7, 7, 0.3), (5, 5, 0.5), ("NaN", 7, "NaN"), (None, None, None)],
        ),
        (
            "Beta",
            "B3",
            ["mlip_audit"],
            ["C"],
            [(1, 1, 0.9), (3, 3, 0.7), (1, 1, 0.9), (1, 1, 0.9)],
        ),
    ]
    apps, layouts, tables, test_suites, names = {}, {}, {}, {}, {}
    for category, name, tags, elements, values in specs:
        folder = assets / category / name
        folder.mkdir(parents=True)
        payload = {
            "data": [
                {"MLIP": model, "id": model, "M1": x, "M2": y, "Score": score}
                for model, (x, y, score) in zip(MODELS, values, strict=True)
            ],
            "columns": [
                {"id": key, "name": key} for key in ("MLIP", "Score", "M1", "M2")
            ],
            "tooltip_header": {key: key for key in ("MLIP", "Score", "M1", "M2")},
            "thresholds": {
                key: {"good": 0, "bad": 10, "unit": "eV"} for key in ("M1", "M2")
            },
            "weights": {"M1": 1, "M2": 1},
            "metric_levels_of_theory": {
                "B1": {
                    "M1": {"level_of_theory": "PBE", "dispersion_method": "D3"},
                    "M2": "r2SCAN-3c",
                },
                "B2": {"M1": "PBE+U", "M2": "PBEsol"},
                "B3": {"M1": "r2SCAN", "M2": None},
            }[name],
        }
        (folder / "table.json").write_text(json.dumps(payload))
        (folder / "info.json").write_text(json.dumps({"elements": elements}))
        benchmark = SyntheticBenchmark(
            name=name,
            description="Synthetic scoring fixture",
            table_path=folder / "table.json",
            extra_components=[],
            info_path=folder / "info.json",
            test_suite_ids=tags,
            include_ml_peg=False,
        )
        apps[name] = benchmark
        layouts.setdefault(category, {})[name] = benchmark.layout
        tables.setdefault(category, {})[name] = benchmark.table
        test_suites.setdefault(category, {})[name] = tags
        names.setdefault(category, {})[name] = name

    build_app.get_all_tests = lambda **kwargs: (
        apps,
        layouts,
        tables,
        test_suites,
        names,
    )
    weight_presets.WEIGHT_PRESETS["Test Beta"] = ["Beta"]
    build_app.build_full_app(app)
    return app


def serve(root: Path, partial: bool = False) -> None:
    """
    Serve the fixed fixture and publish its ephemeral port.

    Parameters
    ----------
    root
        Directory for fixture assets and the server URL file.
    partial
        Whether to serve the partial filtering benchmark instead. Default is False.
    """
    app = build_partial_app(root) if partial else build_synthetic_app(root)
    server = make_server("127.0.0.1", 0, app.server, threaded=True)
    url_tmp = root / "url.tmp"
    url_tmp.write_text(f"http://127.0.0.1:{server.server_port}")
    url_tmp.replace(root / "url")
    server.serve_forever()


if __name__ == "__main__":
    paths = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    serve(Path(paths[-1]), partial="--partial" in sys.argv)
