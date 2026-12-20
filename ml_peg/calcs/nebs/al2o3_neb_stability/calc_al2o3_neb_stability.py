"""Run model-driven dopant-hop NEB stability checks in alpha-Al2O3."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
from warnings import warn

from ase.io import write
from janus_core.calculations.neb import NEB
import numpy as np
import pytest
from tqdm.auto import tqdm

from ml_peg.calcs.nebs.al2o3_neb_stability.hops import (
    enumerate_hops,
    hop_endpoints,
    hop_label,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

RELAX_STEPS = 10
RELAX_FMAX = 0.1  # eV/Å, endpoint geometry relaxation tolerance
NEB_STEPS = 10  # short stability probe: enough to expose blow-ups, not full convergence
NEB_FMAX = 0.1  # eV/Å, NEB convergence tolerance
N_IMAGES = 5
INTERPOLATOR_KWARGS: dict[str, Any] = {"method": "idpp"}
NEB_KWARGS: dict[str, Any] = {"method": "improvedtangent"}

HOPS = enumerate_hops()


@pytest.mark.test_suite("mace-mp")
@pytest.mark.slow
@pytest.mark.parametrize("mlip", MODELS.items())
def test_al2o3_neb_stability(mlip: tuple[str, Any]) -> None:
    """
    Run short model-driven NEBs over all dopant hops in alpha-Al2O3.

    For each hop, writes ``<label>-neb-results.dat``, ``<label>-neb-band.extxyz``,
    and ``<label>-status.json`` (including ``neb.converged``); barriers are NaN if
    a hop fails.

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    it = HOPS
    if sys.stderr.isatty():
        it = tqdm(HOPS, desc=f"{model_name} al2o3_neb_stability", unit="hop")

    for hop in it:
        label = hop_label(*hop)
        start, end = hop_endpoints(*hop)
        try:
            start.calc = calc
            end.calc = calc
            neb = NEB(
                init_struct=start,
                final_struct=end,
                n_images=N_IMAGES,
                neb_kwargs=NEB_KWARGS,
                interpolator="ase",  # index-aligned; preserves charge/spin on copies
                interpolator_kwargs=INTERPOLATOR_KWARGS,
                fmax=NEB_FMAX,
                minimize=True,
                minimize_kwargs={
                    "filter_class": None,
                    "fmax": RELAX_FMAX,
                    "steps": RELAX_STEPS,
                },
                write_band=True,
                file_prefix=out_dir / label,
                steps=NEB_STEPS,
            )
            neb.run()
            status = {
                "hop": label,
                "converged": bool(neb.converged),
                "error": None,
            }
        except Exception as exc:
            warn(f"Error running NEB {label} for {model_name}: {exc}", stacklevel=2)
            write(out_dir / f"{label}-neb-band.extxyz", [start, end])
            with open(
                out_dir / f"{label}-neb-results.dat", "w", encoding="utf8"
            ) as out:
                print("#Barrier [eV] | delta E [eV] | Max force [eV/Å] ", file=out)
                print(np.nan, np.nan, np.nan, file=out)
            status = {
                "hop": label,
                "converged": False,
                "error": str(exc),
            }

        with open(out_dir / f"{label}-status.json", "w", encoding="utf8") as f:
            json.dump(status, f, indent=2)
