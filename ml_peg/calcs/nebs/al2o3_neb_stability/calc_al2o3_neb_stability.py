"""Run model-driven dopant-hop NEB stability checks in alpha-Al2O3."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase.io import write
from janus_core.calculations.neb import NEB
import numpy as np
import pytest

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
NEB_STEPS = 10  # short stability probe: enough to expose blow-ups, not full convergence
N_IMAGES = 5

HOPS = enumerate_hops()


@pytest.mark.test_suite("mace-mp")
@pytest.mark.slow
@pytest.mark.parametrize("hop", HOPS, ids=lambda h: hop_label(*h))
@pytest.mark.parametrize("mlip", MODELS.items())
def test_al2o3_neb_stability(mlip: tuple[str, Any], hop: tuple[str, int, int]) -> None:
    """
    Run a short model-driven NEB for one dopant hop in alpha-Al2O3.

    Writes ``<label>-neb-results.dat`` and ``<label>-neb-band.extxyz``; the barrier
    is NaN if the run fails.

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    hop
        ``(dopant, site, neighbour)`` triple.
    """
    model_name, model = mlip
    label = hop_label(*hop)
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    start, end = hop_endpoints(*hop)
    try:
        start.calc = model.get_calculator(precision="high")
        end.calc = start.calc
        neb = NEB(
            init_struct=start,
            final_struct=end,
            n_images=N_IMAGES,
            interpolator="ase",  # index-aligned; preserves charge/spin on copies
            minimize=True,
            minimize_kwargs={"filter_class": None, "steps": RELAX_STEPS},
            write_band=True,
            file_prefix=out_dir / label,
            steps=NEB_STEPS,
        )
        neb.run()
    except Exception as exc:
        warn(f"Error running NEB {label} for {model_name}: {exc}", stacklevel=2)
        write(out_dir / f"{label}-neb-band.extxyz", [start, end])
        with open(out_dir / f"{label}-neb-results.dat", "w", encoding="utf8") as out:
            print("#Barrier [eV] | delta E [eV] | Max force [eV/Å] ", file=out)
            print(np.nan, np.nan, np.nan, file=out)
