"""Define and get MLIPs for calculations and analysis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, get_args

D3Backend = Literal["torch-dftd", "nvalchemi"]
D3_BACKEND_ENV_VAR = "ML_PEG_D3_BACKEND"

SYMMETRIX_BACKENDS = ("symmetrix", "symmetrix-foundation")

# Pass calculation overrides to DVC subprocesses.
BACKEND_ENV_VAR = "ML_PEG_BACKEND"
MODELS_FILE_ENV_VAR = "ML_PEG_MODELS_FILE"

MODELS_ROOT = Path(__file__).parent
current_models = None
models_file = Path(os.environ.get(MODELS_FILE_ENV_VAR) or MODELS_ROOT / "models.yml")
run_mock = False
mock_only = False


def d3_backend() -> str:
    """
    Read the D3 backend selection inherited by calculation subprocesses.

    Returns
    -------
    str
        Requested backend, defaulting to torch-dftd.
    """
    backend = os.environ.get(D3_BACKEND_ENV_VAR, "torch-dftd")
    if backend not in get_args(D3Backend):
        raise ValueError(f"Unknown D3 backend: {backend}")
    return backend


class UnsupportedSymmetrixModelError(RuntimeError):
    """Symmetrix cannot evaluate the requested checkpoint or structure."""
