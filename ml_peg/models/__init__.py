"""Define and get MLIPs for calculations and analysis."""

from __future__ import annotations

import os
from pathlib import Path

# Passes --models-file to calculations dvc runs in a subprocess
MODELS_FILE_ENV_VAR = "ML_PEG_MODELS_FILE"

MODELS_ROOT = Path(__file__).parent
current_models = None
models_file = Path(os.environ.get(MODELS_FILE_ENV_VAR) or MODELS_ROOT / "models.yml")
run_mock = False
mock_only = False
