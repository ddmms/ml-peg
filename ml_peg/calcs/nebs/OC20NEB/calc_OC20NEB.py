"""Run calculations for OC20NEB tests."""

from __future__ import annotations

from pathlib import Path
from warnings import warn

from ase.io import read, write
from ase.optimize import BFGS
from janus_core.calculations.neb import NEB
import numpy as np
import pytest

from ml_peg.calcs.utils.run_log import model_config
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1
S3_KEY = "inputs/nebs/OC20NEB/OC20NEB.zip"
S3_FILENAME = "OC20NEB.zip"
FMAX = 0.05
N_IMAGES = 8
RESUME_BY_OUTPUT = True


def _completed(prefix: Path, header: str) -> bool:
    """
    Check the final results and full band, including unconverged paths.

    Parameters
    ----------
    prefix
        Reaction file prefix for this model.
    header
        Expected results header for the current model and protocol.

    Returns
    -------
    bool
        Whether the reaction can be reused.
    """
    result = Path(f"{prefix}-neb-results.dat")
    band = Path(f"{prefix}-neb-band.extxyz")
    reference = OUT_PATH / f"{prefix.name}-dft.xyz"
    try:
        title, row = result.read_text(encoding="utf8").splitlines()
        values = [float(x) for x in row.split()]
        return (
            title == header
            and len(values) == 3
            and np.isfinite(values).all()
            and all(
                len(read(path, ":", format="extxyz")) == N_IMAGES + 2
                for path in (band, reference)
            )
        )
    except (OSError, ValueError, IndexError, KeyError, RuntimeError):
        return False


@pytest.mark.very_slow
@pytest.mark.parametrize("model_name", MODELS)
def test_oc20neb(model_name: str, pytestconfig: pytest.Config) -> None:
    """
    Run calculations required for OC20NEB.

    Parameters
    ----------
    model_name
        Name of model to use.
    pytestconfig
        Calculation options.
    """
    data_path = download_s3_data(key=S3_KEY, filename=S3_FILENAME) / "OC20NEB"
    reactions = [path.stem for path in data_path.glob("*.xyz")]
    calc = MODELS[model_name]
    # A model-wide run log cannot identify which reactions predate a config change.
    digest = model_config(model_name)["config_sha256"]
    header = (
        f"#Barrier [eV] | delta E [eV] | Max force [eV/Å] | v{CALC_VERSION} {digest}"
    )
    if pytestconfig.getoption("--skip-completed"):
        reactions = [
            name
            for name in reactions
            if not _completed(OUT_PATH / model_name / name, header)
        ]
        if not reactions:
            pytest.skip("All OC20NEB reactions already completed")

    for reaction in reactions:
        print(f"{reaction} {model_name}, start NEB ...")
        dft_traj = read(data_path / f"{reaction}.xyz", ":")
        initial, final = dft_traj[0], dft_traj[-1]
        for struct in [initial, final]:
            struct.calc = calc.get_calculator(precision="high")
            struct.info.setdefault("spin", 1)
            struct.info.setdefault("charge", 0)

        neb = NEB(
            init_struct=initial,
            final_struct=final,
            neb_class="DyNEB",
            n_images=N_IMAGES,
            neb_kwargs={"climb": False, "method": "improvedtangent", "scale_fmax": 1.0},
            interpolator="ase",
            minimize=True,
            minimize_kwargs={"fmax": 0.05, "steps": 300},
            optimizer=BFGS,
            plot_band=False,
            write_band=False,
            write_results=False,
            file_prefix=OUT_PATH / model_name / reaction,
        )
        # Only the final write below should mark a reaction as complete.
        neb.results_file.unlink(missing_ok=True)
        try:
            neb.run(fmax=0.45, steps=200)

            neb.neb.climb = True
            neb.plot_band = True
            neb.write_band = True
            neb.run(fmax=FMAX, steps=300)

            forces = neb.neb.get_forces()
            neb.results["max_force"] = np.sqrt((forces**2).sum(axis=1).max())

        except Exception as exc:
            warn(
                f"Error running NEB for {reaction} with {model_name} : {exc}",
                stacklevel=2,
            )

            out_dir = OUT_PATH / model_name
            out_dir.mkdir(exist_ok=True, parents=True)
            write(out_dir / f"{reaction}-neb-band.extxyz", [initial, final])
            neb.results = {"barrier": np.nan, "delta_E": np.nan, "max_force": np.nan}

        # Stage the shared reference in the model directory to avoid writer collisions.
        tmp = neb.results_file.with_suffix(".tmp")
        write(tmp, dft_traj, format="extxyz")
        tmp.replace(OUT_PATH / f"{reaction}-dft.xyz")

        with open(tmp, "w", encoding="utf8") as out:
            print(header, file=out)
            print(*neb.results.values(), file=out)
        tmp.replace(neb.results_file)
