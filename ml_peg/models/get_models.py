"""Get MLIPs to be used for calculations or analysis."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from functools import lru_cache
from os import environ
from pathlib import Path
from typing import Any
from warnings import warn

import yaml

from ml_peg.models import BACKEND_ENV_VAR, SYMMETRIX_BACKENDS

#: Keys that may be set for a model in models.yml. Anything else would be ignored.
MODEL_KEYS = frozenset(
    {
        "backend",
        "module",
        "class_name",
        "device",
        "datasets",
        "additional_supported_elements",
        "level_of_theory",
        "overwrite_dtype",
        "trained_on_dispersion",
        "dispersion_kwargs",
        "kwargs",
        "performance_kwargs",
    }
)

#: Keys that must be set for a model in models.yml.
REQUIRED_MODEL_KEYS = frozenset({"module", "class_name", "trained_on_dispersion"})


@lru_cache(maxsize=1)
def covered_datasets() -> frozenset[str]:
    """
    Get the datasets with recorded element coverage.

    Returns
    -------
    frozenset[str]
        Dataset names defined in element_coverage.json.
    """
    import json

    from ml_peg.app import APP_ROOT

    with open(APP_ROOT / "data" / "element_coverage.json", encoding="utf8") as file:
        return frozenset(json.load(file).get("datasets", {}))


def validate_elements(name: str, cfg: dict[str, Any]) -> None:
    """
    Check that a model's recorded element coverage can be resolved.

    Unrecognised datasets and elements contribute nothing to the app's element
    filter, so are rejected rather than ignored.

    Parameters
    ----------
    name
        Name of the model being checked.
    cfg
        Model configuration, as defined in models.yml.

    Raises
    ------
    ValueError
        If a dataset has no element coverage, or an element symbol is not an element.
    """
    from ml_peg.analysis.utils.periodic_table import PERIODIC_TABLE_SYMBOLS

    datasets = cfg.get("datasets") or []
    elements = cfg.get("additional_supported_elements") or []

    for key, value in (
        ("datasets", datasets),
        ("additional_supported_elements", elements),
    ):
        if not isinstance(value, list):
            raise ValueError(f"'{name}' must set '{key}' to a list, or null")

    if unknown := sorted(set(datasets) - covered_datasets()):
        raise ValueError(
            f"'{name}' lists dataset(s) without element coverage: "
            f"{', '.join(unknown)}. Names are case-sensitive, and each must be a key "
            "in ml_peg/app/data/element_coverage.json"
        )

    unknown_elements = set(elements) - set(PERIODIC_TABLE_SYMBOLS)
    if invalid := sorted(str(element) for element in unknown_elements):
        raise ValueError(
            f"'{name}' lists additional_supported_elements that are not elements: "
            f"{', '.join(invalid)}. Symbols must be quoted, as YAML reads an "
            "unquoted 'No' as false"
        )


def pop_required_kwarg(name: str, kwargs: dict[str, Any], key: str) -> Any:
    """
    Take a keyword argument that a model must set.

    Parameters
    ----------
    name
        Name of the model being loaded.
    kwargs
        Keyword arguments set by the model's `kwargs` key.
    key
        Keyword argument to take.

    Returns
    -------
    Any
        Value set for `key`.

    Raises
    ------
    ValueError
        If the keyword argument is not set.
    """
    if key not in kwargs:
        raise ValueError(f"'{name}' must set '{key}' in its kwargs")

    return kwargs.pop(key)


def default_models_file() -> Path:
    """
    Get the models file set for the current run.

    Looked up when needed, so the file set by the CLI is used whenever this module
    is first imported.

    Returns
    -------
    Path
        Path to the YAML file defining models, defaulting to models.yml.
    """
    from ml_peg import models

    return models.models_file


def supports_symmetrix(cfg: dict[str, Any]) -> bool:
    """
    Check the model family before downloading a checkpoint.

    Parameters
    ----------
    cfg
        Model registry entry.

    Returns
    -------
    bool
        Whether the family has a Symmetrix exporter. Custom checkpoint
        architectures are checked by Symmetrix on first evaluation.
    """
    if cfg.get("class_name") == "NequIPCalculator":
        # Allegro shares the native NequIP ASE factory.
        model = (cfg.get("kwargs") or {}).get("model")
        filename = str(model).removesuffix("/content").split("/")[-1]
        return not filename.lower().startswith("allegro")
    if cfg.get("class_name") == "mace_polar":
        # The pinned Polar exporter requires exactly two interaction blocks.
        return (cfg.get("kwargs") or {}).get("model") == "polar-1-m"
    return cfg.get("class_name") in {"mace_mp", "mace_off"}


def validate_config(name: str, cfg: dict[str, Any]) -> None:
    """
    Check that a model's configuration only sets keys that are read.

    Keys are read individually when loading, so a misnamed key would otherwise be
    ignored, and the default it was meant to override used instead.

    Parameters
    ----------
    name
        Name of the model being checked.
    cfg
        Model configuration, as defined in models.yml.

    Raises
    ------
    ValueError
        If a required key is missing, or an unrecognised key is set.
    """
    from ml_peg.models.models import DISPERSION_KWARGS

    if missing := sorted(REQUIRED_MODEL_KEYS - set(cfg)):
        raise ValueError(f"'{name}' is missing required key(s): {', '.join(missing)}")

    if unknown := sorted(set(cfg) - MODEL_KEYS):
        raise ValueError(
            f"'{name}' sets key(s) that would be ignored: {', '.join(unknown)}. "
            f"Valid keys are: {', '.join(sorted(MODEL_KEYS))}"
        )

    if "backend" in cfg:
        if cfg["backend"] not in SYMMETRIX_BACKENDS:
            raise ValueError(f"Unknown backend for '{name}': {cfg['backend']}")
        cls = cfg["class_name"]
        if not supports_symmetrix(cfg):
            raise ValueError(f"Symmetrix does not support {name} ({cls})")
        options = cfg.get("kwargs") or {}
        allowed = {"model", "head"} if cls == "mace_mp" else {"model"}
        if (
            not isinstance(options.get("model"), str)
            or not options["model"]
            or set(options) - allowed
        ):
            raise ValueError(
                f"'{name}' requires model and accepts only {sorted(allowed)}"
            )
        if cfg.get("device", "auto") not in ("auto", "cpu", "cuda"):
            raise ValueError("Symmetrix requires auto, cpu or cuda")
        if cls == "mace_polar" and cfg.get("overwrite_dtype") == "float32-mixed":
            if cfg.get("device") == "cpu":
                raise ValueError("Symmetrix MACEPolar mixed precision requires CUDA")
        elif cfg.get("overwrite_dtype") not in (None, "float32", "float64"):
            raise ValueError("Symmetrix requires float32 or float64")

    validate_elements(name, cfg)

    dispersion_kwargs = cfg.get("dispersion_kwargs") or {}
    if unknown := sorted(set(dispersion_kwargs) - DISPERSION_KWARGS):
        raise ValueError(
            f"'{name}' sets dispersion_kwargs that would be ignored: "
            f"{', '.join(unknown)}. "
            f"Valid keys are: {', '.join(sorted(DISPERSION_KWARGS))}"
        )

    # Named rather than inferred, as only the model knows which of its kwargs
    # select an implementation rather than what is computed
    performance_kwargs = cfg.get("performance_kwargs") or []
    if unknown := sorted(set(performance_kwargs) - set(cfg.get("kwargs") or {})):
        raise ValueError(
            f"'{name}' lists performance_kwargs it does not set: {', '.join(unknown)}"
        )

    # Dispersion is only added for models not already trained with it
    if cfg["trained_on_dispersion"] and set(dispersion_kwargs) - {"label"}:
        warn(
            f"'{name}' is trained on dispersion, so no correction is added and its "
            "dispersion_kwargs are unused, other than 'label'",
            stacklevel=2,
        )


def _load_models_yaml(
    filepath: Path | str | None = None,
) -> dict[str, Any]:
    """
    Load models.yml, caching it to prevent repeated expensive YAML parsing.

    Parameters
    ----------
    filepath
        Path to YAML file with models. Default is `models_file`.

    Returns
    -------
    dict[str, Any]
        Parsed models.yml registry.
    """
    # Resolved before caching, so a change to the default is not hidden
    return _read_models_yaml(
        Path(filepath or default_models_file()).resolve(), environ.get(BACKEND_ENV_VAR)
    )


@lru_cache(maxsize=8)
def _read_models_yaml(filepath: Path, backend: str | None = None) -> dict[str, Any]:
    """
    Parse a models file, cached by its resolved path and backend.

    Parameters
    ----------
    filepath
        Absolute path to YAML file with models.
    backend
        Optional calculation override, also reflected in the run log.

    Returns
    -------
    dict[str, Any]
        Parsed models registry.
    """
    with open(filepath, encoding="utf8") as file:
        registry = yaml.safe_load(file) or {}
    for cfg in registry.values():
        if backend == "native":
            cfg.pop("backend", None)
        elif backend in SYMMETRIX_BACKENDS and supports_symmetrix(cfg):
            cfg["backend"] = "symmetrix"
        elif cfg.get("backend") == "symmetrix-foundation":
            cfg["backend"] = "symmetrix"
    return registry


def load_model_configs(
    mlips: Iterable[str] | tuple[str, ...],
    filepath: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, str | None]]:
    """
    Load model configurations and level of theory metadata from models.yml.

    Parameters
    ----------
    mlips
        Iterable of model identifiers to load configurations for.
    filepath
        Path to YAML file with models. Default is `models_file`.

    Returns
    -------
    tuple[dict[str, Any], dict[str, str | None]]
        A tuple containing:
        - model_configs: Dictionary mapping model names to their configuration dicts
        - model_levels: Dictionary mapping model names to their level of
          theory (or ``None``)
    """
    filepath = filepath if filepath else default_models_file()
    all_models = _load_models_yaml(filepath)

    model_levels: dict[str, str | None] = {}
    model_configs: dict[str, Any] = {}
    for mlip in mlips:
        cfg = deepcopy(all_models.get(mlip) or {})
        if not isinstance(cfg, dict):
            cfg = {}
        model_configs[mlip] = cfg
        model_levels[mlip] = cfg.get("level_of_theory")

    return model_configs, model_levels


def get_subset(
    all_models: dict[str, Any], models: None | str | Iterable = None
) -> dict[str, Any]:
    """
    Get a subset of models from a dictionary.

    Parameters
    ----------
    all_models
        Dictionary of models to extract a subset of.
    models
        Models to select fromm `all_models`. If `None`, all models will be selected.
        If an iterable, all models with matching keys will be selected. If a string,
        this will be treated as a comma-separated list.

    Returns
    -------
    dict[str, Any]
        Subset of `all_models` matching `models`, as described above.
    """
    if models is None:
        return all_models

    if isinstance(models, str):
        models = models.split(",")

    try:
        return {model: all_models[model] for model in models}
    except KeyError as err:
        for model in models:
            if model not in all_models:
                raise ValueError(
                    f"Model name '{model}' not recognised. Please check models.yml"
                ) from err


def load_models(
    models: None | str | Iterable = None,
    filepath: Path | str | None = None,
    run_mock: bool | None = None,
    mock_only: bool | None = None,
) -> dict[str, Any]:
    """
    Load models for use in calculations.

    Parameters
    ----------
    models
        Models to select from `filepath`. If `None`, all models will be selected.
        If an iterable, all models with matching keys will be selected. If a string,
        this will be treated as a comma-separated list.
    filepath
        Path to YAML file with models. Default is `models_file`.
    run_mock
            Whether to include mock model in the loaded models. Default is False.
    mock_only
            Whether to load only mock model, ignoring `models`. Default is False.

    Returns
    -------
    dict[str, Any]
        Loaded models from models.yml and/or loaded mock model.
    """
    from ml_peg.models.models import (
        AIMNetCalc,
        DpaCalc,
        FairChemCalc,
        GenericASECalc,
        GraceCalc,
        MatterSimCalc,
        MockCalc,
        NequIPCalc,
        OrbCalc,
        SevenNetCalc,
        SO3LRCalc,
        TaceCalc,
        TorchMDNetCalc,
        UPETCalc,
        VivaceCalc,
    )

    if run_mock is None:
        from ml_peg.models import run_mock
    if mock_only is None:
        from ml_peg.models import mock_only

    if mock_only and not run_mock:
        raise ValueError("Cannot set `mock_only` without `run_mock`")

    loaded_models = {"mock": MockCalc()} if run_mock else {}
    if mock_only:
        return loaded_models

    filepath = filepath if filepath else default_models_file()
    all_models = _load_models_yaml(filepath)

    for name, cfg in get_subset(all_models, models).items():
        print(f"Loading model from {filepath}: {name}")

        # Copy, as the parsed registry is cached and shared between loaded models
        cfg = deepcopy(cfg)
        validate_config(name, cfg)

        if cfg.get("backend") == "symmetrix":
            from ml_peg.models.symmetrix_backend import SymmetrixCalc

            loaded_models[name] = SymmetrixCalc(
                class_name=cfg["class_name"],
                device=cfg.get("device", "auto"),
                default_dtype=cfg.get("overwrite_dtype"),
                trained_on_dispersion=cfg["trained_on_dispersion"],
                dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                **cfg["kwargs"],
            )
            continue

        match cfg["class_name"]:
            case "AIMNet2ASE":
                loaded_models[name] = AIMNetCalc(
                    device=cfg.get("device", "auto"),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", True),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "DP":
                loaded_models[name] = DpaCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", None),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "FAIRChemCalculator":
                kwargs = cfg.get("kwargs", {})
                model_name = pop_required_kwarg(name, kwargs, "model_name")
                task_name = kwargs.pop("task_name", "omat")
                overrides = kwargs.pop("overrides", {})
                # Default to batch inference, as this is equivalent to the previous
                # (fairchem 2.19) default
                inference_settings = kwargs.pop("inference_settings", "batch")
                loaded_models[name] = FairChemCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    model_name=model_name,
                    task_name=task_name,
                    device=cfg.get("device", "auto"),
                    inference_settings=inference_settings,
                    overrides=overrides,
                    kwargs=kwargs,
                    default_dtype=cfg.get("overwrite_dtype", None),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "ORBCalculator":
                kwargs = cfg.get("kwargs", {})
                orb_name = pop_required_kwarg(name, kwargs, "name")
                loaded_models[name] = OrbCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    name=orb_name,
                    device=cfg.get("device", "auto"),
                    kwargs=kwargs,
                    default_dtype=cfg.get("overwrite_dtype", None),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "mace" | "mace_mp" | "mace_off" | "mace_omol" | "mace_polar":
                loaded_models[name] = GenericASECalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "MatterSimCalculator":
                loaded_models[name] = MatterSimCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "So3lrCalculator":
                loaded_models[name] = SO3LRCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "UPETCalculator":
                loaded_models[name] = UPETCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "SevenNetCalculator":
                loaded_models[name] = SevenNetCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "TACEAseCalc":
                loaded_models[name] = TaceCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "MLFFCalculator":
                loaded_models[name] = VivaceCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "grace_fm":
                loaded_models[name] = GraceCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                    default_dtype=cfg.get("overwrite_dtype", None),
                )
            case "TMDNETCalculator":
                kwargs = cfg.get("kwargs", {})
                loaded_models[name] = TorchMDNetCalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    repo_id=pop_required_kwarg(name, kwargs, "repo_id"),
                    filename=pop_required_kwarg(name, kwargs, "filename"),
                    revision=kwargs.pop("revision", None),
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=kwargs,
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case "NequIPCalculator":
                kwargs = cfg.get("kwargs", {})
                loaded_models[name] = NequIPCalc(
                    device=cfg.get("device", "auto"),
                    compile=kwargs.pop("compile", True),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=kwargs,
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )
            case _:
                loaded_models[name] = GenericASECalc(
                    module=cfg["module"],
                    class_name=cfg["class_name"],
                    device=cfg.get("device", "auto"),
                    default_dtype=cfg.get("overwrite_dtype", None),
                    kwargs=cfg.get("kwargs", {}),
                    trained_on_dispersion=cfg.get("trained_on_dispersion", False),
                    dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
                )

    return loaded_models


def get_model_names(
    models: None | Iterable = None,
    filepath: Path | str | None = None,
) -> list[str]:
    """
    Load models names for use in analysis.

    Parameters
    ----------
    models
        Models to select from `filepath`. If `None`, all models will be selected.
        If an iterable, all models with matching keys will be selected. If a string,
        this will be treated as a comma-separated list.
    filepath
        Path to YAML file with models. Default is `models_file`.

    Returns
    -------
    list[str]
        Loaded model names from `filepath`.
    """
    filepath = filepath if filepath else default_models_file()
    all_models = _load_models_yaml(filepath)

    model_names = []
    for name in get_subset(all_models, models):
        model_names.append(name)

    return model_names
