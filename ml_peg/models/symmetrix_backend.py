"""Optional Symmetrix evaluators for existing MACE and NequIP models."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from warnings import warn

from ase.calculators.calculator import Calculator, all_changes
from filelock import FileLock
from mlipx.nodes.generic_ase import Device
import numpy as np

from ml_peg.models import UnsupportedSymmetrixModelError
from ml_peg.models.models import (
    Precision,
    SumCalc,
    _download_nequip_package,
    check_precision,
)


def _checkpoint(class_name: str, model: str) -> Path:
    """
    Resolve a trusted checkpoint using the same caches as the native loaders.

    Parameters
    ----------
    class_name
        Registry factory selecting the checkpoint loader.
    model
        Local file, model alias or package URL.

    Returns
    -------
    Path
        Local checkpoint to export.
    """
    path = Path(model).expanduser()
    if path.is_file():
        return path
    if class_name == "NequIPCalculator":
        if model.startswith("https://"):
            return Path(_download_nequip_package(model))
        raise FileNotFoundError(path)

    from mace.calculators import foundations_models as mace

    if class_name == "mace_polar":
        return Path(mace.download_mace_polar_checkpoint(model))
    if class_name == "mace_off":
        url = mace.mace_off_urls.get(model, model)
        if not url.startswith("https://"):
            raise FileNotFoundError(path)
        path = Path(mace.get_cache_dir()) / Path(url.split("?")[0]).name
        if not path.is_file():
            mace.mace_off(model=model, device="cpu", return_raw_model=True)
        return path
    return Path(mace.download_mace_mp_checkpoint(model))


def _extract(path, family, species, head):
    """
    Extract the requested elements and restore the caller's torch dtype.

    Parameters
    ----------
    path
        Local checkpoint.
    family
        MACE or NequIP exporter.
    species
        Atomic numbers in the structure.
    head
        Head to retain for multihead MACE.

    Returns
    -------
    dict
        Data for the Symmetrix JSON file.
    """
    import torch

    original = torch.get_default_dtype()
    try:
        if family == "nequip":
            from symmetrix.extract_nequip_data import extract_nequip_data

            return extract_nequip_data(path, species)
        from symmetrix.extract_mace_data import extract_mace_data

        return extract_mace_data(path, species, head=head)
    finally:
        torch.set_default_dtype(original)


def _converted(path, family, species, head):
    """
    Cache a JSON export and publish it atomically for concurrent jobs.

    Parameters
    ----------
    path
        Local checkpoint.
    family
        Exporter name.
    species
        Sorted unique atomic numbers.
    head
        MACE head, if specified.

    Returns
    -------
    Path
        Complete JSON export for this evaluator.
    """
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    package = "nequip" if family == "nequip" else "mace-torch"
    key = (family, head, species, version("symmetrix"), version(package))
    digest.update(json.dumps(key).encode())
    root = Path.home() / ".cache" / "ml_peg" / "symmetrix"
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{digest.hexdigest()}.json"
    with FileLock(str(target) + ".lock"):
        if not target.exists():
            with TemporaryDirectory(dir=root) as tmp:
                output = Path(tmp) / target.name
                data = _extract(path, family, species, head)
                with output.open("w") as stream:
                    json.dump(data, stream)
                output.replace(target)
    return target


@dataclass(eq=False)
class _SymmetrixCalculator(Calculator):
    """Specialise on first evaluation and reuse the native evaluator."""

    implemented_properties = ["energy", "free_energy", "forces", "energies", "stress"]

    path: Path
    family: str
    head: str | None
    device: str
    dtype: str

    def __post_init__(self):
        """Initialise ASE without loading the native evaluator."""
        super().__init__()
        self._species = self._evaluator = None

    def __getstate__(self):
        """
        Omit the unpicklable native evaluator when copying calculators.

        Returns
        -------
        dict
            State that rebuilds its own neighbour list on the next evaluation.
        """
        return {**vars(self), "_species": None, "_evaluator": None}

    def check_state(self, atoms, tol=1e-15):
        """
        Invalidate cached Polar results when charge or spin changes.

        Parameters
        ----------
        atoms
            Proposed structure.
        tol
            ASE tolerance for structural changes.

        Returns
        -------
        list[str]
            Changes since the last evaluation.
        """
        changes = super().check_state(atoms, tol)
        if self.family == "polar" and self.atoms is not None:
            for key, default in (("charge", 0), ("spin", 1)):
                if atoms.info.get(key, default) != self.atoms.info.get(key, default):
                    changes.append("info")
                    break
        return changes

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        """
        Evaluate the current composition with its cached Symmetrix model.

        Parameters
        ----------
        atoms
            Structure to evaluate.
        properties
            Requested ASE properties.
        system_changes
            Structure changes since the previous call.
        """
        from symmetrix import experimental

        if self.family == "polar":
            structure = atoms if atoms is not None else self.atoms
            if not structure.pbc.all() or structure.cell.volume <= 0:
                raise UnsupportedSymmetrixModelError(
                    "MACEPolar requires a fully periodic cell with nonzero volume"
                )

        super().calculate(atoms, properties, system_changes)
        if self._species is None or "numbers" in system_changes:
            species = tuple(np.unique(self.atoms.numbers).tolist())
        else:
            species = self._species
        if species != self._species:
            # A failed load must not leave the previous composition active on retry.
            self._species = self._evaluator = None
            if self.family == "polar":
                cls = experimental.MACEPolar
            elif self.family == "nequip":
                cls = experimental.NequIPFoundation
            else:
                cls = experimental.MACEFoundation
            try:
                model = _converted(self.path, self.family, species, self.head)
                self._evaluator = cls(model, device=self.device, dtype=self.dtype)
            except RuntimeError as exc:
                # Symmetrix 0.3.1 uses RuntimeError for both unsupported
                # architectures and operational failures such as CUDA errors.
                message = str(exc)
                if (
                    message.startswith(
                        (
                            "Currently, symmetrix only supports",
                            "Currently, symmetrix does not support",
                            "Not a NequIP model:",
                        )
                    )
                    or "not of a preset shape" in message
                    or "not of its preset shape" in message
                ):
                    raise UnsupportedSymmetrixModelError(
                        f"{self.path.name}: {exc}"
                    ) from exc
                raise
            self._species = species
            system_changes = all_changes
        self._evaluator.calculate(self.atoms, properties, system_changes)
        self.results = self._evaluator.results.copy()


@dataclass(kw_only=True)
class SymmetrixCalc(SumCalc):
    """Build a lazy Symmetrix calculator while retaining registry D3 settings."""

    class_name: str
    model: str
    head: str | None = None
    device: str = Device.AUTO
    default_dtype: str | None = None

    @property
    def requires_full_pbc(self) -> bool:
        """
        Check the periodicity requirement.

        Returns
        -------
        bool
            Whether this model requires periodicity in all three directions.
        """
        return self.class_name == "mace_polar"

    def get_calculator(self, *, precision: Precision) -> Calculator:
        """
        Prepare a Symmetrix calculator.

        Parameters
        ----------
        precision
            Low selects float32 and high selects float64 unless overridden.
            Polar on CPU always uses float64.

        Returns
        -------
        Calculator
            ASE calculator that converts the checkpoint on first use.
        """
        check_precision(precision)
        try:
            import symmetrix.experimental  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Install --group symmetrix with --extra mace or --extra nequip"
            ) from exc
        device = Device.resolve_auto() if self.device == Device.AUTO else self.device
        dtype = self.default_dtype or {"low": "float32", "high": "float64"}[precision]
        family = "nequip" if self.class_name == "NequIPCalculator" else "mace"
        if self.requires_full_pbc:
            family = "polar"
            if self.device == Device.AUTO and dtype == "float64" and device == "cuda":
                warn("Symmetrix MACEPolar uses CPU for float64", stacklevel=2)
                device = "cpu"
            if device == "cpu" and self.default_dtype is None:
                dtype = "float64"
            if (device == "cpu") != (dtype == "float64"):
                raise ValueError(
                    "Symmetrix MACEPolar requires float64 on CPU or "
                    "float32/float32-mixed on CUDA"
                )
        return _SymmetrixCalculator(
            _checkpoint(self.class_name, self.model), family, self.head, device, dtype
        )
