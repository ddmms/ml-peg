======
Models
======

The machine-learned interatomic potentials (MLIPs) known to ML-PEG are listed
below. Each entry is generated from ``ml_peg/models/models.yml``, so it always
matches the configuration ML-PEG loads. Descriptions, and the families models
are grouped into, are defined in ``docs/source/user_guide/model_notes.yml``.

.. model-registry::

UMA molecular crystals
----------------------

``uma-s-1p1-omc`` and ``uma-s-1p2p1-omc`` select the OMC task of
UMA-S-1.1 and UMA-S-1.2.1 respectively (PBE+D3), listing the full
checkpoint training datasets.
Their registry entries above
link the checkpoint, licence, citation and precision details.

MACE cuEq acceleration
----------------------

On Linux with an NVIDIA GPU, install MACE with cuEq::

   uv sync --extra mace-cueq

In the model YAML, set ``device: "cuda"`` and add ``enable_cueq: true`` under
``kwargs``, preserving the existing checkpoint settings. Restart running
calculations to apply the change.

.. _nvalchemi-d3:

NVIDIA ALCHEMI D3
-----------------

For benchmarks that add a separate D3 correction, install the optional
`ALCHEMI kernels <https://github.com/NVIDIA/nvalchemi-toolkit-ops>`_
alongside the model dependencies. For example, with MACE::

   uv sync --extra mace --extra d3 --group nvalchemi

   uv run --no-sync ml_peg calc --models mace-mp-0b3 --d3-backend nvalchemi

The default is ``torch-dftd``. The ``nvalchemi`` backend requires CUDA, float32,
BJ damping and a cutoff of at most 40 Bohr. Both backends use the model's
functional settings and skip additional D3 for models trained with dispersion.

.. _symmetrix-foundation:

Symmetrix (experimental)
-----------------------------------

Use the experimental `Symmetrix ASE calculators
<https://github.com/wcwitt/symmetrix/tree/f82a095252e4a43e789e4a486f6f560ce5a2f4ba/symmetrix>`_
to evaluate compatible MACE or NequIP checkpoints. This changes inference only.
The original model's training data, element coverage, licence and dispersion
settings still apply. Use only trusted checkpoints, as extraction loads Python
model objects.

Build from the ML-PEG checkout with a C++20 compiler. For GPU runs, build
with the CUDA toolkit on the target machine. These calculators can run without Kokkos::

   export CMAKE_ARGS="-DSYMMETRIX_KOKKOS=OFF -DKokkos_ENABLE_CUDA=OFF -DSYMMETRIX_SPHERICART_CUDA=OFF"
   uv sync --group symmetrix --extra mace --extra d3

For NequIP, replace ``--extra mace`` with ``--extra nequip`` in a separate
environment because the exporters require different e3nn versions.

Select Symmetrix for a calculation without editing the registry::

   ml_peg calc --backend symmetrix --models mace-polar-1-m --category aqueous_solutions --test bulk_water --run-very-slow --no-run-mock

ML-PEG selects MACEFoundation for compatible MACE-MP and MACE-OFF models,
NequIPFoundation for supported NequIP models and MACEPolar for MACE-POLAR-1-M.
The pinned exporter rejects the S and L architectures, so these models skip
when selected with the CLI flag. The older ``symmetrix-foundation`` name remains an alias.

The override keeps the original model name, output directory and D3 settings.
Use separate names for side-by-side comparisons so a run cannot resume a
checkpoint from the other backend. The run log records the selected backend.
Omit the flag to follow the models file or pass ``--backend native`` to use the
original factory. Unsupported model families are skipped individually.
Installation, device and calculation failures are not unsupported-model skips.

The example registry uses separate output names and requests CUDA for
the Foundation models and D3. Polar uses automatic device selection without D3.

.. literalinclude:: ../../../ml_peg/models/symmetrix.yml
   :language: yaml

Check the file and run a benchmark in the activated MACE environment::

   ml_peg list models --models-file ml_peg/models/symmetrix.yml
   ml_peg calc --models-file ml_peg/models/symmetrix.yml --models mace-mp-0b3-foundation --category aqueous_solutions --test bulk_water --run-very-slow --no-run-mock

For other checkpoints, add the same ``backend`` field to a copy of the existing
entry, retaining the checkpoint and head. Check the `supported model shapes
<https://github.com/wcwitt/symmetrix/blob/f82a095252e4a43e789e4a486f6f560ce5a2f4ba/pair_symmetrix/README.md>`_
before running. Incompatible architectures fail during extraction or loading.
Allegro is unsupported.

MACEPolar requires a fully periodic cell with nonzero volume. ML-PEG skips
incompatible systems such as the copper–water slab. Charge and spin come from
``atoms.info["charge"]`` and ``atoms.info["spin"]`` and default to 0 and 1.
CPU evaluation uses float64. CUDA supports float32 and the optional
``overwrite_dtype: float32-mixed``. With ``device: auto``, high precision uses
CPU and warns if CUDA is available. Explicit CUDA with float64 raises an error.

* ``auto`` uses PyTorch CUDA detection. Select ``cpu`` for CPU-only builds or
  ``cuda`` to require a GPU. D3 remains a separate calculator. To explicitly
  run it on GPU, add ``dispersion_kwargs: {device: cuda}`` to the model entry.
* For Foundation, low and high precision select float32 and float64. Foundation uses splines
  and results can differ from native inference. Stress requires full periodicity.
* The first calculation exports JSON to ``~/.cache/ml_peg/symmetrix/``.
  Exports can occupy hundreds of MB. The cache key includes checkpoint contents,
  head, element set, exporter family and package versions. Foundation uses
  the upstream 1 Å neighbour-list skin.
* Compare with the native model before long runs, e.g.
  ``ML_PEG_TEST_FOUNDATION=mace-mp-0b3 pytest tests/test_symmetrix_backend.py``.
