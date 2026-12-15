=============
Adding models
=============

ML-PEG gets its model list from ``ml_peg/models/models.yml`` by default. Each
top-level key is the model name used in calculation outputs, analysis, and the
app. Calculation scripts load these entries with ``load_models`` and then call
``model.get_calculator(...)`` to obtain an ASE calculator.

You can either edit the default registry or keep local/private entries in a
separate YAML file and pass it on the command line:

.. code-block:: bash

   ml_peg calc --models-file my_models.yml --models my-mace-model
   ml_peg analyse --models-file my_models.yml --models my-mace-model
   ml_peg app --models-file my_models.yml --models my-mace-model

To check which model names ML-PEG can see, use:

.. code-block:: bash

   ml_peg list models
   ml_peg list models --models-file my_models.yml

Overview of the process
-----------------------

Adding a model to ML-PEG usually involves the following steps. Only the first
and last are always required: a model from an already supported family, or any
ASE-compatible calculator that needs no special setup, is just a YAML entry.

1. **Add an entry to** ``models.yml`` (or your own models file) describing the
   model — see `Model entry format`_.
2. **Add the dependency** as an optional extra in ``pyproject.toml``, if the
   calculator comes from a package ML-PEG does not already depend on — see
   `Dependencies and extras`_.
3. **Add a calculator wrapper** in ``ml_peg/models/models.py`` and route to it
   from ``load_models`` in ``ml_peg/models/get_models.py``, if the calculator
   needs setup beyond ``module``/``class_name``/``kwargs`` — see
   `Adding a new model family`_.
4. **Record element coverage** via ``datasets`` and
   ``additional_supported_elements``, so the app's element filter works for the
   new model.
5. **Describe the model**, if it needs more than its registry entry, in
   ``docs/source/user_guide/model_notes.yml``. The model list in
   :doc:`Models </user_guide/models>` is generated from ``models.yml``, so the
   entry itself needs no copying — but a model family that is new to ML-PEG must
   be added there, or the docs build fails. Add links and citations as described
   in `Model documentation and citations`_.
6. **Check the entry loads and runs** — see `Checking a new entry`_.

Model documentation and citations
---------------------------------

Add model-specific notes under ``models`` in
``docs/source/user_guide/model_notes.yml``, keyed by the registry name.
Use ``docs_url`` for usage instructions, ``source_url`` for the implementation,
and ``download_url`` for each model's file preview or release page. The
``model_registry`` directive defines the link labels and icons centrally.
Match the version in the registry and name the file in ``download_notes`` when
a page offers several. For gated downloads, link to the model card.
Use a direct download link if upstream provides no download page.
External links on the model guide open in a new tab.

.. code-block:: yaml

   model-name:
     docs_url: https://example.org/docs
     source_url: https://github.com/example/model
     download_url: https://github.com/example/model/releases/tag/v1
     download_notes: "``model-v1.pt``"
     notes: |
       Model description and citations in reStructuredText.

All fields are optional. ``download_notes`` supports inline reStructuredText
and appears in parentheses after the download link. Keep descriptions and
citations in the free-form ``notes`` text block.

Cite the model paper and any architecture or dataset papers requested by its
authors. Add or reuse entries in ``model_references.bib`` in the same directory.
Use unique lowercase, hyphen-separated keys such as ``mace-mp``, with matching
``% begin mace-mp %`` and ``% end mace-mp %`` markers around each entry.
Reuse the same entry for models sharing a paper.

Follow this pattern inside a model's ``notes`` text block, leaving a blank line
before ``.. details::``:

.. code-block:: rst

   - **Citation:** Author et al. (year). `Paper title <https://doi.org/...>`__.

   .. details:: BibTeX

      .. literalinclude:: model_references.bib
         :language: bibtex
         :start-after: % begin model-key %
         :end-before: % end model-key %

Build the docs with ``cd docs && uv run make html`` and check the model's links,
citation text, and expanded BibTeX.

Model entry format
------------------

A typical entry has this shape:

.. code-block:: yaml

   model-name:
     module: package.module
     class_name: CalculatorFactoryOrClass
     device: auto
     trained_on_dispersion: false
     level_of_theory: PBE
     kwargs:
       option_name: option_value
     dispersion_kwargs:
       option_name: option_value

The common fields are:

``module``
   Python module containing the calculator factory or class.

``class_name``
   Name imported from ``module``. ``load_models`` also matches on this name to
   decide which ML-PEG wrapper to build, so it must match one of the ``case``
   branches in ``load_models`` for model families that need a dedicated wrapper.

``device``
   Device passed to calculators that support it. Options: ``auto``, ``cuda``,
   ``cpu`` or ``null``.

   Use ``auto``, which runs on a GPU when one is available and on the CPU
   otherwise, unless there is a reason to pin the model to one device — in which
   case record that reason in a comment, as every entry that is not ``auto``
   should explain itself.

   Use ``null`` when the calculator has no device argument, with a comment
   saying so, e.g. ``device: null  # Unused: grace_fm has no device argument``.
   Such calculators choose their own device. This currently applies to
   ``grace_fm``, ``DP`` and plain ASE calculators such as ``LennardJones``.
   Setting a device for one of those warns and is ignored, rather than being
   silently swallowed by ASE's ``Calculator``, so ``null`` keeps the entry quiet
   and records that the setting may become usable in future.

``trained_on_dispersion``
   **Required.** Whether the model's training data already included dispersion
   corrections.
   Some benchmark scripts call ``add_d3_calculator``. If this field is
   ``false``, ML-PEG may add a separate D3 correction for those benchmarks; if it
   is ``true``, the base calculator is used unchanged.

``level_of_theory``
   Functional or method represented by the model training data. The app compares
   this string against benchmark metric metadata and displays warnings when they
   differ. See :doc:`Levels of theory </developer_guide/levels_of_theory>` for
   naming conventions.

``datasets``
   Optional list of training-dataset names, e.g. ``[MPtrj]`` or
   ``[MPtrj, sAlex]``. Each name maps, via
   ``ml_peg/app/data/element_coverage.json``, to the elements that dataset
   covers. A model's coverage is the **union** across all listed datasets, so the
   app's element filter can keep or exclude elements by a model's coverage. Names
   are **case-sensitive** and every one must be a key in ``element_coverage.json``
   (each entry has a ``supported`` element list and a ``number`` count), which is
   checked when the model is loaded; add a new dataset entry there if the model's
   training set is not yet listed. Set
   ``datasets: null`` when the model was trained on e.g. a non-public dataset (then
   express its coverage entirely through ``additional_supported_elements``).

``additional_supported_elements``
   Optional list of element symbols the model supports *beyond* its ``datasets``
   coverage. A model's total coverage is the union of its datasets' elements and
   this list. **Quote every symbol**: YAML reads an unquoted ``No`` as boolean
   ``false``, which drops nobelium and adds a non-element to the model's
   coverage. Symbols are checked against the periodic table when the model is
   loaded, so a typo or an unquoted ``No`` is reported rather than silently
   changing the model's coverage. To determine coverage empirically, run
   ``dev/element_coverage/find_supported_elements.py`` (once per ``uv sync --extra <backend>``,
   since model backends conflict), then
   ``dev/element_coverage/compare_supported_elements.py`` to see which ``datasets`` tags fit
   and which elements to record here as extras.

``kwargs``
   Keyword arguments forwarded to the calculator constructor or factory. Here you can
   input kwargs you would usually use for the calculator.

   These are checked against the calculator's signature when it is built, so a
   misnamed option raises rather than being quietly dropped — see
   `Checking a new entry`_.

``backend``
   Omit this key to use the native calculator. Setting
   ``backend: symmetrix`` selects the experimental Symmetrix
   evaluator for compatible ``mace_mp``, ``mace_off``, ``mace_polar`` or
   ``NequIPCalculator`` entries. Polar requires ``kwargs.model: polar-1-m``
   and full periodicity.
   Keep ``kwargs.model`` and any MACE-MP ``kwargs.head``.
   Remove native-only options such as ``compile`` or ``enable_cueq`` and their
   ``performance_kwargs`` entries. The backend participates in the run digest
   because spline interpolation can change results. See
   :ref:`symmetrix-foundation` for installation and validation.

``performance_kwargs``
   Optional list of names in ``kwargs`` that select *how* a result is computed
   rather than *what* is computed, such as an accelerated kernel. They are
   recorded with the run like any other setting, but are left out of the digest,
   so changing one does not mark existing results as stale:

   .. code-block:: yaml

      kwargs:
        model: medium
        enable_cueq: true
      performance_kwargs: [enable_cueq]

   Declare a kwarg here only when it leaves results unchanged to within the
   noise you are willing to ignore; an accelerated kernel is rarely bit-for-bit
   identical. A name that is not set in ``kwargs`` is rejected, as a typo would
   otherwise leave the kwarg hashed.

   The declaration is applied retrospectively: runs logged before a kwarg was
   declared stop being judged by it, so adding a name here clears results it had
   already marked stale, rather than requiring them to be rerun.

``dispersion_kwargs``
   Optional settings used by ``add_d3_calculator`` when a benchmark adds a
   separate dispersion correction, i.e. when ``trained_on_dispersion`` is
   ``false``. Select the implementation at run time with
   ``ml_peg calc --d3-backend`` (default ``torch-dftd``). See :ref:`nvalchemi-d3`
   for the optional CUDA backend. The accepted keys are:

   ``xc``
      Functional whose published D3 damping parameters are used, e.g.
      ``r2scan``. This selects parameters *within* D3; it does not switch to a
      different dispersion model such as D4.

   ``damping``
      Damping function, defaulting to ``bj`` (Becke-Johnson).

   ``cutoff``, ``dtype``, ``device``
      Passed straight to the dispersion calculator.

   ``label``
      Display only: the suffix appended to the model name in tables and plots,
      defaulting to ``D3``. It has no effect on the correction applied, so only
      set it if the name should differ from the calculation.

   No correction is added when ``trained_on_dispersion`` is ``true``, so setting
   anything but ``label`` alongside it warns.

``overwrite_dtype``
   Optional precision override for model wrappers that support it. Most
   benchmarks request either ``precision="high"`` or ``precision="low"``, which
   each wrapper maps onto its backend's precision argument; this field replaces
   whatever that mapping would have produced, regardless of the request.

   The value is passed straight through to the backend, so its accepted form is
   whatever that backend expects — usually ``float32`` or ``float64``, but Orb
   takes its own precision strings and ``grace_fm`` takes a suffix appended to
   ``kwargs.model`` (``-fp64``) that selects a different published checkpoint.
   Check the relevant ``get_calculator`` in ``ml_peg/models/models.py`` before
   setting it. The field may be set for any model, so it can be applied across a
   whole models file, but wrappers whose backend has no dtype argument warn that
   it has no effect. Those wrappers ignore the requested ``precision`` too: DPA
   checkpoints are fixed at float32, SevenNet exposes no precision argument,
   NequIP packages fix their model dtype, and Vivace takes its dtype from the
   checkpoint metadata.

   Set the precision through this field rather than ``kwargs``: a dtype argument
   in ``kwargs`` is rejected, since it would override both ``precision`` and
   ``overwrite_dtype``.

.. note::

    Each calculation records the model's entry in full, along with a digest of
    the fields that change its results, and editing one of those fields
    afterwards marks that model's results as stale (see
    :ref:`calculation-status`). Every field counts except ``level_of_theory``,
    ``datasets``, ``additional_supported_elements``, ``device`` and anything
    named in ``performance_kwargs``, which do not change results. Edits that
    change nothing, such as writing out a default in ``kwargs``, still count.

    Because the entry is recorded whole, the settings that do not change results
    can still be checked afterwards — which device a run used, say — and
    ``ml_peg status`` names the field responsible when a model is stale, rather
    than only reporting that something changed.

    When adding a new field that does not change results for *any* model, add it
    to ``METADATA_FIELDS`` in ``ml_peg/calcs/utils/run_log.py``, or adding it to
    existing entries will mark their results stale. Use ``performance_kwargs``
    instead when it only holds for the model setting it.

Examples
--------

MACE-MP foundation model:

.. code-block:: yaml

   mace-mp-0a:
     module: mace.calculators
     class_name: mace_mp
     device: auto
     trained_on_dispersion: false
     level_of_theory: PBE
     kwargs:
       model: medium

MACE checkpoint from a local path:

.. code-block:: yaml

   my-mace-model:
     module: mace.calculators
     class_name: mace_mp
     device: auto
     trained_on_dispersion: false
     level_of_theory: PBE
     kwargs:
       model: /absolute/path/to/my_mace_checkpoint.model

Models with a specific head or task can pass that head in ``kwargs``:

.. code-block:: yaml

   mace-mh-1-omol:
     module: mace.calculators
     class_name: mace_mp
     device: auto
     trained_on_dispersion: true
     level_of_theory: ωB97M-V/def2-TZVPD
     kwargs:
       model: mh-1
       head: omol

   uma-s-1p1-omol:
     module: fairchem.core
     class_name: FAIRChemCalculator
     device: auto
     trained_on_dispersion: true
     level_of_theory: ωB97M-V/def2-TZVPD
     kwargs:
       model_name: uma-s-1p1
       task_name: omol

Supported model families
------------------------------

MACE entries use the generic ASE calculator wrapper. Common class names include
``mace_mp``, ``mace_off``, ``mace_omol`` and ``mace_polar``.

MACE-Polar foundation model:

.. code-block:: yaml

   mace-polar-1-m:
     module: mace.calculators
     class_name: mace_polar
     device: auto
     trained_on_dispersion: true
     level_of_theory: ωB97M-V
     kwargs:
       model: polar-1-m

ORB entries are routed to the dedicated ``OrbCalc`` wrapper by
``class_name: ORBCalculator``:

.. code-block:: yaml

   orb-v3-consv-inf-omat:
     module: orb_models.forcefield.inference.calculator
     class_name: ORBCalculator
     device: auto
     trained_on_dispersion: false
     level_of_theory: PBE
     kwargs:
       name: orb_v3_conservative_inf_omat

FairChem/UMA entries use the dedicated ``FAIRChemCalculator`` branch:

.. code-block:: yaml

   uma-s-1p1-omat:
     module: fairchem.core
     class_name: FAIRChemCalculator
     device: auto
     trained_on_dispersion: false
     level_of_theory: PBE
     kwargs:
       model_name: uma-s-1p1
       task_name: omat

``model_name`` and ``task_name`` are passed to fairchem's
``get_predict_unit`` and ``FAIRChemCalculator`` respectively. ``kwargs`` may
also set ``inference_settings``, the name of a fairchem inference preset
(``fairchem.core.units.mlip_unit.api.inference.NAME_TO_INFERENCE_SETTING``).
It defaults to ``batch``, which matches fairchem's default before 2.25. Use
``nitro`` to run with `UMA Nitro
<https://facebookresearch.github.io/fairchem/ase-calculator#default-mode-nitro>`_.
Nitro only supports float32, so ``precision="high"`` (or an ``overwrite_dtype``
of ``float64``) falls back to ``batch`` rather than fairchem's TF32 preset:

.. code-block:: yaml

   uma-s-1p2p1-omat:
     module: fairchem.core
     class_name: FAIRChemCalculator
     device: auto
     trained_on_dispersion: false
     level_of_theory: PBE
     kwargs:
       model_name: uma-s-1p2p1
       task_name: omat
       inference_settings: nitro

PET-MAD entries use UPET's ``UPETCalculator``:

.. code-block:: yaml

   pet-mad:
     module: upet.calculator
     class_name: UPETCalculator
     device: auto
     trained_on_dispersion: false
     level_of_theory: PBEsol
     kwargs:
       model: pet-mad-s
       version: 1.0.2
     dispersion_kwargs:
       xc: pbesol

DPA entries use the dedicated ``DpaCalc`` wrapper selected by DeePMD's ``DP``
class name and refer to checkpoints through DeePMD's packaged aliases:

.. code-block:: yaml

   dpa-3p3-1M-omat:
     module: deepmd.calculator
     class_name: DP
     datasets: [OpenLAM-v1, OMAT, MPtrj, OC20, OC22, ODAC23, SPICE2]
     trained_on_dispersion: false
     level_of_theory: PBE
     kwargs:
       model: DPA-3.3-1M
       head: Omat24

Here ``OpenLAM-v1`` is the umbrella pretraining collection, while familiar
constituents are also listed individually so their known domains and element
coverage remain visible. Its coverage entry is the verified union of its
constituent datasets, not the checkpoint's broader executable type map.

AceFF entries use TorchMD-Net's ``TMDNETCalculator`` and download checkpoints from
Hugging Face:

.. code-block:: yaml

   aceff-2p0:
     module: torchmdnet.calculators
     class_name: TMDNETCalculator
     datasets: null
     additional_supported_elements: ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
     device: auto
     trained_on_dispersion: true
     level_of_theory: ωB97M-V/def2-TZVPPD
     kwargs:
       repo_id: Acellera/AceFF-2.0
       filename: aceff_v2.0.ckpt
       revision: 67ad6a3b06ee9b44cfbac3bc32117dd6276e9122

AIMNet2, GRACE, SevenNet, MatterSim, Vivace and NequIP entries similarly select
their wrappers through ``class_name`` (``AIMNet2ASE``, ``grace_fm``,
``SevenNetCalculator``, ``MatterSimCalculator``, ``MLFFCalculator`` and
``NequIPCalculator`` respectively).

Other ASE-compatible MLIP calculators can usually be added by specifying their
``module``, ``class_name`` and constructor ``kwargs``. Any ``class_name`` that
does not match a dedicated branch falls through to the generic
``GenericASECalc`` wrapper, which imports ``class_name`` from ``module`` and
calls it with ``kwargs`` — enough when the calculator accepts the same common
arguments as the generic ML-PEG model wrapper.

Dependencies and extras
-----------------------

Model backends are optional dependencies, declared one extra per family in
``[project.optional-dependencies]`` in ``pyproject.toml``:

.. code-block:: toml

   [project.optional-dependencies]
   mynet = [
       "mynet == 1.2.3",
   ]

Pin the version, and add environment markers (e.g.
``; python_version >= '3.11'``) if the package does not support the full
``requires-python`` range. Backends with mutually incompatible requirements must
be declared in ``[tool.uv].conflicts`` so ``uv`` can resolve them into separate
environments:

.. code-block:: toml

   conflicts = [
       [
           { extra = "mynet" },
           { extra = "mace" },
       ],
   ]

Then regenerate the lockfile and install the new extra:

.. code-block:: bash

   uv lock
   uv sync --extra mynet --extra d3

Because conflicting extras cannot be installed together, a model's benchmarks
are typically run in a separate environment from other families.

Adding a new model family
-------------------------

For a completely new model family, or a calculator that needs special setup
logic (patching a dependency, mapping ``precision`` onto a non-standard dtype
argument, constructing a predictor before the calculator), add a wrapper in
``ml_peg/models/models.py``:

* Subclass ``GenericASECalc`` if the calculator can be imported and called as
  ``class_name(**kwargs)``, and you only need to adjust how precision is passed
  or run setup first (as ``UPETCalc`` and ``GraceCalc`` do).
* Subclass ``SumCalc`` directly if construction is bespoke (as ``OrbCalc``,
  ``FairChemCalc``, ``SevenNetCalc``, ``VivaceCalc`` and ``TorchMDNetCalc`` do). ``SumCalc``
  provides ``add_d3_calculator`` and the ``trained_on_dispersion`` /
  ``dispersion_kwargs`` fields that every model needs.

The wrapper must implement ``get_calculator(self, *, precision, **kwargs)``,
call ``check_precision(precision)``, map ``"low"``/``"high"`` onto the
calculator's dtype argument, let ``overwrite_dtype`` (stored as
``default_dtype``) override that mapping, and return a loaded ASE calculator.
Subclasses of ``GenericASECalc`` inherit ``default_dtype``, while ``SumCalc``
subclasses (e.g. ``OrbCalc``, ``FairChemCalc``) must declare it. Leave it out
only if the backend has no dtype argument to override, and note that in the
``get_calculator`` docstring.

Import the backend inside ``get_calculator`` rather than at module level, so
``models.py`` stays importable without the extra installed. Use
``import_calculator(self.module, self.class_name)`` rather than importing the
name directly, so the registry entry is what gets loaded and the two cannot
drift apart, and call ``check_kwargs`` on the configured ``kwargs`` before
building the calculator. Where a model is loaded in two stages, as for Orb and
UMA, ``split_kwargs`` routes the configured ``kwargs`` to the stage that accepts
each one. Optionally define an ``available`` property that reports whether the
backend can be loaded, using the same imports as ``get_calculator``.

Then route to it from ``load_models`` in ``ml_peg/models/get_models.py`` by
adding a ``case`` for the ``class_name`` used in the YAML:

.. code-block:: python

   case "MyNetCalculator":
       loaded_models[name] = MyNetCalc(
           module=cfg["module"],
           class_name=cfg["class_name"],
           device=cfg.get("device", "cpu"),
           default_dtype=cfg.get("overwrite_dtype", None),
           kwargs=cfg.get("kwargs", {}),
           trained_on_dispersion=cfg.get("trained_on_dispersion", False),
           dispersion_kwargs=cfg.get("dispersion_kwargs", {}),
       )

Pass every field the wrapper supports here — a field the wrapper accepts but
``load_models`` never forwards is ignored without any error.

A wrapper that needs a new top-level YAML key also needs that key adding to
``MODEL_KEYS`` in ``get_models.py``, which lists the keys a model may set.
Unrecognised keys are rejected, so the entry will not load until it is listed.

The YAML entry records the model configuration, while the Python wrapper defines
how ML-PEG constructs the calculator.

Checking a new entry
--------------------

After adding a model, run a small calculation first:

.. code-block:: bash

   ml_peg list models --models-file my_models.yml
   ml_peg calc --category molecular_crystal --test X23 --models-file my_models.yml --models my-mace-model

For DPA models, install the backend and exercise a small representative OMat
system with:

.. code-block:: bash

   uv sync --extra dpa
   ml_peg calc --category <category> --test <test> --models dpa-4-nano-omat

Check the loaded checkpoint's actual parameter or graph dtype as well as finite
energies, forces, and stress.

Analysis for the new model can then be added to the existing tables and plots,
without rerunning analysis for all other models, using ``--update``:

.. code-block:: bash

   ml_peg analyse --category molecular_crystal --test X23 --models my-mace-model --update

Saved results are only preserved for models defined in the models file used by the
run, so ``my_models.yml`` must define every model to be shown, not only the new one.
Add the new model to the default ``models.yml``, as in the command above, or copy
the existing entries into ``my_models.yml`` and pass ``--models-file my_models.yml``.

See :doc:`Running tests </developer_guide/running>` for details.

If loading fails, check that the optional dependency is installed, the
``module``/``class_name`` pair can be imported, local checkpoint paths are valid,
and the model's ``kwargs`` match the calculator API.

Configurations are validated as they are loaded, so mistakes are reported rather
than ignored:

* ``load_models`` rejects unrecognised top-level keys and ``dispersion_kwargs``,
  and requires ``module`` and ``class_name``.
* Each wrapper checks its ``kwargs`` against what the calculator accepts. Most
  calculators end in ``**kwargs``, which ASE stores without complaint, so a
  misnamed option would otherwise be ignored and the default used instead.

  Any genuinely valid argument can still be passed. As well as the calculator's
  own signature, the check accepts:

  * arguments of whatever the calculator forwards its ``**kwargs`` to, listed
    per ``class_name`` in ``FORWARDED_KWARGS`` in ``ml_peg/models/models.py``.
    This is how ``enable_cueq`` reaches ``MACECalculator`` through ``mace_mp``,
    and ``load_path`` reaches ``Potential.from_checkpoint`` through
    ``MatterSimCalculator``.
  * ASE class defaults, such as ``LennardJones``' ``epsilon``, and standard ASE
    arguments such as ``directory``.
  * arguments a calculator reads straight out of its own ``**kwargs``, so they
    appear in no signature, listed in ``PASSTHROUGH_KWARGS``. These are
    currently ``head`` and ``compute_atomic_stresses`` for MACE, and ``cutoff``
    for ``grace_fm``.

  If a valid argument is rejected, add it to whichever of those two tables
  fits: ``FORWARDED_KWARGS`` when another calculator declares the argument,
  ``PASSTHROUGH_KWARGS`` when nothing declares it.
