=================
Adding benchmarks
=================

This guide will break down the process of adding a new benchmark into several steps:

1. :ref:`metrics`
2. :ref:`calculations`
3. :ref:`analysis`
4. :ref:`dash`
5. :ref:`benchmark-credits`


Please ensure you use the appropriate issue and pull request templates when
contributing a new benchmark. Full examples can be found by filtering by the
`example benchmark addition <https://github.com/ddmms/ml-peg/issues?q=label%3A%22example%20benchmark%20addition%22>`_
label.

A Jupyter Notebook tutorial introducing this process interactively can also be found in
the `Python tutorials <https://github.com/ddmms/ml-peg/tree/main/docs/source/tutorials/python>`_
documentation directory.

.. _metrics:

Identifying metrics
-------------------

Having selected an application/system/property of interest to test,
the first step is to identify quantifiable metrics of performance.

Often, this will be a comparison to a reference value, such as
the error with respect to DFT predictions of energies.

.. note::

    In future, we expect to support user-selection of error metrics,
    e.g. MAE, RMSE, or higher-order errors.


Reference data may also include experimental data, or higher-accuracy theoretical predictions,
e.g. CCSD(T).

Each metric in ``metrics.yml`` must declare its reference method in ``level_of_theory``.
Use ``Reference-free`` for metrics evaluated without external reference data.
For a new method, follow the :doc:`registration instructions </developer_guide/levels_of_theory>`.

The app compares the reference method against the ``level_of_theory`` set in ``models.yml`` for each
MLIP, flagging mismatches using the traffic light system. An exact string match is required.

Each metric must also define ``good``, ``bad``, ``unit``, and ``tooltip``. A ``weight`` may also
be set to control the metric's contribution to the benchmark score, which defaults to 1 if omitted.
Choose the ``good`` and ``bad`` thresholds based on scientific considerations rather than the
range of scores produced by the current models. Typically, ``good`` is an error below which
further improvement offers little benefit, such as the uncertainty of the reference method.
The ``bad`` threshold marks an error at which a prediction is no longer useful and may even give
incorrect qualitative trends. It is valid for every current model to receive a low score if none
meet these criteria.

.. warning::

    Use the standard strings defined in :doc:`Levels of theory </developer_guide/levels_of_theory>`.
    A typo or inconsistent capitalisation (e.g. ``experiment`` instead of ``Experimental``) will
    cause incorrect warnings.

In some cases, metrics may also encode correct behaviour without a specific reference,
such as by quantifying features of a known distribution (curvature, minima, etc.),
or quantifying the stability of a simulation.


.. _benchmark-credits:

Recording citations and contributor credit
------------------------------------------

Every benchmark needs a ``citations.yml`` beside its ``calc_*.py``:

.. code-block:: yaml

    implementers:          # who wrote the ML-PEG benchmark implementation
      - name: A. Implementer
        github: aimplementer
        email: aimplementer@example.org  # optional

    contributors:          # other substantive contributions to the benchmark
      - name: A. Contributor
        github: acontributor
        email: acontributor@example.org  # optional

    citations:             # what a user of this benchmark must cite
      - bibtex_key: Author2025Benchmark
        role: benchmark_method

``github`` and ``email`` are optional for both credit groups. Use a GitHub handle
and a plain email address, such as ``name@example.org``, rather than a profile
URL or ``mailto:`` URL. Either contact field may be omitted or ``null``. Email
contacts appear as links in the app and beside names in the terminal citation guidance.

``implementers`` lists the people who wrote the ML-PEG calculation, analysis, or
app implementation. ``contributors`` lists other substantive contributions,
such as benchmark design, input-data preparation, scientific validation, or
review that materially shaped the benchmark. Credit the author of an earlier
implementation as a contributor when someone else adapted it for ML-PEG.
List a person once, under ``implementers`` if they also made other contributions.
Use the original pull requests and their commits to check these roles; the latest
person to edit a file is not necessarily its original implementer. Routine
maintenance does not automatically make someone a benchmark contributor.

Published authors belong in the BibTeX record's ``author`` field, in publication
order (or the YAML ``authors`` list when no BibTeX is available). Implementers and contributors may also be authors of the cited work, but
these credits do not replace its citation. Leave unknown implementers or
references as empty lists until verified; an empty list does not claim that the
benchmark was devised for ML-PEG. An empty ``contributors`` list simply means no
additional contributors have been recorded.

Add an optional ``detail`` string to describe how the benchmark uses a source:

.. code-block:: yaml

    - bibtex_key: Author2025Data
      role: reference_data
      detail: PBE

This displays as ``(reference data, PBE)`` in the app and terminal guidance.
Use short descriptions such as ``Experiment`` or ``DFT-D3``. The field works with
any role, may be omitted or ``null``, and does not alter the exported BibTeX.

``role`` can be one of:

- ``benchmark_method``: the paper defining the benchmark protocol.
- ``inspired_by``: work the benchmark builds on rather than is taken from.
- ``reference_data``: the source of the reference dataset.
- ``reference_method``: the method used to calculate the reference values.
- ``upstream_test_suite``: the test suite the benchmark was adapted from.

Registered source test suites (``type: test_suite``) are added automatically to a
benchmark's references using its test suite tags. An existing reference with the
same key, title, or DOI/URL is kept instead of adding a duplicate. Paper tags are
not added automatically. Record their references explicitly in ``citations.yml``.

Add the supplied BibTeX entry to ``ml_peg/citations/references.bib`` and set
``bibtex_key`` to its entry key. Title, authors, year, DOI and URL are read from
that record, so only ``bibtex_key`` and ``role`` are required. Explicit YAML
fields override the BibTeX values, including ``null`` for optional fields.
An optional ``key`` overrides the citation's identifier, which otherwise uses
``bibtex_key``. Unknown BibTeX keys produce a metadata error.

References without BibTeX still require ``key``, ``title``, ``authors`` and
``role`` in YAML, with optional ``year``, ``doi`` and ``url``.

The app offers a copyable BibTeX preview and
``.bib`` download for each benchmark, plus downloads for categories, source
test suites, and the whole site. Group downloads ignore model and element filters
and deduplicate shared references. Missing BibTeX is listed explicitly and is
not generated from the display metadata. Source test suites can select their own
record with ``bibtex_key`` in ``ml_peg/app/utils/test_suites.yml``.

``year``, ``doi``, and ``url`` may be ``null``. A DOI takes precedence over a URL
when both are supplied.

``ml_peg calc`` prints what to cite for the benchmarks that ran, just like in
your favourite DFT code.


.. _calculations:

Running Calculations
--------------------

1. Create a new directory in ``ml_peg/calcs/[category]`` with a short, unique benchmark name.

2. Write a script that will run the MLIP calculations of interest for each model being tested.

The file should be named ``calc_[benchmark_name].py``,
and placed in ``ml_peg/calcs/[category]/[benchmark_name]``.

For consistency, write output files to
``ml_peg/calcs/[category]/[benchmark_name]/outputs``. Download input data at runtime rather than
committing it to the code repository.

Before implementing the calculation, check the following project conventions:

* Select the calculator precision explicitly. Static calculations, geometry optimisations, NEBs,
  and phonons normally use ``precision="high"`` and long molecular dynamics normally uses
  ``precision="low"`` unless another choice is justified.
* Before evaluating a structure, ensure ``atoms.info["charge"]`` and
  ``atoms.info["spin"]`` (spin multiplicity) are set as integers. For inputs known to be neutral
  singlets, simply assign ``atoms.info["charge"] = 0`` and ``atoms.info["spin"] = 1``. Otherwise,
  preserve the physically meaningful values supplied by the input.
* Catch failures for each independent structure, trajectory, or property, emit a warning with
  useful model/system context, and store ``NaN`` or explicit failure metadata so the remaining
  systems can still run. Bound iterative calculations and record convergence from the optimiser or
  dynamics state.
* Save raw model outputs and useful structures or trajectories under ``outputs/[model]`` in a
  standard ASE format. Retain the component quantities needed to reproduce derived observables.
  Calculate derived properties and metrics during analysis rather than in the calculation script.
* Download all input data inside the test or run function. Store it in the ML-PEG S3 bucket and use
  ``download_s3_data`` by default. Use ``download_github_data`` only when needed, and pin GitHub
  data to an immutable release or commit. See :doc:`Data </developer_guide/data>` for both helpers.
* Apply a D3 correction when it is consistent with the reference protocol.
* Mark expensive tests with ``@pytest.mark.slow`` or ``@pytest.mark.very_slow``, add progress
  reporting for long loops, and document a rough GPU runtime using a representative model, for
  example ``mace-mp-0a``, and named hardware.

Calculations and analyses should also follow the failure and mock-calculator guidance in
:doc:`Element filtering </developer_guide/filter>`.

The test contained in this file may be runnable as a standalone script,
but it should also be possible to run with ``pytest``, e.g.:

.. code-block:: bash

    pytest -v -s ml_peg/calcs/[category]/[benchmark_name]/calc_[benchmark_name].py


.. note::

    The ``-s`` stops ``pytest`` intercepting stdout, so ``print`` statements are
    printed to the console.


``pytest`` will run any functions beginning with ``test_``, enabling multiple types
of calculation to be defined, discovered, and run within the same benchmark.

Future examples will also demonstrate the use of ``fixtures``, which allow calculations such as
relaxation to be reused by multiple tests within the module.

Current examples are implemented with two alternative approaches:

a. Defining a script that iterates over models (recommended)
++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

For consistency, we use similar model definitions as ``mlipx``. Models from
``ml_peg/models/models.yml`` can be loaded using the ``load_models`` function, while
``current_models`` allows a subset of those to be used for calculations, including
through a command-line input, ``--models``, to ``pytest``, or to ``ml_peg calc``.

The ``get_calculator`` function should be used to load the ASE ``Calculator`` that can
be attached to an ``Atoms`` object. This requires setting the ``precision`` argument,
taking values of either "low" or "high", corresponding to float32 and float64 in most
cases, respectively. For static calculations, "high" precision is highly recommended,
while "low" precision is recommended for molecular dynamics simulations.

Details about model definitions and loading are described in more detail in
:doc:`Adding models </developer_guide/add_models>`.

Using ``pytest`` `parametrisation <https://docs.pytest.org/en/stable/example/parametrize.html>`_,
the same calculation is run for each model name-model pair:

.. note::

    Some imports are not included in the following example for simplicity.


.. code-block:: python3

    from ml_peg.calcs.utils.utils import download_s3_data
    from ml_peg.models.get_models import load_models
    from ml_peg.models import current_models

    MODELS = load_models(current_models)
    OUT_PATH = Path(__file__).parent / "outputs"

    # Bumped when a change here would change the results produced
    CALC_VERSION = 1


    @pytest.mark.parametrize("mlip", MODELS.items())
    def test_benchmark(mlip: tuple[str, Any]) -> None:
        """
        Run calculations required for lithium diffusion along path B.

        Parameters
        ----------
        mlip
            Name of model use and model to get calculator.
        """
        model_name, model = mlip
        calc = model.get_calculator(precision="high")

        data_path = (
            download_s3_data(
                key="inputs/[category]/[benchmark_name]/[benchmark_name].zip",
                filename="[benchmark_name].zip",
            )
            / "[benchmark_name]"
        )
        struct = read(data_path / "struct.xyz")
        struct.info["charge"] = 0
        struct.info["spin"] = 1
        struct.calc = calc

        try:
            struct.info["pred_energy"] = struct.get_potential_energy()
        except Exception as exc:
            warn(f"Error calculating {model_name}: {exc}", stacklevel=2)
            struct.info["pred_energy"] = np.nan

        write_dir = OUT_PATH / model_name
        write_dir.mkdir(parents=True, exist_ok=True)
        write(write_dir / "struct.extxyz", struct)


.. note::

    Every benchmark must declare ``CALC_VERSION``. Following this template, nothing
    else is needed for the calculation to be logged. See :ref:`run-logging`.


.. _custom-cli-options:

Custom command line options
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A benchmark too large to run in one go may take a command line option selecting
which part to run, such as ``--system-id`` for a single system of many. Register
it with ``pytest_addoption`` in a ``conftest.py`` beside the calculation.

**An option that selects which calculation runs must be parametrised, not read
through a fixture.** Each calculation is logged under the test that ran it, so an
option reaching the test as a fixture value is invisible to the log: every system
is recorded as the same calculation, the last to run overwrites the rest, and
``--skip-completed`` skips systems that were never attempted.

Use ``pytest_generate_tests`` to turn the option into a parameter, which is
recorded with the run and appears in the test's id:

.. code-block:: python3

    def pytest_addoption(parser: pytest.Parser) -> None:
        """
        Register the benchmark's CLI options.

        Parameters
        ----------
        parser
            Pytest argument parser.
        """
        parser.addoption("--system-id", action="store", default=0, type=int)


    def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
        """
        Parametrise over the system requested, so each is logged separately.

        Parameters
        ----------
        metafunc
            Test being collected.
        """
        if "system_id" in metafunc.fixturenames:
            metafunc.parametrize(
                "system_id", [metafunc.config.getoption("--system-id")]
            )

The test then takes ``system_id`` as an ordinary parameter, and no fixture is
needed.

Parametrise an option only if it **selects** a calculation, which in practice
means it has a known, enumerable set of valid values: a system index, a polymer
identifier, a temperature. An option that only **tunes** how a calculation runs,
such as a debugging knob shortening a trajectory, has no such set and should be
left as a fixture. Parametrising one would make every change to it look like a
different calculation. Instead, name it in ``LOGGED_OPTIONS`` in the calculation
module, so its value is recorded in the run log, and ``--skip-completed`` only
skips a run made with the same value:

.. code-block:: python3

    LOGGED_OPTIONS = ("--time-prefactor",)

Prefer bumping ``CALC_VERSION`` if a tuning option ever becomes part of the
protocol.

.. note::

    Options are registered globally by ``pytest``, so two benchmarks sharing an
    option name share its registration. Guard ``addoption`` with
    ``try``/``except ValueError`` where a name is already used elsewhere.


b. Defining a ``ZnTrack`` node to run via ``mlipx``
+++++++++++++++++++++++++++++++++++++++++++++++++++

The process of running these is largely as
`described by mlipx <https://mlipx.readthedocs.io/en/latest/quickstart/cli.html>`_,
including running ``dvc init`` in ``ml_peg/calcs/[category]/[benchmark_name]``.

.. note::

    In general, this would also require running ``git init``,
    but the repository should already be tracked by git.


In this example, we create the ``NewBenchmark`` node,
which defines a ``run`` function to perform the calculation using each model,
which ``mlipx`` automatically sets via the zntrack.deps().

``mlipx`` also sets ``model_name`` via ``zntrack.params()``, which
we use to differentiate the output files.

dvc runs each node in a subprocess, so ``run`` must log itself with ``log_run``
(see :ref:`run-logging`).

We also define ``test_new_benchmark``, which enables this benchmark to be automatically
run identified and run using ``pytest``.

.. note::

    Some imports are not included in the following example for simplicity.


.. code-block:: python3

    S3_KEY = "inputs/[category]/[benchmark_name]/[benchmark_name].zip"
    S3_FILENAME = "[benchmark_name].zip"

    # Local directory to store output data
    OUT_PATH = Path(__file__).parent / "outputs"

    # Bumped when a change here would change the results produced
    CALC_VERSION = 1

    # New benchmark node
    class NewBenchmark(zntrack.Node):
        """New benchmark."""

        model: NodeWithCalculator = zntrack.deps()
        model_name: str = zntrack.params()

        def run(self):
            """Run new benchmark."""
            # Logged here, as dvc runs nodes in a subprocess pytest cannot see
            with log_run(OUT_PATH, self.model_name):
                # Read in data and attach calculator
                calc = self.model.get_calculator(precision="high")
                data_path = (
                    download_s3_data(key=S3_KEY, filename=S3_FILENAME)
                    / "[benchmark_name]"
                )
                struct = read(data_path / "struct.xyz")
                struct.info["charge"] = 0
                struct.info["spin"] = 1
                struct.calc = calc

                # Run calculation
                try:
                    struct.info["pred_energy"] = struct.get_potential_energy()
                except Exception as exc:
                    warn(f"Error calculating {self.model_name}: {exc}", stacklevel=2)
                    struct.info["pred_energy"] = np.nan

                write_dir = OUT_PATH / self.model_name
                write_dir.mkdir(parents=True, exist_ok=True)
                write(write_dir / "struct.extxyz", struct)


    def build_project(repro: bool = False) -> None:
        """
        Build mlipx project.

        Parameters
        ----------
        repro
            Whether to call dvc repro -f after building.
        """
        project = mlipx.Project()
        benchmark_node_dict = {}

        for model_name, model in MODELS.items():
            with project.group(model_name):
                benchmark = NewBenchmark(
                    model=model,
                    model_name=model_name,
                )
                benchmark_node_dict[model_name] = benchmark

        if repro:
            with chdir(Path(__file__).parent):
                project.repro(build=True, force=True)
        else:
            project.build()


    def test_new_benchmark():
        """Run new benchmark via pytest."""
        build_project(repro=True)


.. _run-logging:

Run logging
+++++++++++

Each calculation is logged per model, recording whether it completed, failed, or
was interrupted. ``ml_peg status``, ``--skip-completed``, analysis and the app all
read these logs (see :doc:`cli`). Logging is automatic, with nothing to call, for
a calculation that:

* is a ``test_`` function in ``ml_peg/calcs/[category]/[benchmark_name]/calc_[benchmark_name].py``;
* declares ``CALC_VERSION`` at module level;
* is parametrised over models as ``mlip`` (a ``(name, model)`` pair) or ``model_name``;
* writes each model's results under ``OUT_PATH/[model]``, where ``OUT_PATH`` is a
  module-level variable defaulting to ``outputs`` beside the script.

Each test function and set of parameters is logged as a separate case. A test that
raises is logged as failed, and its model is left out of analysis, so let a failure
affecting the whole model raise. Failures of individual structures should be caught
and warned about, as described above. They are counted in the log, and the model
is still scored. Do not call ``pytest.skip`` to report a failure, as it is logged as
skipped.

A calculation can differ from this. Each difference only needs the change listed
below:

.. list-table::
    :header-rows: 1
    :widths: 40 60

    * - If the calculation...
      - then...
    * - loops over models within one test, including via ``mlipx``
      - wrap each model's calculation in ``with log_run(OUT_PATH, model_name):``,
        from ``ml_peg.calcs.utils.run_log``. ``--skip-completed`` cannot skip these.
    * - names its model parameter something else
      - rename it to ``mlip`` or ``model_name``, or it is not logged.
    * - writes results somewhere other than ``OUT_PATH/[model]``
      - list the directories holding each model's results in ``RESULT_PATHS``, and
        pass the directory holding the logs to ``completed_models`` as
        ``log_path`` in the analysis.
    * - takes a command line option selecting which part to run
      - parametrise it (see :ref:`custom-cli-options`).
    * - takes a command line option tuning how it runs
      - name it in ``LOGGED_OPTIONS`` (see :ref:`custom-cli-options`).
    * - does per-model work in a shared, e.g. module-scoped, fixture
      - expect its warnings and failures to be logged against whichever case first
        uses it. Prefer doing per-model work within the test.

In the analysis, ``build_table`` reads the logs from the module's ``CALC_PATH``. A
table built in a shared helper must pass ``calc_path`` instead.


.. _analysis:

Analysing Calculations
----------------------

The output files created by :ref:`calculations` must then be analysed to calculate the metrics
as planned in :ref:`metrics`.

Analysis must tolerate models that were not run and individual calculations that failed. A failed
required result should normally propagate to the aggregate metric as ``NaN``. Do not replace
failed values with zero or silently remove them and score only the successful subset, as this
rewards a model for failing difficult systems. Reference data should be loaded once and
independently of which model happens to have an output directory.

Two helpers in ``ml_peg.analysis.utils.run_log`` implement this, using the run log described in
:ref:`calc-version`:

.. code-block:: python3

    from ml_peg.analysis.utils.run_log import completed_models, reference_path

    # References come from the same calculation as the system names
    ref_dir = reference_path(CALC_PATH)
    for system in SYSTEMS:
        results["ref"].append(read(ref_dir / f"{system}.xyz").info["ref_energy"])

    for model_name in completed_models(CALC_PATH, MODELS):
        for system in SYSTEMS:
            struct_path = CALC_PATH / model_name / f"{system}.xyz"

            # Placeholders keep predictions aligned with their references
            if not struct_path.exists():
                results[model_name].append(float("nan"))
                continue
            ...

``reference_path`` returns the directory holding the reference values, taken from the ``mock``
calculation, which evaluates every structure. If it was never run the analysis skips, as it does
when ``get_struct_info`` finds no structures, and it skips too if ``mock`` ran but did not
complete, or its results are stale. Do not instead loop over models until one is found with a
full set of outputs, as that leaves the analysis silently without references when none is
complete.

The analysis does not count the structures it expects, which a benchmark reading whatever its
dataset provides often cannot know. It relies instead on ``mock`` being logged as completed under
the current protocol version: metrics are computed over whichever structures the references
cover, so a partial reference set would score every model over that subset and report a plausible
number. Comparing models cannot detect this when they are all missing the same structures, which
is why the reference calculation's own log decides it.

``completed_models`` returns the models worth reading, leaving out those whose calculations
failed or were interrupted, since partial results cannot give a valid score. The app reports
those models and the reason for their state, so they are not lost by being left out here. Keep
per-file placeholders inside the loop: they stand in for files a model is missing, keeping its
predictions aligned with the references, which is a different thing from a model with no results
at all.

In principle, the exact form of this is flexible, as long as the outputs can be assembled as
required in :ref:`dash` to build the new application tab.

However, we strongly recommend following the template described below, which enables automated
creation of tables and scatter plots, as well as placing structures to be visualised in an
appropriate directory to be accessed by the app.

As with the script created in :ref:`calculations`, we create a new file to be run by ``pytest``,
containing a function beginning with ``test_`` to launch the analysis.

In this case, we name the file
``ml_peg/analysis/[category]/[benchmark_name]/analyse_[benchmark_name].py``,
such that it can be run using:

.. code-block:: bash

    pytest -v -s ml_peg/analysis/[category]/[benchmark_name]/analyse_[benchmark_name].py


In order to automatically generate the components for our application, we will make use
of decorators, such as ``@build_table`` and ``@plot_parity``, which use the value
returned by the function, in combination with any parameters set for the decorator.
This therefore requires the values returned by decorated functions to be of a
particular form.

For ``@build_table``, the value returned should be of the form:

.. code-block:: python3

    {
        "metric_1": {"model_1": value_1, "model_2": value_2, ...},
        "metric_2": {"model_1": value_3, "model_2": value_4, ...},
        ...
    }

This will generate a table with columns for each metric, as well as "MLIP" and "Score"
columns. Tooltips for each column header can also be set by the decorator, as well as
the location to save the JSON file to be loaded when building the app, which typically
would be placed in ``ml_peg/app/data/[category]/[benchmark_name]``.

Every benchmark should have at least one of these tables, which includes
the score for each metric, and allowing the table to calculate an overall score for the
benchmark, and so often this decorated function is called as a fixture by the ``test_``
function.

Benchmarks may also include other tables, which can be built similarly, although
currently the scores from these cannot be straightforwardly combined into an overall
table.

For ``@plot_parity``, the value returned should be of the form:

.. code-block:: python3

    {
        "ref": ref_values_list,
        "model_1": model_1_values_list,
        "model_2": model_2_values_list,
        ...
    }


This will generate a scatter plot of reference value against model value for each model,
as well as a dashed line representing ``y=x``. Additional options can be set to specify
the plot title, axes labels, and hover data. Error bars can also be added, as described in
:ref:`uncertainties`.

Hover data will always include x and y values, but additional labels for each point are set
via a dictionary of label names and lists of labels (corresponding to the same data points as
``ref_values_list`` etc.):

.. code-block:: python3

    {
        "label_1": label_1_list,
        "label_2": label_2_list,
        ...
    }


Typically, functions like this that generate plots would also be fixtures that are passed to
another function, which performs the aggregation needed to then pass the metric's value
to the function that generates the table for all metrics.

For non-parity scatter plots, ``@plot_scatter`` takes a dictionary mapping each trace
name (``"ref"`` or a model name) to a pair of x and y value lists.

While not essential, we can also make use of the ``@pytest.fixture`` decorator,
which allows the value returned by a function to be used directly as a parameter
for other functions.

If your benchmark contains structures to be visualised, or images to be loaded, these
should be saved to ``ml_peg/app/data/[category]/[benchmark_name]``, as they must
be added as ``assets`` to be loaded into the app.

All data needed by the app should be produced during analysis. App imports should not read directly
from calculation outputs or perform scientific analysis. Reuse the existing ``plot_from_*`` and
``struct_from_*`` callback helpers where possible. Keep plot values, hover labels, filenames, and
structures in the same deterministic order. Ensure a clicked model trace displays that model's
structure when geometries are model-dependent.

Absolute paths to ``ml_peg/app`` and ``ml_peg/calcs`` can be imported for
convenience.

Similarly to running calculations, we use imports from ``ml_peg.models`` to get the
model names that analysis will be run for. By default, this means all model names
defined in ``ml_peg/models/models.yml`` will be used, but when using ``pytest`` or our
CLI (``ml_peg analyse``), a subset can be used using the ``--models`` option.

In order to facilitate element filtering, it is also essential that the elemental
compositions of the systems involved in the benchmark are saved during analysis. Please
refer to :doc:`element filtering </developer_guide/filter>` for more details.

.. note::

    Some imports are not included in the following example for simplicity.


.. code-block:: python3

    from ml_peg.analysis.utils.decorators import build_table, plot_parity
    from ml_peg.analysis.utils.utils import mae
    from ml_peg.app import APP_ROOT
    from ml_peg.calcs import CALCS_ROOT
    from ml_peg.models.get_models import get_model_names
    from ml_peg.models import current_models

    MODELS = get_model_names(current_models)
    CALC_PATH = CALCS_ROOT / [category] / [benchmark_name] / "outputs"
    OUT_PATH = APP_ROOT / "data" / [category] / [benchmark_name]

    REF_VALUES = {"path_b": 0.27, "path_c": 2.5}

    INFO = get_struct_info(
        calc_path=CALC_PATH,
        glob_pattern="structs.xyz",
        index=":",
        write_info=True,
        info_keys=["label"],
        write_structs=True,
        out_path=OUT_PATH,
        include_filenames=True,
    )

    @pytest.fixture
    @plot_parity(
        filename=OUT_PATH / "figure_energies.json",
        title="Relative energies",
        x_label="Reference energy / eV",
        y_label="Predicted energy / eV",
        hoverdata={
            "Labels": INFO["label"],
        },
    )
    def energies() -> dict[str, list]:
        """
        Get energies for all structures.

        Returns
        -------
        dict[str, list]
            Dictionary of all reference and predicted relative energies.
        """
        results = {"ref": []} | {mlip: [] for mlip in MODELS}
        for model_name in MODELS:
            output_file = CALC_PATH / model_name / "structs.xyz"
            # Skip models that were not run
            if not output_file.exists():
                continue
            structs = read(output_file, index=":")

            results[model_name] = [struct.get_potential_energy() for struct in structs]

            # Store reference once, from whichever model has outputs
            if not results["ref"]:
                results["ref"] = [struct.info["ref_energy"] for struct in structs]

                # Write structures for app
                structs_dir = OUT_PATH / model_name
                structs_dir.mkdir(parents=True, exist_ok=True)
                write(structs_dir / "structs.xyz", structs)

        # Keep missing models in the results as NaN
        for model_name in MODELS:
            if not results[model_name]:
                results[model_name] = [np.nan] * len(results["ref"])

        return results


    @pytest.fixture
    def metric_1(energies: dict[str, list]) -> dict[str, float]:
        """
        Get metric 1.

        Parameters
        ----------
        energies
            Reference and predicted energies for all structures.

        Returns
        -------
        dict[str, float]
            Dictionary of metric 1 values for each model.
        """
        results = {}
        for model_name in MODELS:
            results[model_name] = mae(energies["ref"], energies[model_name])

        return results


    @pytest.fixture
    def metric_2() -> dict[str, float]:
        """
        Get metric 2.

        Returns
        -------
        dict[str, float]
            Dictionary of metric 2 values for each model.
        """
        results = {}
        for model_name in MODELS:
            structs = read(CALC_PATH / model_name / "structs.xyz", index=":")
            results[model_name] = mae(
                pred_properties, [struct.info["property"] for struct in structs]
            )

        return results


    @pytest.fixture
    @build_table(
        filename=OUT_PATH / "new_benchmark_metrics_table.json",
        metric_tooltips={
            "Model": "Name of the model",
            "Metric 1": "Description for metric 1 (units)",
            "Metric 2": "Description for metric 2 (units)",
        },
    )
    def metrics(
        metric_1: dict[str, float], metric_2: dict[str, float]
    ) -> dict[str, dict]:
        """
        Get all new benchmark metrics.

        Parameters
        ----------
        metric_1
            Metric 1 value for all models.
        metric_2
            Metric 2 value for all models.

        Returns
        -------
        dict[str, dict]
            Metric names and values for all models.
        """
        return {
            "Metric 1": metric_1,
            "Metric 2": metric_2,
        }


    def test_new_benchmark(metrics: dict[str, dict]) -> None:
        """
        Run new benchmark analysis.

        Parameters
        ----------
        metrics
            All new benchmark metric names and dictionary of values for each model.
        """
        return


.. _uncertainties:

Uncertainties for time-averaged observables
+++++++++++++++++++++++++++++++++++++++++++

For observables averaged over an MD trajectory, ``estimate_mean`` (in
``ml_peg.analysis.utils.timeseries``) returns the mean of an equilibrated series with its
autocorrelation-corrected 95 % confidence interval (``ci_95``), and ``bootstrap_metric``
propagates these to a metric, returning a ``MetricEstimate`` that can replace a float in
the dictionary passed to ``@build_table``. Confidence intervals are then shown in the
table tooltips and CSV downloads, without affecting scores. Failed runs should be passed
to ``bootstrap_metric`` as ``None``. Error bar half-widths can be plotted by returning
``"pred_err"`` (per model) and ``"ref_err"`` from ``@plot_parity``, or ``"x_err"`` and
``"y_err"`` (per trace) from ``@plot_scatter``. See the water density benchmark for an
example.


.. _dash:

Build Dash components
---------------------

Any tables and figures to be added to the app should have been created and saved by
running the test defined in :ref:`analysis`.

The final step is to assemble these, by defining a ``layout``, and set up any required
interactivity, by defining ``callback`` functions, for the Dash application.

Building those components and their interactivity should become increasingly automated,
but less standard plots/interactions will need setting up.

For now, please contact us to help with this process.

Test suite credit and custom group tags
+++++++++++++++++++++++++++++++++++++++

If a benchmark comes from an external benchmarking test suite (for example, MLIP Audit),
or you want to group benchmarks by a custom category (such as those involved in a
paper), you can add a test suite credit tag as follows:

1. Add/update the test suite entry in ``ml_peg/app/utils/test_suites.yml``.

.. code-block:: yaml

    mlip_audit:
    label: MLIP Audit
    color: "#1d4ed8"
    text_color: "#ffffff"
    url: "https://huggingface.co/spaces/InstaDeepAI/mlipaudit-leaderboard"
    logo: "https://raw.githubusercontent.com/instadeepai/mlipaudit/mlpeg-migration/InstaDeep_Logo.png"

2. Set ``test_suite_ids`` in the benchmark app constructor. This accepts either a
   single test suite identifier or a sequence of them, so a benchmark can belong to
   multiple test suites at once.

   The app constructor also provides a ``include_ml_peg`` parameter. This is ``True``
   by default, which automatically adds the built-in ``ml_peg`` tag to benchmarks, so
   ``test_suite_ids`` only needs to list *additional* or *alternative* test suites. If
   you want to omit this tag, set ``include_ml_peg=False``.

   For example:

.. code-block:: python3

    # MLIP Audit only
    return SomeBenchmarkApp(
        name="SomeBenchmark",
        ...,
        test_suite_ids="mlip_audit",
        include_ml_peg=False,
    )


    # MLIP Audit and the MACE Multihead paper
    return SomeBenchmarkApp(
        name="SomeBenchmark",
        ...,
        test_suite_ids=["mlip_audit", "mace-multihead"],
        include_ml_peg=False,
    )

    # ML-PEG (added by default) and the MACE Multihead paper
    return SomeBenchmarkApp(
        name="SomeBenchmark",
        ...,
        test_suite_ids="mace-multihead",
    )

That is all that is required. The benchmark header shows one badge per test suite,
and the additional test suite pages for non-default test suites are populated
automatically from this metadata.

Test suite sections group matching benchmarks by category, omit the category
summary table, and reuse the same benchmark tables and controls. Updating
weights or thresholds there therefore updates the same benchmark views shown in
the category pages.

The ``logo`` field is optional. It can point to a remote image URL or a local
Dash asset path such as ``/assets/test_suites/my_test_suite_logo.png``. Use a
browser-supported image format such as ``.svg``, ``.png``, or ``.jpg``/``.jpeg``.
``.pdf`` is not supported. For best results, use a square logo image.
