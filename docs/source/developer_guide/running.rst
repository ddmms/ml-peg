=============
Running tests
=============

This guide will break down how to run calculations, analysis, and the interactive
application.


Calculations
------------

All calculations can be launched using our ``ml_peg calc`` command-line command.

Help for this command can be found by running ``ml_peg calc --help``:

.. code-block:: bash

    Usage: ml_peg calc [OPTIONS]

    Run calculations

    ╭─ Options ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
    │ --models                                 TEXT  Comma-separated models to run calculations on. Default is all models.      │
    │ --category                               TEXT  Category to run calculations for. Default is all categories. [default: *]  │
    │ --test                                   TEXT  Test to run calculations for. Default is all tests. [default: *]           │
    │ --run-slow         --no-run-slow               Whether to run calculations labelled slow.                                 │
    │                                                [default: no-run-slow]                                                     │
    │ --run-very-slow    --no-run-very-slow          Whether to run calculations labelled very slow.                            │
    │                                                [default: no-run-very-slow]                                                │
    │ --run-multi-day    --no-run-multi-day          Whether to run calculations labelled multi-day.                            │
    │                                                [default: no-run-multi-day]                                                │
    │ --verbose          --no-verbose                Whether to run pytest with verbose and stdout printed. [default: verbose]  │
    │ --help                                         Show this message and exit.                                                │
    ╰───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯


``ml_peg calc`` launches calculations using ``pytest``, and will automatically
discover and run each test, handle intermediate errors, and control which tests are
run based on our
`custom markers <https://docs.pytest.org/en/7.1.x/example/markers.html>`_.

For example, to run the ``S24`` test in the ``surfaces`` category, with the
``mace-mp-0b3`` model, you could run:

.. code-block:: bash

    ml_peg calc --category surfaces --test S24 --models mace-mp-0b3


This is effectively equivalent to:

.. code-block:: bash

    .. code-block:: bash

    pytest -vvv ml_peg/calcs/surfaces/S24/calc_S24.py --models mace-mp-0b3


Import failures and environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Import failures show the Python executable in use and a reminder to run
``uv sync --extra <model-extra>``. They can indicate missing dependencies or
incompatible package versions.
For tests using D3, install both extras together:
``uv sync --extra <model-extra> --extra d3``.


Speed markers
~~~~~~~~~~~~~

Every benchmark carries one of five speed markers, describing roughly how long
its calculations take per model on a GPU:

.. list-table::
   :header-rows: 1

   * - Marker
     - Runtime
   * - ``fast``
     - Seconds to minutes
   * - ``medium``
     - Tens of minutes
   * - ``slow``
     - Hours
   * - ``very_slow``
     - 10 hours to a day
   * - ``multi_day``
     - Multiple GPU days

By default only ``fast`` and ``medium`` benchmarks run. Add ``--run-slow`` to
include ``slow`` ones, ``--run-very-slow`` to include ``very_slow`` ones, and
``--run-multi-day`` to include ``multi_day`` ones.

To run a single tier rather than adding to the default selection, use pytest's
marker expression option, for example ``-m fast`` or ``-m medium``.

The markers are also the source of the speed badge shown next to each benchmark
in the app. Where a benchmark has tests at more than one level, the badge shows
the slowest, since that reflects the cost of running the whole benchmark.


Inspecting runtimes
~~~~~~~~~~~~~~~~~~~

Use pytest's built-in ``--durations`` option to inspect benchmark runtimes:

.. code-block:: bash

    ml_peg calc \
        --category <category> \
        --test <benchmark> \
        --models mace-mp-0a \
        --durations=0

Maintainer reference measurements are recorded manually in
``ml_peg/analysis/utils/runtimes.yml``.


Analysis
--------

Similarly to calculations, analysis can be launched using our ``ml_peg analyse``
command-line command.

Help for this command can be found by running ``ml_peg analyse --help``:

.. code-block:: bash

    Usage: ml_peg analyse [OPTIONS]

    Run calculations

    ╭─ Options ──────────────────────────────────────────────────────────────────────────────────────────────────────╮
    │ --models                      TEXT  Comma-separated models to run analysis for. Default is all models.         │
    │ --category                    TEXT  Category to run analysis for. Default is all categories. [default: *]      │
    │ --test                        TEXT  Test to run analysis for. Default is all tests. [default: *]               │
    │ --update      --no-update           Whether to update saved tables and plots, preserving results for models    │
    │                                     not being analysed, rather than overwriting them. [default: no-update]     │
    │ --metadata-only  --no-metadata-only Whether to only update metadata (thresholds, weights, tooltips) of saved   │
    │                                     tables from metrics.yml, recalculating scores without re-running the       │
    │                                     analysis. [default: no-metadata-only]                                      │
    │ --verbose     --no-verbose          Whether to run pytest with verbose and stdout printed. [default: verbose]  │
    │ --help                              Show this message and exit.                                                │
    ╰────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯


``ml_peg analyse`` launches analysis using ``pytest``.

For example, to run the ``OC157`` test in the
``surfaces`` category, with the ``mace-mp-0b3`` and ``orb-v3-consv-inf-omat``
models, you could run:

.. code-block:: bash

    ml_peg analyse --category surfaces --test OC157 --models mace-mp-0b3,orb-v3-consv-inf-omat


This is effectively equivalent to:

.. code-block:: bash

    .. code-block:: bash

    pytest -vvv ml_peg/analysis/surfaces/OC157/analyse_OC157.py --models mace-mp-0b3,orb-v3-consv-inf-omat


Adding a model to existing analysis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, running analysis for a subset of models rebuilds each benchmark's table
from scratch, so models that were not analysed lose their saved metric values.

To add a new model without rerunning analysis for every other model, use
``--update``:

.. code-block:: bash

    ml_peg analyse --category surfaces --test OC157 --models my-new-model --update

Results for models outside ``--models`` are then taken from the saved table and plots,
while results for the analysed models are rebuilt from the current run. This applies to
tables built with ``@build_table``, and to plots that show a trace per model, such as
``@plot_parity``.

Scores, weights, thresholds, and tooltips are recalculated for every row, so changes to
a benchmark's thresholds are still applied to preserved rows. Axis limits and parity
lines are likewise recalculated across preserved and new traces.

.. note::

    Results are matched to models by name. A preserved row will have empty values for
    any metric that has been renamed or added since it was last analysed, and results
    are only preserved for models that are still defined in ``models.yml``.

.. warning::

    Only models defined in the models file used by the current run can be preserved.
    Running ``--update`` with a ``--models-file`` that defines only the new model
    therefore removes the saved results of every other model. Pass a models file that
    defines all models to be shown, and a warning naming the models whose results are
    about to be removed is raised otherwise.


Updating metadata only
~~~~~~~~~~~~~~~~~~~~~~

Changing a benchmark's thresholds or weights changes its scores, but not its metric
values, so the analysis does not need to be rerun. To apply the current
``metrics.yml`` of each benchmark to its saved tables, use ``--metadata-only``:

.. code-block:: bash

    ml_peg analyse --category surfaces --test OC157 --metadata-only

Thresholds, weights, tooltips, and levels of theory are reloaded from
``ml_peg/analysis/<category>/<benchmark>/metrics.yml``, and scores are recalculated
from the metric values already saved in the table. All other saved data, including
figures, is left untouched. Benchmarks selected by ``--category`` and ``--test`` that
have not been analysed yet are skipped.

This does not run ``pytest``, so ``--models``, ``--models-file``, and ``--update``
have no effect, and ``--test-suite`` is not supported.

.. note::

    Metrics that are no longer defined in ``metrics.yml``, such as those with
    thresholds defined in the analysis script itself, keep their saved metadata, and a
    warning naming them is raised.

.. warning::

    Figures are not rebuilt. Benchmarks that set their colour scales or axis limits
    from their thresholds, such as ``equation_of_state_acwf``, keep figures drawn with
    the thresholds in force when they were last analysed.


.. _metadata-only-opt-out:

Benchmarks that cannot be updated on their own
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Updating metadata on its own assumes that a benchmark's metric values do not depend
on its thresholds. This is not true of every benchmark: ``brittle_crack`` counts the
uncovered part of the DFT load window at the bad threshold, so a saved value is only
meaningful against the thresholds it was calculated with. Rescoring such values would
silently give a model credit it has not earned.

Metrics like these must be declared ``threshold_dependent`` in ``metrics.yml``:

.. code-block:: yaml

    metrics:
      Si (110)[1-10] K error:
        good: 0.0803
        bad: 0.2409
        unit: "K/K_G"
        tooltip: "..."
        level_of_theory: PBE
        # The uncovered part of the DFT window is counted at the bad threshold
        threshold_dependent: true

``--metadata-only`` then skips every table of that benchmark, raising a warning that
its analysis must be rerun in full, rather than saving scores that do not match its
current ``metrics.yml``. The declaration is also saved with the metric's thresholds in
the benchmark's table, and is ignored by the app.

.. note::

    The same limitation applies to thresholds edited in the app, and to rows preserved
    by ``--update`` for models that are not being reanalysed. Changing the thresholds
    of a benchmark that has opted out means rerunning its analysis for every model.


Updating bespoke figures
~~~~~~~~~~~~~~~~~~~~~~~~

Benchmarks that build their own multi-model figures, rather than using one of the
decorators above, must opt in to updating. Two helpers in
``ml_peg/analysis/utils/decorators.py`` do this, and both return their input unchanged
when ``--update`` is not set:

``merge_saved_traces(fig, filename, panel_keys=None)``
   Adds traces for models that are not being analysed from the figure saved at
   ``filename``. Call it immediately before writing the figure. Traces are matched to
   models by ``name``, and are reordered to match ``models.yml``. Traces without a
   model name, such as reference curves, are rebuilt from the current run. Figures
   built with ``make_subplots`` are supported, as preserved traces keep their axis
   assignment.

   Pass ``panel_keys`` if the panels of a ``make_subplots`` figure depend on the models
   being analysed, giving a key identifying what each panel is plotted against, in the
   order the panels were added. Preserved traces are then matched to the panel with the
   same key, rather than keeping the position they had when saved, and traces whose
   panel is no longer plotted are dropped with a warning.

``merge_saved_models(model_data, filename, key=None)``
   Adds entries for models that are not being analysed to a mapping of model name to
   data, such as a figure per model saved in a single file. Pass ``key`` if the saved
   file holds that mapping under a key, rather than being keyed by model itself.

Figures that colour traces per model must also assign colours with
``get_model_colour(model, colours)``, which indexes ``colours`` by the model's position
in ``models.yml``. Indexing by plotted order instead gives the analysed models the same
colours as the preserved traces.

A warning is raised when none of a saved file's traces or keys can be matched to a
model, which usually means they are not named after models. A warning naming the
models whose results are about to be removed is also raised when a saved table or
data bundle holds results for models the current models file does not define.

.. warning::

    Updating reads, modifies, and rewrites each saved file, so analysis for a single
    benchmark must not be updated by several runs at once. To add multiple models,
    pass them together as ``--models model_1,model_2``, or run each update in turn.


Application
-----------

Having run analysis, the app can now be launched by running the ``ml_peg app``
command-line command.

Help for this command can be found by running ``ml_peg app --help``:

.. code-block:: bash

    Usage: ml_peg app [OPTIONS]

    Run application

    ╭─ Options ───────────────────────────────────────────────────────────────────────────────────────────────────╮
    │ --models                    TEXT  Comma-separated models to build interactivity for. Default is all models. │
    │ --category                  TEXT  Category to build app for. Default is all categories. [default: *]        │
    │ --port                      TEXT  Port to run application on. [default: 8050]                               │
    │ --debug       --no-debug          Whether to run with Dash debugging. [default: debug]                      │
    │ --help                            Show this message and exit.                                               │
    ╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

.. note::

    The ``models`` option for this command only influences building interactive
    callbacks, and does not change whether the models are included in tables, scores,
    or summaries,

When launched, the app will attempt to automatically construct tables, figures, and
interactive features, based on any importable test apps defined in ``ml_peg/apps/``.

If any plots are unable to be loaded, a warning will be raised, and only the table will
be rendered for the test.

If a test's table is also unable to be loaded, the test will not be added to the app,
but the app builder should continue to attempt adding other tests.

By default, the live app can then be accessed at http://localhost:8050.

To run the app on a different port (e.g. 8060), and for only the NEBs category, run:

.. code-block:: bash

    ml_peg app --category nebs --port 8060


For app performance investigations, see :doc:`profiling`.
