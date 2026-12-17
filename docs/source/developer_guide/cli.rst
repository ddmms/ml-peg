======================
Command line interface
======================

To help run calculations, analysis, and the application, we provide the ``ml_peg``
command line tool, which is installed with the package. This provides the following
commands::

    ml_peg app
    ml_peg calc
    ml_peg analyse
    ml_peg status
    ml_peg download
    ml_peg list


For example, to run the X23 test with mace-mp-0a and orb-v3-consv-inf-omat, you can run::

    ml_peg calc --test X23 --models mace-mp-0a,orb-v3-consv-inf-omat


A description of each subcommand, as well as valid options, can be listed using the
``--help`` option. For example::


    ml_peg calc --help

The ``ml_peg list`` command provides a further set of subcommands::


    ml_peg list calcs
    ml_peg list analysis
    ml_peg list app
    ml_peg list models


which list the available tests and categories that may be run for ``ml_peg calc``,
``ml_peg analyse`` and ``ml_peg app``, and the MLIPs that these can be run for.


.. _calculation-status:

Calculation status
==================

Each calculation records when it ran, and whether it completed, in a ``run_log``
directory alongside its outputs, holding one file per case. Each case writes only
its own file, so jobs running different cases of the same model at the same time,
such as one scheduler job per system, cannot overwrite each other's records. The
``ml_peg status`` command reports these logs, totalling the state of each model
per benchmark::

    ml_peg status --category supramolecular

Benchmarks are often parametrised over more than the model, so each case is recorded
separately, keyed by its test function and parameters. Re-running a case replaces its
own result, and a model is reported by the worst state any of its cases is in, so a
case that succeeded cannot hide one that failed.

Running the *same* case twice at once is not prevented, as both jobs write the same
outputs. Each attempt records itself separately, so a record is never half one
attempt and half another, and the outcome kept is the one that finished last, whose
results are the ones left on disk. A run that finds another attempt has written the
record warns that the outputs may be a mixture of the two.

Cases are not pruned, as a run limited by ``-k`` or ``--models`` cannot be told
apart from a benchmark that no longer has them. After renaming a test or removing
parameter values, delete the benchmark's ``run_log`` directories. Otherwise the
old cases keep being reported, and an old case that failed or was interrupted keeps
the model out of analysis.

Passing ``--detail`` reports each model separately, with how many cases it ran, the
time the last finished, how long they took together, how many warnings they raised,
and why the model is in the state it is. To look only at calculations that need
attention::

    ml_peg status --state failed --state incomplete

Models that have never been run are left out of ``--detail``, as they would
otherwise be most of the table. To list them::

    ml_peg status --state not-run

A calculation is reported as:

``completed``
    Every case ran to the end. They may still have warned about individual
    structures, so check the warning count.
``failed``
    A case raised an exception, which is reported alongside it.
``incomplete``
    A case started but never finished, so was interrupted, by a scheduler timeout
    or an out-of-memory kill. A calculation currently running also appears this way.
``stale``
    Completed, but something the results depend on has since changed: the model's
    definition in the models file, or the benchmark's protocol version. The note
    says which, naming the field that changed and its old and new values, such as
    ``model definition changed (kwargs.model: "medium" -> "large")``. Editing
    ``level_of_theory``, ``datasets``, ``additional_supported_elements``,
    ``device``, or a kwarg the model lists in ``performance_kwargs``, does not
    count, as they do not change results. A model removed from the models file is
    reported as no longer defined.

    Each run records the model's entry in full, not only the digest, so the
    settings that do not change results can still be checked afterwards, and a
    kwarg declared as performance-only later stops marking earlier runs stale
    rather than requiring them to be rerun. Runs logged before entries were
    recorded in full still report only that the definition changed.
``skipped``
    Every case that is not completed was skipped while running, such as when an
    optional package is missing. Results from an earlier completed run are kept.
``unlogged``
    Has results but no log, so ran before logging was added. These results are
    still analysed, and ``--skip-completed`` runs them again. They are assumed to
    come from protocol version 1, so are reported ``stale`` once ``CALC_VERSION``
    is bumped, but a change to the model's definition cannot be detected.
``not run``
    Has no log or results, so was never started.

Where only some cases are in the reported state, the note says how many, such as
``2/12 cases``.

Logging can be turned off with ``--no-run-log``, or by exporting
``ML_PEG_NO_RUN_LOG=1``. The environment variable is what reaches benchmarks that
dvc runs in a subprocess, which the pytest option cannot.


Resuming a run
--------------

A sweep killed part way can be resumed rather than repeated::

    ml_peg calc --test X23 --skip-completed

Each case already logged as completed is skipped, and anything that failed, was
interrupted, or never ran is attempted again. A case whose model definition or
protocol version has changed since it ran is not skipped, as its results no
longer reflect the current benchmark.

The definition is compared against the models file the command is given, not the
one the case recorded, since resuming asks whether running now would produce the
same results. Pointing ``--models-file`` at a registry that defines the same
model differently therefore re-runs it, rather than skipping it because the file
it originally ran against still exists. ``ml_peg status`` does the opposite,
judging each run by the file it recorded, as it reports what happened rather than
what would happen now; pass ``--models-file`` there to compare against a
particular registry.

The log records that a calculation ran, not that its results survived. A model
whose results have all been deleted is run again, but deleting only some is not
detected, so delete a model's ``run_log`` directory along with any of its
results removed by hand.

OC20NEB checks each reaction separately. With ``--skip-completed``, it reuses
a full band with a reference trajectory and finite results for the current model
definition and protocol, even if the force target was missed. Interrupted
reactions restart from their endpoints. Older results without the model and
protocol information in their header are recalculated once.

Benchmarks run through ``mlipx``, such as S30L, are not resumed: each runs every
model in a single test, so ``--skip-completed`` cannot skip individual models.
Their run logs are still recorded per model, so ``ml_peg status`` reports them.

A benchmark selecting which calculation to run with its own command line option
must parametrise that option, or every selection is logged as the same case and
resuming skips work that was never done. See :ref:`custom-cli-options`.


Reporting in the app
--------------------

``build_table`` records the same states in each table it writes, reading the
benchmark's ``CALC_PATH`` from the analysis module. A table built in a shared
helper, rather than the analysis module, must pass ``calc_path`` instead.

The model overview each row's tooltip shows — module, class, device and kwargs —
is the definition the calculation was logged with, so the settings reported
beside a result are the ones that produced it, even after the models file has
been edited. Models with no logged definition, including those run before
definitions were recorded, fall back to the current entry. Where a model's cases
were logged under more than one definition, the most recent is shown.

The app previously hid any model with no result for a benchmark, which made a
model that was never run indistinguishable from one whose calculations failed. A
model with no results is now shown if it failed, was interrupted, or produced
results under a superseded protocol, with the reason in its tooltip beside the
model overview. It is still hidden if it was never run, skipped, or completed
without producing results, which analysis warns about.

So a blank row means "this ran and something went wrong, see the tooltip", and an
absent row usually means "this was never run". Neither means "the model cannot do
this".


.. _calc-version:

Calculation protocol versions
=============================

Each ``calc_*.py`` declares the version of the protocol it implements::

    # Bumped when a change here would change the results produced
    CALC_VERSION = 1

The version is recorded in every case logged, so results produced by a superseded
protocol can be found afterwards::

    ml_peg status --state stale

reporting them as ``protocol v1 -> v2`` rather than as a model change.

**Bump ``CALC_VERSION`` in the same commit as any change that would alter the
numbers a benchmark produces**: a different convergence criterion, optimiser,
cutoff, cell, or set of structures. Do not bump it for refactoring, comments,
logging, or anything else results are indifferent to, as a bump marks every
existing result for that benchmark as needing to be re-run, which may be days of
GPU time.

A few limits are worth knowing:

- The version is declared by hand, because whether a change affects results is a
  judgement no tool can make. Each case also records a digest of the script, so a
  change made without a bump can be found afterwards, but it is not reported.
- A version covers only its own script. Where the protocol lives in a shared
  module, such as the one ``PLA15`` and ``PLF547`` both call, a change there means
  bumping each benchmark that uses it.
- Cases logged before a version was declared record none, and are never reported
  stale on that basis, as nothing can be concluded by comparing against them.
- Results from before logging have no log at all. Every benchmark was at version
  1 when logging was added, so these are taken to be version 1, and are reported
  stale once the benchmark is bumped beyond it.
