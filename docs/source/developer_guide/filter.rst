=================
Element filtering
=================

ML-PEG provides the ability to filter each benchmark by elements. In its most basic
form, this works by evaluating whether selected elements are required to carry out the
entirity of a benchmark, and if they are, the benchmark is excluded from calculated
scores.

Benchmarks can also opt into partial filtering, where only the individual systems
containing a deselected element are excluded, and the metrics are recomputed over
those that remain.

In either case, several checks and modifications should be made when adding a new
benchmark, as described below.


Calculations
------------

The key principle behind changes to calculations is to provide a more consistent output
between models. Calculations should typically be designed to catch, rather than raise
errors. For example:

.. code-block:: python

    for atoms in atoms_list:
        try:
            atoms.get_potential_energy()
        except Exception as exc:
            warn(f"Error calculating energy: {exc}", stacklevel=2)
            atoms.info["energy"] = np.nan


Although this can also be handled during the analysis, catching errors in this way
makes it simpler to compare outputs between models. For tests that investigate multiple
structures and/or properties, this also ensures the calculation is not interupted,
which will be important for future partial filtering.

This can be tested using the ``MockErrorCalculator``:

.. code-block:: bash

    ml_peg calc --test [test] --models-file ml_peg/models/mock_error.yml --no-run-mock


which will typically store results in
``ml_peg/calcs/[category]/[test]/outputs/mock-error``.

In order to provide a baseline, the ``MockCalculator`` can be used to return 0 for all
energies, forces, and stresses. This can be run similarly to above:

.. code-block:: bash

    ml_peg calc --test [test] --models-file ml_peg/models/mock.yml


However, this calculator is also run by default when running a calculation, and can be
run without any other models by using the ```--mock-only`` flag:

.. code-block:: bash

    ml_peg calc --test [test] --mock-only


Running the ``MockCalculator`` can be skipped ``--no-run-mock`` when calling
``ml_peg calc``, as we shown above for the ``MockErrorCalculator``.

In most cases, the results produced by ``MockCalculator`` will be to save elemental
information that the application needs for filtering, as well additional information,
such as labels for hoverdata.


Analysis
--------

Analyses must be updated to ensure they save the elemental information required for
filtering. This typically involves using one of two utility functions. If only a single
list of elements needs to be extracted from the structure data, ``write_struct_info``
can be used:

.. code-block:: python

    from ml_peg.analysis.utils.utils import write_struct_info

    def test_benchmark(metrics):
        write_struct_info(
            data_path=CALC_PATH / "mock" / "struct.extxyz",
            out_path=OUT_PATH,
            index=0,
        )


This function takes a structure file, or list of structure files, and saves the
combined set of elements found to ``OUT_PATH / "info.json"``.

While this all that is strictly required for basic filtering, in preparation for
partial filtering, it is encouraged to save finer-grained elemental information where
relevant. For example, if a benchmark iterates through many structures, a list of
elements should be saved for each. This can be done using ``get_struct_info``:

.. code-block:: python

    from ml_peg.analysis.utils.utils import get_struct_info

    SYSTEM_INFO = get_struct_info(
        calc_path=CALC_PATH,
        glob_pattern="*.xyz",
        index="0",
        include_filenames=True,
        out_path=OUT_PATH,
        info_keys=["sys_formula"],
    )


Since tests of this form often require labels to be extracted for hoverdata, this
function also provides the option to save lists of keys saved to ``Atoms.info`` through
the ``info_keys`` option, as well as the filename stems using ``include_filenames``.

Instead of a single list of elements, this will save elements as a list of lists in
``OUT_PATH / "info.json"``, as well as storing the other extracted informaiton in the
same file.

The main other change that may be required is to ensure analyses can handle missing files
and invalid values when calculating metrics. In these cases, metric values should be set to
NaN/None (in either case, they will be treated as a NaN when calculating scores).


Metrics for partial filtering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To support partial filtering, the app must be able to recompute the metrics itself,
which requires two further changes to the analysis.

First, metrics must be calculated by a plain function that the app can call, taking
the per-system values as an argument, rather than only by pytest fixtures reading
module-level constants. The fixture then becomes a thin wrapper:

.. code-block:: python

    def get_metrics(lattice_energies: dict[str, list]) -> dict[str, dict]:
        return {"MAE": get_errors(lattice_energies)}


    @pytest.fixture
    @build_table(...)
    def metrics(lattice_energies: dict[str, list]) -> dict[str, dict]:
        return get_metrics(lattice_energies)


Anything the metrics depend on must be passed in too, rather than read from the
module. In the elemental slab oxygen adsorption benchmark, for example, the Hubbard U
metrics depend on which element each slab is, so ``get_metrics`` takes that list
alongside the energies.

Reading calculation outputs at import time should also be avoided, since the app
imports these functions and the outputs may not be present. Wrap the call in a cached
function instead of assigning it to a module-level constant:

.. code-block:: python

    @cache
    def get_info() -> dict[str, list]:
        return get_struct_info(...)


Decorator arguments are evaluated at import, so anything reading that info must be
deferred too. ``plot_parity`` accepts a callable for ``hoverdata``, called when the
plot is built:

.. code-block:: python

    @pytest.fixture
    @plot_parity(
        ...,
        hoverdata=lambda: {"System": get_info()["system"]},
    )
    def lattice_energies() -> dict[str, list]: ...


Second, the app needs the per-system values. Where the benchmark writes a parity
plot, nothing more is needed, as the values can be read back from it. Otherwise,
write them out with ``write_values``:

.. code-block:: python

    from ml_peg.app.utils.filtering import write_values

    write_values(VALUES_PATH, info["filenames"], results)


This saves one value per system per model, keyed by model name, alongside the labels
identifying each system. Models outside the current run are preserved when updating
in place, as for saved tables and figures.


Application
-----------

Changes to the application focus on loading the elemental information produced during
analysis, and defining functions to use this information to filter the metrics.

Currently, relatively minimal changes are needed to enable filtering for each
application, as this is largely handled behind-the-scenes. When instaniating a test app,
``info_path`` should be set to the path of the ``info.json`` that was produced during
analysis (typically, ``DATA_PATH / "info.json"``).

``BaseApp``, which each test app should inherit from, defines functions to load this
file. It then uses the ``"elements"`` key from the loaded info dictionary to determine
the full set of elements used by the test, and defines a function to filter the table
metrics based on a list of elements.


Enabling partial filtering
~~~~~~~~~~~~~~~~~~~~~~~~~~

A benchmark opts into partial filtering by overriding ``BaseApp.recompute_metrics``,
which is passed a mask saying which systems survive the filter, and returns the
metrics recomputed over them, keyed by metric name and then model name. Returning
``None`` leaves the benchmark blanked, as it would be without partial filtering.

The mask is built from the per-system element lists in ``info.json``, so this is why
elemental information is stored per data point rather than as a combined set. A
benchmark storing only the combined set is blanked as before.

``ml_peg.app.utils.filtering`` provides the pieces needed to rebuild the values the
analysis computed. Where the benchmark has a parity plot, read them back from it:

.. code-block:: python

    from ml_peg.app.utils.filtering import (
        drop_unavailable_models,
        subset_values,
        values_from_parity,
    )

    class X23App(BaseApp):
        @cached_property
        def lattice_energies(self) -> dict[str, list[float]] | None:
            labels, values = values_from_parity(read_plot(FIGURE_PATH).figure)
            if labels != list(self.info["system"]):
                return None
            return values

        def recompute_metrics(self, keep: list[bool]) -> dict[str, dict] | None:
            if self.lattice_energies is None:
                return None
            values = subset_values(self.lattice_energies, keep)
            return drop_unavailable_models(get_metrics(values), values)


Parity traces store one full-precision point per system per model, so this is
lossless and requires no extra data. Where the plots transform their values, as the
periodic tables do with their symmetric log colour scale, or aggregate them, as
histograms and violins do, use ``values_from_json`` to read the file the analysis
wrote with ``write_values`` instead. Both return the same pair of labels and values,
so the rest of the implementation is identical.

Note the following when implementing ``recompute_metrics``:

- Always pass the values back through the analysis' own metric function, so that the
  app and the analysis cannot report different numbers for the same data.
- Check that the labels returned alongside the values match those in ``info.json``,
  since the mask is applied by position.
- Use ``drop_unavailable_models`` for models the values do not cover, such as a model
  added since the figure was last written. Metric functions typically report these as
  NaN, which would score them as having failed rather than blanking them.
- Metrics are loaded into rows keyed by display name, which may differ from the model
  name the analysis uses, so ``BaseApp`` matches them on ``row["id"]``.
- Models holding no result are hidden, but are still recomputed, since dropping the
  systems a model failed may leave it a valid metric. Such a model appears while the
  filter that recovers it is applied, and is hidden again once it is cleared.

Where a metric has no systems left to average over, while others still do, it should
be reported as ``None`` rather than NaN, so that it is displayed as filtered rather
than as a failed calculation. A metric that is missing for every model is dropped
from the score, rather than invalidating it.
