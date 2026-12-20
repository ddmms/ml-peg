========
MADBench
========

How much do model errors change when the DFT reference changes? MADBench compares
the same models against six reference calculations on matched structures.

Summary
-------

The six references are MAD-2 r2SCAN with FHI-aims, MatPES r2SCAN and PBE,
OMat24 PBE(+U), sAlex PBE(+U) and MPtrj PBE(+U). The last five use VASP.
The MPtrj recipe uses relaxation settings for a single-point calculation.
Hubbard U depends on the protocol and the elements present. The MAD-2 reference
is not spin-polarized. Differences between references can reflect spin
treatment, basis, pseudopotentials or numerical settings.

The structures come from six sources. MAD-2 contributes 1,118 structures of its
test split with all six sets of force labels, 529 of them bulk structures with six
comparable stress labels. The MAD-1.6 training split is separate. OMat24
contributes 1,104 structures, excluding the duplicate omat24-r2267. MatPES, SPICE,
COMP6v2 and GDB-13 each contribute 1,000. In total there are 6,222 structures.
Selection uses the frozen source order after exclusions and convergence checks, so
results describe these intersections and can differ from results on each original
test set.

The SPICE sample uses SPICE entries in the
`MACE-OFF23 test split <https://doi.org/10.17863/CAM.107498>`_. Other models may
have trained on those structures. COMP6v2 uses the ColabFit conversion of the
`COMP6v2 benchmark <https://doi.org/10.5281/zenodo.10126157>`_. The GDB-13 sample
uses geometries derived from the
`molecular enumeration <https://doi.org/10.1021/ja902302h>`_. The six references
supply the labels for these molecular structures.

A model predicts each distinct model input once, and all labels of that input reuse
the prediction. Two labels share an input only when atom order, positions, cell and
periodicity agree exactly. External structures have one input across the six
references. Of the 1,118 MAD-2 structures, 560 have another cell or periodicity
in the MAD-2 reference than in the VASP references, so the 1,118 structures need
1,678 model inputs. Score changes between references on those 560 structures
reflect both the model input and the DFT calculation. Select bulk to avoid that
effect.

This version runs only models that predict from the geometry alone. Models that
read a charge and spin multiplicity, such as the omol tasks of UMA, Orb and MACE,
SO3LR and AIMNet2, models that stand for neutral singlets only, such as MACE-OFF,
and calculators whose state handling is not verified, such as MACE-POLAR and
AceFF, are skipped with a reason. A new calculator runs once it is listed in
``GEOMETRY_ONLY`` in ``calc_errors.py``. The SPICE selection specifies charge zero
and multiplicity one. The COMP6v2 and GDB-13 input files give no charge or
multiplicity.

Metrics
-------

**Errors by reference** compares every model with one reference. The table shows
the MAE, and each cell's tooltip gives the RMSE, 95th percentile and maximum of the
absolute errors with the frame count of that score. If a model has compatible
energies beyond the shared frames, its tooltip also reports the statistics on all
its eligible frames. With **All**, each sample is one
column, scored on its own frames. Samples are never pooled, because these
statistics cannot be combined from per-sample values. One sample shows one column per
structure class. Stress uses bulk only. Force errors pool
Cartesian components in meV/Å. Bulk stress errors pool the six Voigt components in
meV/Å³. Energy errors are taken per atom, giving equal weight to each structure, in
meV/atom. Force and stress errors are therefore not averages of per-structure
errors.

**Compare DFT references** first shows the mean absolute difference between every
pair of references, on one common set of structures for all pairs. Forces require
the same atoms in the same geometry up to translation or periodic wrapping. Stress
also requires the same cell and periodicity. Below the matrix, every model is
compared with each reference by MAE on the structures labelled by all six.

A score enters the ranking only when the model has a prediction on every eligible
frame. Ranked models are compared on the frames they share. Other scores keep their
frame counts, stay uncoloured and have no rank, so a failed prediction cannot remove
a difficult frame from a ranking. An empty intersection has no ranking. A reference
frame without forces is reported, and no model is scored on it. Forces, and any energy
or stress labelled on that frame, then have no ranking in its selections.

A thin red outline marks a score where the model's training functional differs from
the reference functional, for example an r2SCAN model against a PBE reference. The
training functional comes from the level of theory of the model, and of its head, in
the ML-PEG model registry. PBE and PBE+U count as the same functional. An unknown or
mixed level of theory is not outlined. The same functional does not imply the same
DFT settings.

Energies are compared only where the training energies of a model follow the same
DFT setup as the label. For MAD-2 this distinguishes total and atomization
energies. For VASP the energy definition, PAW datasets, Hubbard U and training
corrections must match. Matching functional names alone do not establish an
absolute energy scale, and missing evidence excludes the energy comparison. The
eligible energy frames of a model are those with a comparable target. In the
reference comparison an energy is ranked per reference, only with an energy on every
frame.

The element filter hides a selection, or a column of the errors table, that contains
an excluded element. It does not recompute the remaining frames.

The analysis reads ``ml_peg/analysis/madbench/errors/model_metadata.yml``, with one
record per registry name.

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``name``, ``checkpoint``, ``training_data``
     - Descriptive model and checkpoint identifiers.
   * - ``energy_relation``
     - How the training energies relate to each reference. Energies are compared
       for ``same-family`` and ``u-differs`` only.
   * - ``energy_scale_sources``
     - References whose DFT setup the training energies follow.
   * - ``energy_corrections``
     - Corrections of the training energies. No energy is compared with a VASP
       reference while this starts with ``unknown``.
   * - ``energy_reference_verified``
     - False when the energy zero or training target is inferred, which excludes
       every energy comparison.
   * - ``mad_energy_target``
     - MAD-2 label the energy is compared with, ``energy`` or
       ``atomization_energy``.

A model without a record is scored on forces and stress, and its energies are not
compared.

Benchmark speed
---------------

Medium: MACE-MP-0b3 at float64 took about 3 minutes 20 seconds for 5,000 external
structures on one NVIDIA GH200 120 GB GPU, including model setup, energies, forces
and bulk stresses. The full benchmark adds 104 OMat24 structures and the MAD-2
inputs.

Data availability
-----------------

The calculation caches the input archive as ``madbench-matched-v1.zip`` under
``~/.cache/ml_peg``. The mock calculation, which ``ml_peg calc`` runs by default,
predicts every input with zeros and copies the archive to
``ml_peg/calcs/madbench/errors/outputs/mock/madbench/``. The analysis reads the
labels from there and skips if the mock run is missing or stale.

In the archive, ``madbench/datasets.json`` lists each sample with its ``id``,
``label``, structure ``classes`` and label ``counts`` per file. Each
``madbench/<dataset>/`` folder holds one extended XYZ file per reference and a
``protocols.json`` file. It maps the protocol identifiers in the XYZ headers to the
PAW identifiers and energy definition of each VASP reference, and each frame header
gives its element-specific Hubbard U. A missing reference file disables the six-way
comparison of that sample, its other errors remain available.

.. code-block:: bash

   ml_peg calc --category madbench --test errors --models <model>
   ml_peg analyse --category madbench --test errors --models <models>
   ml_peg app --category madbench

The calculation writes ``predictions.jsonl`` and ASE ``predictions.xyz`` to
``ml_peg/calcs/madbench/errors/outputs/<model>/<dataset>/``. Each prediction
records the hash of its model input and a fingerprint of the model configuration.
A restart reuses a prediction only when both match, no property failed and any
needed stress was requested. A model without any usable prediction fails, so the
run log records it. The fingerprint does not cover the weight files, so pin the
weights separately when verifying archived runs.

The original `benchmark proposal <https://github.com/ddmms/ml-peg/issues/915>`_
describes the scientific question and the initial MAD-2 selection.

Tool and computational resource disclosure
------------------------------------------

OpenAI Codex and Claude Opus assisted with implementation, validation and
documentation. The example timing was measured on CSCS Daint.
