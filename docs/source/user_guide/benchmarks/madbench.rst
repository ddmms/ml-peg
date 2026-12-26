========
MADBench
========

Summary
-------

The error of an MLIP is defined relative to a reference calculation. In a benchmark
that collects test sets from many sources the reference changes with the structures,
as each dataset has its own functional, code, pseudopotentials or basis set, Hubbard
corrections and treatment of spin. When a model is tested on targets that were
computed with other settings than those of its training set, its error contains both
the error of the model and the discrepancy between the two DFT calculations. MADBench
compares the same structures from seven datasets under six DFT protocols of popular
training sets, so that the structures and the reference can be varied separately.

Five of the six protocols follow the VASP settings of released datasets. The two
MatPES protocols, PBE and r2SCAN, share the PAW potentials and the plane-wave cutoff,
so that they differ mainly in the functional. OMat24, MPtrj and sAlex use PBE+U for
selected transition metal oxides and fluorides. For MPtrj we used the Materials
Project relaxation settings in single-point calculations. The sixth protocol is MAD-2,
which uses r2SCAN in spin-unpolarized, all-electron calculations with FHI-aims.

The structures are taken from the MAD-2 test set, from the OMat24 and MatPES bulk
structures, from the molecular datasets SPICE, COMP6v2 and GDB-13, and from the OC20
slabs with adsorbates. The SPICE structures come from the `MACE-OFF23 test split
<https://doi.org/10.17863/CAM.107498>`_ and COMP6v2 from its `ColabFit conversion
<https://doi.org/10.5281/zenodo.10126157>`_. We keep only structures for which all six
calculations converged and, for MAD-2, that have no close match in the training or
validation set of MAD-1.6 or MAD-2. This leaves 1,066 structures for MAD-2, 1,000 for
MatPES, 1,102 for OMat24, 942 for OC20 and 1,000 for each molecular dataset.

Metrics
-------

The page shows two tables. The first gives the MAE between each pair of the six DFT
protocols on the same structures, and the second the MAE of each model against each
protocol. Both can be shown for forces in meV/Å or for bulk stresses in meV/Å³, on one
dataset or averaged over the datasets. Stresses are available for the three datasets
with bulk structures, MAD-2, MatPES and OMat24.

The MAE is taken over all components of a dataset, and averages over datasets give
each dataset the same weight. The tooltip of each cell lists the MAE, RMSE, 95th
percentile and maximum error for every dataset. The maximum usually comes from a few
strongly distorted structures.

In the model table a cell is coloured only when the reference is the one with which
the training labels of the model were computed. The coloured cells share one
logarithmic colour scale, with yellow for the smallest error. The column "Training
reference" gives this error, the mean of the two when a model has two training
references, and the rows are sorted by it. A model whose run is stale, failed or
incomplete is left out of both tables until it is rerun. The table of the DFT protocols
uses one logarithmic colour scale.

Models that need a charge and a spin multiplicity as input are not run. For 530 MAD-2
structures the MAD-2 calculation uses another cell or other periodic boundary
conditions than the VASP calculations. A model is evaluated on both inputs, and each
prediction is compared with the labels computed for the same input.

Data availability
-----------------

The structures and labels are downloaded as ``madbench-v1.zip``, which has one folder
per dataset and one extended XYZ file per DFT protocol.

.. code-block:: bash

   ml_peg calc --category madbench --test errors --models <model>
   ml_peg analyse --category madbench --test errors --models <models>
   ml_peg app --category madbench

Tool and computational resource disclosure
------------------------------------------

The calculations were run on CSCS Daint and Clariden.
