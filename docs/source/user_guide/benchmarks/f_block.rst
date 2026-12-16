=======
f-block
=======

Isomer complexes
================

Summary
-------

Performance in predicting relative isomer energies for lanthanide complexes
compared to r2SCAN-3c DFT reference data.


Metrics
-------

1. Relative isomer energy MAE

Accuracy of relative isomer energy predictions.

For each complex, the relative isomer energies are computed with respect to the
lowest-energy isomer in the r2SCAN-3c reference set and compared to the r2SCAN-3c
relative energies reported in the reference dataset.


Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.


Data availability
-----------------

Input structures:

* T. Rose, M. Bursch, J.-M. Mewes, and S. Grimme, Fast and Robust Modeling of
  Lanthanide and Actinide Complexes, Biomolecules, and Molecular Crystals with
  the Extended GFN-FF Model, Inorganic Chemistry 63 (2024) 19364-19374.

Reference data:

* Relative isomer energies from r2SCAN-3c (see Supporting Information of the
  above reference).


Plutonium Dioxide
=================

Summary
-------

General performance on Plutonium Dioxide against DFT+U calculations. The DFT+U calculations are evaluted on samples in the temperature range 0-1200K and been have parameterized to correctly predict the lattice constant (within 0.3%) and thermal expansion at low temperature.

Metrics
-------

1. Energy MAE (PBE+U)

Mean absolute error of energy predictions (per atom).

2. Force MAE (PBE+U)

Mean absolute error of force (individual components) predictions against DFT+U calculations.

3. Stress MAE (PBE+U)

Mean absolute error of stress (individual tensor components) predictions against DFT+U calculations.

Benchmark speed
------------------

Fast

Data availability
-----------------

Reference data are available in the repository but are currently unpublished.
The data and complete calculation details will be described in a future publication,
and its citation will be added when available. For now, please contact
willdavie2002@gmail.com.


Noble Gas Incorporation
=======================

Summary
-------

Performance in predicting the incorporation energies of the noble gases He, Kr and Xe in
fluorite-structured ThO2, UO2, NpO2 and PuO2 at two sites: the octahedral interstitial
site and a bound Schottky defect. Predictions are compared to DFT+U (PBEsol+U) reference
data.

The incorporation energy of a noble gas atom (Ng) at a site X is

.. math::

   E_{\mathrm{inc}}(\mathrm{Ng}, X) = E(\mathrm{Ng}, X) - E(X) - E(\mathrm{Ng}),

where :math:`E(\mathrm{Ng}, X)` is the energy of the supercell containing the noble gas
at site X, :math:`E(X)` is the energy of the corresponding supercell without the noble
gas (pristine for the interstitial site, or containing the Schottky defect), and
:math:`E(\mathrm{Ng})` is the energy of an isolated noble gas atom.

Metrics
-------

All four metrics are scored from 0 eV (good) to 3.04 eV (bad). The bad threshold is the
largest spread of published GGA+U values for Xe incorporation energies.

1. ThO2 MAE

Mean absolute error of the He, Kr and Xe incorporation energies in ThO2 at the
octahedral interstitial and Schottky defect sites (6 energies).

2. UO2 MAE

Mean absolute error of the He, Kr and Xe incorporation energies in UO2 at the
octahedral interstitial and Schottky defect sites (6 energies).

3. NpO2 MAE

Mean absolute error of the He, Kr and Xe incorporation energies in NpO2 at the
octahedral interstitial and Schottky defect sites (6 energies).

4. PuO2 MAE

Mean absolute error of the He, Kr and Xe incorporation energies in PuO2 at the
octahedral interstitial and Schottky defect sites (6 energies).

Benchmark speed
------------------

Medium: tests are likely to take tens of minutes to run on GPU (36 relaxations of
approximately 96-atom cells per model).

Data availability
-----------------

The DFT+U (PBEsol+U) reference data are unpublished; the data is available in the code.
Contact willdavie2002@gmail.com for precise details.
