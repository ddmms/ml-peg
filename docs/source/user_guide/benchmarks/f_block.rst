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

Metrics
-------

The good threshold is 0 eV. The bad threshold is the smaller of two bounds:

* the larger spread of published GGA+U values for Xe incorporation energies, 3.04 eV
  for the octahedral interstitial of UO2 (8.07 eV [1]_ to 11.11 eV [2]_)
* the MAE of the best constant prediction for that oxide, rounded down to 0.01 eV,
  so that a model with no information about the oxide, site or gas scores 0.

.. [1] J. Yu, R. Devanathan and W. J. Weber, First-principles study of defects and phase
   transition in UO2, *J. Phys.: Condens. Matter* **21**, 435401 (2009).
   https://doi.org/10.1088/0953-8984/21/43/435401

.. [2] P. V. Nerikar, X.-Y. Liu, B. P. Uberuaga, C. R. Stanek, S. R. Phillpot and
   S. B. Sinnott, Thermodynamics of fission products in UO2±x, *J. Phys.: Condens.
   Matter* **21**, 435602 (2009). https://doi.org/10.1088/0953-8984/21/43/435602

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

Medium: 36 relaxations of approximately 96-atom cells per model. ``mace-mp-0a`` takes
about 3 minutes on one NVIDIA GeForce RTX 3090; larger models take longer.

Data availability
-----------------

Reference data:

* Unpublished DFT+U (PBEsol+U) incorporation energies, defined in
  ``analyse_noble_gas_incorporation.py``. Contact willdavie2002@gmail.com for details.

* DFT+U parameters adopted for each actinide dioxide:

  .. list-table::
      :header-rows: 1

      * - Dioxide
        - U (eV)
        - Magnetic state
        - Spin-orbit coupling
      * - ThO2
        - 0.00
        - Non-magnetic
        - No
      * - UO2
        - 3.50
        - Transverse 1k AFM
        - Yes
      * - NpO2
        - 4.25
        - Transverse 3k AFM
        - Yes
      * - PuO2
        - 6.00
        - Longitudinal 3k AFM
        - Yes

* Convergence note: slow rotation of the magnetic moments limited force
  convergence for the UO2 Xe interstitial and the UO2 and NpO2 Kr and Xe Schottky cells,
  which reached 0.1 eV/Å.
