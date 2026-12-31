========
Surfaces
========

OC157
=====

Summary
-------

Performance in predicting relative energies between three configurations for 157
molecule-surface combinations.

Metrics
-------

1. Energy error

How accurate all relatve energy predictions are.

For each group of three structures, the relative energies are calculated for all pairs
of structures. Models receive a score based on the mean difference between these
predictions and the reference, averaged over all pairs and over all combinations.

2. Ranking error

Whether the most and least stable strucutres are predicted.

For each group of three structures, the relative energies are calculated for all pairs
of structures. Models receive a score of 0, 0.5, or 1, based on whether the predicted
lowest and highest energy pairs match the reference predictions, and this is averaged
for all 157 combinations.

Benchmark speed
------------------

Fast: tests are likely to take a couple of minutes to run on CPU.

Data availability
-----------------

Input data:

* Surfaces were taken from the Open Catalyst Challenge 2023

  * L. Chanussot, A. Das, S. Goyal, T. Lavril, M. Shuaibi, M. Riviere, K. Tran, J. Heras-Domingo, C. Ho, W. Hu, A. Palizhati, A. Sriram, B. Wood, J. Yoon, D. Parikh, C. L. Zitnick, and Z. Ulissi, “Open Catalyst 2020 (OC20) dataset and community challenges,” ACS Catal., vol. 11, pp. 6059–6072, May 2021.
  * R. Tran, J. Lan, M. Shuaibi, B. M. Wood, S. Goyal, A. Das, J. Heras-Domingo, A. Kolluru, A. Rizvi, N. Shoghi, A. Sriram, F. Therrien, J. Abed, O. Voznyy, E. H. Sargent, Z. Ulissi, and C. L. Zitnick, “The Open Catalyst 2022 (OC22) data set and challenges for oxide electro catalysts,” ACS Catal., vol.13, pp. 3066–3084, Mar. 2023.

* Structures containing oxygen (O) and several transition metals (Co, Cr, Fe, Mn, Mo,
  Ni, V and W) were excluded due to Hubbard U correction, as analysed in:

  * T. Warford, F. L. Thiemann, G. Csányi, "Better without U: impact of selective Hubbard U correction on foundational MLIPs," Machine Learning: Science and Technology, 2026, 7:035033. https://doi.org/10.1088/2632-2153/ae6be5

Reference data:

* Same as input data
* PBE-D3(BJ), MPRelaxSet settings


S24
===

Summary
-------

Performance in predicting adsorption energies for a diverse set of surfaces and adsorbates.

Metrics
-------

Adsorption energy error

For each combination of surface, molecule, and surface + molecule, the adsorption
energy is calculated by taking the difference between the energy of the surface +
molecule and the sum of individual surface and molecule energies. This is compared to
the reference adsorption energy, calculated in the same way.

Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.

Data availability
-----------------

Input data:

* Structures were taken from an amalgamation of published and unpublished works, including:

  * Y. S. Al-Hamdani, M. Rossi, D. Alfè, T. Tsatsoulis, B. Ramberger, J. G. Brandenburg, A. Zen, G. Kresse, A. Grüneis, A. Tkatchenko, and A. Michaelides, “Properties of the water to boron nitride interaction: From zero to two dimensions with benchmark accuracy,” J. Chem. Phys., vol. 147, p. 044710, July 2017. 35
  * J. G. Brandenburg, A. Zen, M. Fitzner, B. Ramberger, G. Kresse, T. Tsatsoulis, A. Grüneis, A. Michaelides, and D. Alfè, “Physisorption of water on graphene: Subchemical accuracy from many- body electronic structure methods,” J. Phys. Chem. Lett., vol. 10, pp. 358–368, Feb. 2019.
  * C. Ehlert, A. Piras, and G. Gryn’ova, “CO2 on graphene: Benchmarking computational approaches to noncovalent interactions,” ACS Omega, vol. 8, pp. 35768–35778, Oct. 2023.
  * T. Tsatsoulis, S. Sakong, A. Groß, and A. Grüneis, “Reaction energetics of hydrogen on Si(100) surface: A periodic many-electron theory study,” J. Chem. Phys., vol. 149, p. 244105, Dec. 2018.
  * T. Tsatsoulis, F. Hummel, D. Usvyat, M. Schütz, G. H. Booth, S. S. Binnie, M. J. Gillan, D. Alfè, A. Michaelides, and A. Grüneis, “A comparison between quantum chemistry and quantum Monte Carlo techniques for the adsorption of water on the (001) LiH surface,” J. Chem. Phys., vol. 146, p. 204108, May 2017.
  *  H.-Z. Ye and T. C. Berkelbach, “Ab initio surface chemistry with chemical accuracy,” arXiv preprint arXiv:2309.14640, 2023.
  * P. G. Lustemberg, P. N. Plessow, Y. Wang, C. Yang, A. Nefedov, F. Studt, C. Wöll, and M. V. Ganduglia-Pirovano, “Vibrational frequencies of cerium-oxide-bound CO: A challenge for conventional dft methods,” Phys. Rev. Lett., vol. 125, p. 256101, Dec. 2020.
  * B. X. Shi, A. Zen, V. Kapil, P. R. Nagy, A. Grüneis, and A. Michaelides, “Many-body methods for surface chemistry come of age: Achieving consensus with experiments,” J. Am. Chem. Soc., vol. 145, pp. 25372–25381, Nov. 2023.
  *  N. Hanikel, X. Pei, S. Chheda, H. Lyu, W. Jeong, J. Sauer, L. Gagliardi, and O. M. Yaghi, “Evolution of water structures in metal-organic frameworks for improved atmospheric water harvesting,” Science, vol. 374, pp. 454–459, 2021.
  * F. Berger, M. Rybicki, and J. Sauer, “Molecular dynamics with chemical accuracy–Alkane adsorption in acidic zeolites,” ACS Catal., vol. 13, pp. 2011–2024, 2023.
  * F. Berger and J. Sauer, “Dimerization of linear butenes and pentenes in an acidic zeolite (H-MFI),” Angew. Chem., Int. Ed., vol. 60, pp. 3529–3533, 2021.

Reference data:

* Same as input data
* PBE-D3(BJ), MPRelaxSet settings


CMRAds200
=========

Summary
-------

Performance in predicting adsorption energies for 200 adsorbate-surface reactions involving eight adsorbates on 25 transition metal surfaces at full coverage.

Metrics
-------

MAE of adsorption energies

For each adsorbate-surface reaction, the adsorption energy is calculated as the difference between the energy of the surface + molecule and the sum of individual surface and molecule energies. This is compared to the PBE reference
adsorption energy from the CMR database.

Benchmark speed
------------------

Fast: tests are likely to take a couple of minutes to run on CPU.

Data availability
-----------------

Input data:

* Structures and adsorption reactions were taken from the Computational Materials Repository (CMR) database of adsorption and surface energies.

  * P. S. Schmidt and K. S. Thygesen, “Benchmark Database of Transition Metal Surface and Adsorption Energies from Many-Body Perturbation Theory,” J. Phys. Chem. C, vol. 122, pp. 4381–4390, 2018. https://doi.org/10.1021/acs.jpcc.7b12258

* The benchmark includes OH, CH, NO, CO, N2, N, O, and H adsorption reactions on 3d, 4d, and 5d transition metal surfaces.

Reference data:

* Same as input data
* PBE adsorption energies from the CMR database


Elemental Slab Oxygen Adsorption
================================

Summary
-------

Performance in predicting adsorption energies for oxygen on elemental slabs.

Metrics
-------

1. MAE

Mean absolute error of the adsorption energy, over all elements.

2. U MAE

Mean absolute error of the adsorption energy, over elements commonly given a Hubbard U
correction in GGA+U training data, such as the Materials Project (Co, Cr, Fe, Mn, Mo,
Ni, V and W). The reference calculations are PBE throughout, without a Hubbard U
correction, so this metric isolates the error for elements where models trained on
GGA+U data are expected to carry a systematic offset. Excluded from the benchmark
score, since these systems are also included in the MAE.

The choice of elements, and the systematic offset this metric isolates, follow Warford et al. (see Data availability).

3. non-U MAE

Mean absolute error of the adsorption energy, over the remaining elements. Excluded
from the benchmark score, since these systems are also included in the MAE.

Selecting a model shows a periodic table of its signed adsorption energy error
(predicted - reference) for each element, and selecting an element visualises the
corresponding slab with the adsorbed oxygen. The periodic table uses a symlog
colormap, so elements predicted well stay near the midpoint colour while the
worst elements remain distinguishable from one another.

For each slab, two single points are performed.
The first is for the isolated slab and the second is the slab with
an oxygen placed on-top of the site furthest along the slab's normal
direction. The distance between the oxygen and the site is that which
minimizes the energy according to MACE-MatPES-r2SCAN.

Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.

Data availability
-----------------

The benchmark data is from:

* T. Warford, F. L. Thiemann, G. Csányi, "Better without U: impact of selective Hubbard U correction on foundational MLIPs," Machine Learning: Science and Technology, 2026, 7:035033. https://doi.org/10.1088/2632-2153/ae6be5

Input data:

* Elemental slabs were obtained using the Materials Project API. The lowest-surface-energy slab
  of the most stable experimentally observed bulk crystal is chosen. The relaxed slabs were
  submitted to the Materials Project by:

  * R. Tran, Z. Xu, B. Radhakrishnan, D. Winston, W. Sun, K. A. Persson, S. P. Ong, "Surface Energies of Elemental Crystals," Scientific Data, 2016, 3:160080. https://doi.org/10.1038/sdata.2016.80

Reference data:

* PBE single points are performed with the MatPESStatic set, with a cutoff energy of 520 eV, using:

  * A. D. Kaplan, R. Liu, J. Qi, T. W. Ko, B. Deng, J. Riebesell, G. Ceder, K. A. Persson, S. P. Ong, "A Foundational Potential Energy Surface Dataset for Materials," arXiv preprint arXiv:2503.04070, 2025. https://doi.org/10.48550/arXiv.2503.04070
  * S. P. Ong, W. D. Richards, A. Jain, G. Hautier, M. Kocher, S. Cholia, D. Gunter, V. Chevrier, K. A. Persson, G. Ceder, "Python Materials Genomics (pymatgen): A Robust, Open-Source Python Library for Materials Analysis," Comput. Mater. Sci., 2013, 68, 314–319. https://doi.org/10.1016/j.commatsci.2012.10.028


SBH17
=====

Summary
-------

Performance in predicting activation barriers to dissociative chemisorption
from the gas phase, for a set of 16 adsorbate-surface combinations.

Metrics
-------

Error in activation energy (barrier)

For each adsorbate-surface combination, two single points are performed.
One is of the clean surface with the adsorbate in the gas phase far from the surface,
the second is of the transition state structure with the adsorbate at the surface
(minimum barrier geometry to dissociation and chemisorption).

Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.

Data availability
-----------------

Input structures:

* Tchakoua, T., Gerrits, N., Smeets, E. W. F., & Kroes, G. J. (2022). SBH17: Benchmark database of barrier heights for dissociative chemisorption on transition metal surfaces. Journal of Chemical Theory and Computation, 19(1), 245-270.

Reference data:

* Taken from the SI of the publication above (as the main text of the publication discusses mixed levels of theory). Values from the "Medium algorithm" are used in order to be consistent with the structures.

* PBE without dispersion


Graphene Wetting Under Strain
=============================

Summary
-------

Performance in predicting adsorption energies for a water molecule on graphene under varying strain conditions.

Metrics
-------

MAE of adsorption energies

For each combination of water molecule orientation, water-graphene distance, and strain
condition, the adsorption energy is calculated by taking the difference between the
energy of the combined water + graphene system and the sum of individual water and
graphene energies. This is compared to the reference adsorption energy, calculated in the
same way.

MAE of binding energies & lengths

The adsorption energies calculated above are fitted to Morse potentials, to obtain an
effective binding energy and binding length (i.e. minimum of adsorption energy curve) for
each strain condition. This is compared to the reference binding energy & length,
calculated in the same way.

Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.

Data availability
-----------------

Input data:

* Structures were taken from:

  * D. W. Lim, X. R. Advincula, W. C. Witt, F. L. Thiemann, C. Schran, “Strain-Dependent Wetting of Graphene,” Chemical Science (2026). https://doi.org/10.1039/d6sc05377g

Reference data:

* Same as input data
* PBE (with D3 dispersion correction), FHI-aims "intermediate" settings


Cleavage Energy
===============

Summary
-------

Performance in predicting cleavage energies for 36,718 surface configurations
across a wide range of materials and Miller indices.

Metrics
-------

1. Cleavage energy MAE

Accuracy of cleavage energy predictions compared to DFT reference values.

For each surface, the cleavage energy is calculated as
``(E_slab - thickness_ratio * E_bulk) / (2 * A)``, where ``E_slab`` and
``E_bulk`` are single-point energies of the slab and the lattice-matched bulk
unit cell, ``thickness_ratio`` is the number of bulk unit cells in the slab
thickness, and ``A`` is the surface area. Results are reported in meV/A^2.
The mean absolute error is computed over all 36,718 surfaces.

2. Cleavage energy RMSE

Root mean squared error of cleavage energy predictions across all surfaces.

Benchmark speed
------------------

Medium: benchmark involves only single-point calculations, but for 36,718 slab-bulk pairs. Takes roughly 5-20 minutes on GPU or a few hours on CPUs.

Data availability
-----------------

Input data:

* Surface configurations were obtained from the Materials Project, covering
  3,699 unique bulk materials with multiple Miller indices and terminations
  per material. The original unfiltered data source is available at
  Zenodo (DOI: 10.5281/zenodo.10381505).

Reference data:

* DFT cleavage energies calculated using PBE functional.

Publication:

* A. Mehdizadeh and P. Schindler, "Surface stability modeling with universal
  machine learning interatomic potentials: a comprehensive cleavage energy
  benchmarking study," AI for Science 1, 025002 (2025).
  https://iopscience.iop.org/article/10.1088/3050-287X/ae1408


Metal Surface Reconstructions
=============================

Summary
-------

Performance in the predicting surface energy and representing the surface reconstruction.

Metrics
-------

For each slab, a geometry optimization (F_max = 0.05 eV/Å) is performed, where the bottom most layer is fixed. After that three metrics are evaluated:

* Surface energy error (the surface energy is calculated with regard to the bulk and gas phase references)

* Displacement with regard to the reference configuration

* Energetic ranking (using the surface energy)

Benchmark speed
------------------

Medium: tests are likely to take half an hour.

Data availability
-----------------

Input data:

* Stable and metastable Cu(111)O surface reconstructions.

  * Zhu, B., Huang, Y., Lv, J., Huang, W., Lian, Z., Ouyang, R.,  Yang, F. "Dynamic Evolution and Transformation of Copper Oxides on Cu (111)." The Journal of Physical Chemistry C, 2025, 129(29), 13497-13504. https://doi.org/10.1021/acs.jpcc.5c03416

* Stable and metastable Pd/Au reconstructions with C, O and N atoms.

  * Vinogradova, O. V., Reuter, K., Bukas, V. J. "Trends of Pd3Au (111) alloy surface segregation in oxygen, carbon, and nitrogen environments." The Journal of Physical Chemistry C, 2023, 127(45), 22060-22066. https://doi.org/10.1021/acs.jpcc.3c05640

Reference data:

* PBE conjugate gradient geomerty optimizations are performed via VASP, with a cutoff energy of 500 eV.


Copper water interface
======================

Summary
-------

Performance in reproducing the structure, dynamics and dipole fluctuations of liquid
water at a Cu(111) surface, compared to ab initio molecular dynamics. The system is a
four-layer Cu(111) slab (120 Cu atoms) in contact with 165 water molecules (615 atoms
in total), periodic in the surface plane only.

Metrics
-------

Each model is used to run Langevin NVT molecular dynamics at 330 K with a 1 fs
timestep and a friction coefficient of 5 ps\ :sup:`-1`. The thermostat damps the
velocity correlations that the VDOS and VACF scores compare, so it is kept weak.
Hydrogen atoms are given the mass of deuterium and the bottom two Cu layers are held
fixed. The first 50 ps are discarded as equilibration, and the following 300 ps are used
for analysis, with frames stored every 2 fs.

The cell and the bottom two Cu layers are fixed at the reference geometry, so the
in-plane Cu lattice constant is imposed rather than chosen by the model. The top two
layers relax freely, but a model that prefers a different lattice constant cannot
relieve the resulting strain.

The RDF, VDOS, VACF, density profile and integrated dipole profile metrics are curve
similarity scores. For each curve ``f`` (e.g. one element pair's RDF), the model curve
is interpolated onto the reference grid and the score is
``100 * (1 - sum|f_ref - f_model| / (sum f_ref + sum f_model))``, so 100 corresponds
to perfect agreement. Each metric is the mean score over all curves of that type.

1. RDF score

Radial distribution functions for every element pair (Cu-Cu, Cu-O, Cu-H, O-O, O-H and
H-H), computed up to half the shortest cell length.

2. VDOS score

Vibrational density of states for each element (Cu, O and H), obtained from the Fourier
transform of the velocity autocorrelation function.

3. VACF score

Velocity autocorrelation function for each element (Cu, O and H), normalised to one at
zero time, and compared up to a lag of 1 ps, the half-width of the window from which the
VDOS is computed. Longer lags are increasingly dominated by statistical noise. As VACFs
can be negative, absolute values are used in the denominator of the score.

4. Density score

Distributions of O and H atoms along the surface normal, measured from the mean height
of the top Cu layer in each frame (0.1 Å bins from -2 to 35 Å, each normalised to sum
to one).

5. Integrated dipole profile score

The z-component of each water molecule's dipole is estimated with a point-charge model
(-q on O and +q/2 on each H, with q = 0.5562 e), normalised by the surface area, and
assigned to the height of its oxygen above the surface. The integrated profile at height
z is the frame-averaged sum of the dipoles of all molecules below z, evaluated from 0 to
35 Å.

6. Dipole standard deviation error

The total z-dipole of the water per unit surface area (e/Å) is calculated for every
frame with the same point-charge model. The metric is the absolute difference between
the standard deviation of this distribution and that of the reference.

7. Fraction of breakdown candidates

The fraction of frames whose total z-dipole per unit area lies outside the window
-0.0197 to 0.0117 e/Å. Outside this window, the dipole is estimated to be large enough
to close the band gap of the interfacial water, which signals the unphysical dipolar
alignment (false metallisation) seen in short-ranged models.

Benchmark speed
---------------

Very slow: 350,000 MD steps (350 ps at a 1 fs timestep) of a 615-atom system.
Estimated runtime with ``mh-1-omol`` is approximately one day.

Data availability
-----------------

Input data:

* Copper water interface structure from Ab-Initio molecular dynamics using the PBE-D3 level in CP2K. See [1].

Reference data:

* Ab initio molecular dynamics of the same system, run with CP2K at the PBE-D3 level.
  Section S1.0.1 of [1] does not specify the D3 damping variant.
* The dipole window used for breakdown candidates, and the point-charge model, follow:

  * [1] I. J. Parker, M. J. Hoffmann, W. J. Baldwin, S. Han, S. Gupta, K. D. Fong,
    A. Michaelides, C. Schran, S. De, and G. Csányi, "False Metallization in
    Short-Ranged Machine Learned Interatomic Potentials," arXiv preprint
    arXiv:2603.04228, 2026. https://doi.org/10.48550/arXiv.2603.04228

* RDF, VDOS and VACF analysis is adapted from:

  * C. Schran, F. L. Thiemann, P. Rowe, E. A. Müller, O. Marsalek, and A. Michaelides,
    "Machine learning potentials for complex aqueous systems made simple," Proc. Natl.
    Acad. Sci. U.S.A., vol. 118, e2110077118, Sept. 2021.
    https://doi.org/10.1073/pnas.2110077118


Surface Alloy Reorganisation
============================

Summary
-------

Performance in predicting reaction energies and barriers for mechanisms involving metal dopants at terraces and step edge defects.

Metrics
-------

1. Reaction energy MAE

   Mean Absolute Error (compared to PBE DFT reference data) for the reaction energy of all reactions not involving identical initial and final states (up to symmetry)
   Reaction energies are calculated as the energy of the final state minus the energy of the initial state for each mechanism.

2. Reaction barrier MAE

   Mean Absolute Error (compared to PBE DFT reference data) for the reaction barrier of all reactions.
   Reaction barriers are calculated as the energy of the transition state minus the energy of the initial state for each mechanism.

Thresholds
----------

The barriers and energies are assessed to identify the contribution of each mechanism to
the overall surface reorganisation, following
`Nanoscale (2026) 18(18), 9709-9722 <https://doi.org/10.1039/d5nr05517b>`_.

The diffusion barrier is itself on the order of 5 kJ/mol, so an error of that magnitude
is expected to make little difference to the frequency at which a mechanism occurs, and
is taken as the ``good`` threshold. An error of 40 kJ/mol in a barrier, by contrast,
substantially changes how often the mechanism occurs and is likely to lead to incorrect
conclusions about the structure of the surface, and is taken as the ``bad`` threshold.
Reaction energies are assessed against the same thresholds; note that reaction energies
and barriers have different magnitudes and different error distributions, so this is a
choice of a common scale rather than a separately derived one.

Benchmark speed
---------------

Fast: tests are likely to take roughly a minute (about 20 seconds on a NVIDIA GeForce RTX 5080 for mace-mh-1-omat).

Data availability
-----------------

Input data:

* Structures for local minima and transition states, optimised with optB86b-vdW as a reference method.

  * Karageorgiou I., Michaelides A., Berger F. "Mechanisms for the formation of active sites in single-atom alloys." Nanoscale, 2026, 18(18), 9709-22. https://doi.org/10.1039/d5nr05517b

Reference data:

* PBE single-point DFT calculations are performed using VASP, with a plane-wave energy cutoff of 400 eV.


Metal Water Interfaces
======================

Summary
-------

Performance in reproducing the structure of liquid water at five fcc(111) metal
surfaces (Ag, Au, Pd, Pt and Rh), compared to the ab initio molecular dynamics of
Domínguez-Flores et al. [1], the reference for the density and RDF scores. A similar
comparison of ML water density profiles against this AIMD appears in [2]. Each system
is a 6x6, five-layer slab (180 metal atoms) in contact with a film of 144 water
molecules (612 atoms in total), with 15 Å of vacuum above the water, periodic in the
surface plane only.

Metrics
-------

For each system, each model is used to run Langevin NVT molecular dynamics with a 1 fs
timestep, at the reference temperature (298 K) and friction (5 ps⁻¹), with the bottom
two metal layers held fixed. The reference AIMD did not deposit its hydrogen mass
(POMASS) or timestep (POTIM), so the standard hydrogen mass (1.008 u) is assumed, and
the 1 fs timestep is inferred from the trajectory length and the reported 40 ps of
production. The first 50 ps are discarded as equilibration, and the following 300 ps
are used for analysis, with frames stored every 10 fs. These lengths follow the copper
water interface benchmark, as shorter runs may not converge the density profiles; the
model runs are therefore longer than the 40 ps reference trajectories.

The first two metrics are curve similarity scores, as for the copper water interface.
For each curve ``f``, the model curve is interpolated onto the reference grid and the
score is ``100 * (1 - sum|f_ref - f_model| / (sum f_ref + sum f_model))``, so 100
corresponds to perfect agreement. Each is the mean score over all curves of that type
and all five systems, so a model whose MD fails on any system scores NaN for both. A
run fails if its MD raises, if its final positions are not finite, or if its atoms
spread over more than the cell height along z (atoms escaping across the vacuum). A run
counts as complete only if its run log records it as completed, or it has no run log
(results from before run logging) and no failure marker, and its trajectory holds every
stored production step (one frame every 10 steps, including the first). A model with
any run that is missing, still running, stale or could not start (for example, its
calculator could not be set up) is left blank rather than scored. The mock calculation
runs no MD: it stages the reference files, and the analysis skips until it has
completed.

1. Density score

Distributions of O and H atoms along the surface normal, measured from the mean height
of the top metal layer in each frame (0.1 Å bins from -2 to 35 Å, each normalised to
sum to one), compared to the same profiles computed from the AIMD of [1].

2. RDF score

Radial distribution functions for every element pair (metal-metal, metal-O, metal-H,
O-O, O-H and H-H), computed up to half the shortest cell length, compared to the same
RDFs computed from the AIMD of [1].

3. Stable runs

Percentage of the five systems whose MD completed. This metric is reference-free, and
has zero weight: it is shown alongside the scores, but does not change them. It is
blank under the same conditions as the scores.

Thresholds
----------

The thresholds are provisional:

* Density and RDF scores. ``good`` is 100 (identical curves). The sampling noise of the
  40 ps reference trajectories has not been measured yet, so ``good`` does not yet allow
  for it. ``bad`` is 80, a 20% normalised curve error, as for the copper water
  interface: at that level, peak positions or layer populations are visibly wrong.
* Stable runs. ``good`` is 100. ``bad`` is 60: a model that fails on two of the five
  surfaces cannot be relied on for MD of metal/water interfaces.

Once the reference noise is measured (scoring one half of each AIMD trajectory against
the other), ``good`` will be set to that noise floor.

Computational cost
------------------

Very slow: 50,000 MD steps (50 ps at a 1 fs timestep) of a 612-atom system, for each of
the five systems.

Estimated runtime with ``mace-mh-1-omat`` plus D3 on one H200 GPU is approximately 3.6 h
per system (0.26 s per step), with D3 on the same device as the model.

Data availability
-----------------

Input data:

* Initial structures and topologies for each surface, prepared from the reference
  AIMD data of [1].

Reference data:

* AIMD of [1], run with VASP at the RPBE-D3 level (zero damping), 400 eV cutoff,
  Γ-point sampling and a dipole correction. Each trajectory has at least 5 ps of
  thermalisation followed by 40 ps of production at 298 K. The O and H density
  profiles and RDFs are computed from these trajectories with the same analysis as
  the models. The AIMD data are available under CC BY 4.0 at
  https://doi.org/10.23729/f700b740-e5a3-4c6c-a636-2d52b74b99b5.

  * [1] F. Domínguez-Flores, T. Kiljunen, A. Groß, S. Sakong, and M. M. Melander,
    "Metal–water interface formation: Thermodynamics from ab initio molecular dynamics
    simulations," J. Chem. Phys., vol. 161, 044705, 2024.
    https://doi.org/10.1063/5.0220576
  * [2] S. J. Sahoo, M. Maraschin, J. B. Varley, D. S. Levine, Z. Ulissi, C. L. Zitnick,
    W. Takemura, J. A. Gauthier, N. Govindarajan, and M. Shuaibi, "Insights into CO
    dimerization at electrified Cu interfaces from large-scale machine learning
    simulations," arXiv preprint arXiv:2509.17862, 2025 (v2, 2026).
    https://doi.org/10.48550/arXiv.2509.17862

Caveats
-------

* Ru(0001), also shown in [2], is excluded, as its reference data could not be traced.
* The Rh(111) reference trajectory contains one OH⁻/H₃O⁺ pair formed by water
  splitting. It is kept, so this reference is not pure water.
* The reference is RPBE with D3 zero damping. Most models are trained on PBE-level
  data, and models trained without dispersion have D3 added at runtime with BJ damping
  and PBE parameters by default, so neither the functional nor the D3 damping matches
  the reference. Water structure at metal surfaces is sensitive to both. The D3 setup
  also differs: [1] used a 10 Å cutoff and excluded metal atoms below the top layer,
  while ML-PEG applies D3 to every atom with a 40 Bohr (about 21 Å) cutoff.
* The cell and the bottom two metal layers are fixed at the reference geometry, so the
  in-plane lattice constant is imposed rather than chosen by the model.
* The reference trajectories are 40 ps long, against 300 ps for the models, so the
  scores include the statistical noise of the reference profiles.


MgO(100)/Water Interface
========================

Summary
-------

Performance in predicting vertical interfacial proton-transfer energy differences at
the periodic MgO(100)/water interface across 48 charge-neutral configuration pairs
on a two-layer MgO(100) slab (36 Mg and 36 O atoms; 18 surface Mg sites;
12.66 × 12.66 × 30.0 Å³ cell), split evenly into two
subsets where only a single proton is displaced per pair:

1. **Hydroxide-layer subset** (24 pairs, 90 atoms): vertical proton-transfer energy
   differences :math:`\Delta E_{\mathrm{L1/L2}} = E(\mathrm{B}) - E(\mathrm{A})`
   between State A (:math:`\mathrm{L2\text{-}OH}^- + \mathrm{L1\text{-}H}_2\mathrm{O}`)
   and State B (:math:`\mathrm{L2\text{-}H}_2\mathrm{O} + \mathrm{L1\text{-}OH}^-`).
2. **Dissociation subset** (24 pairs, 117--135 atoms, 15--21 water molecules /
   0.83--1.17 monolayers): vertical proton-transfer energy differences
   :math:`\Delta E_{\mathrm{diss}} = E(\mathrm{D}) - E(\mathrm{M})` along an
   :math:`\mathrm{O}_w\text{--}\mathrm{O}_s` hydrogen bond between molecular State M
   and dissociated State D.

Metrics
-------

1. L1/L2 MAE

Mean absolute error of :math:`\Delta E_{\mathrm{L1/L2}}` across the 24 hydroxide-layer
pairs relative to composite CP2K RPA@PBE0/CBS references (good = 10 meV, bad = 60 meV,
weight = 1.0). The good threshold reflects sub-:math:`k_{\mathrm{B}}T` / DFT-baseline
accuracy (12–17 meV for standard functionals), whereas 60 meV (:math:`\approx k_{\mathrm{B}}T \ln 10`
at 300 K) corresponds to an order-of-magnitude error in the L1/L2 hydroxide population
ratio.

2. Dissoc MAE

Mean absolute error of :math:`\Delta E_{\mathrm{diss}}` across the 24 dissociation
pairs relative to CP2K revPBE0-D3(0)/ADMM references (good = 50 meV, bad = 300 meV,
weight = 1.0). The good threshold (~1 kcal/mol) represents chemical accuracy for
interfacial proton transfer across the 5.7 eV energy span, whereas 300 meV indicates
large qualitative errors in dissociation energetics.

3. L1/L2 Abs Mean Bias and Dissoc Abs Mean Bias

Magnitudes of the mean signed errors :math:`|\langle \Delta E_{\mathrm{pred}} - \Delta E_{\mathrm{ref}} \rangle|`
on each subset, reported alongside as unscored diagnostics (weight = 0.0) with the same
reference scales (10/60 meV and 50/300 meV).

Benchmark speed
---------------

Fast: 96 single-point energy evaluations total, taking ~10–30 s for representative
models such as ``mace-mp-0b3`` or ``uma-s-1p2p1`` on a single NVIDIA RTX 5080 GPU.

Data availability
-----------------

Input data:

* 48 paired MgO(100)/water interface configurations (two-frame extxyz files) sampled
  from finite-temperature (300 K and 400 K) interfacial molecular dynamics trajectories
  generated by Shu Yang (University of Cambridge) for this benchmark (unpublished),
  archived in ``mgo_water_interface.zip`` on STFC S3.

Reference data:

* Unpublished CP2K reference energies computed by Shu Yang (University of Cambridge)
  for this benchmark:

  - Hydroxide-layer subset: composite CP2K RI-RPA@PBE0/CBS energies under 2D (:math:`xy`)
    periodicity (RI-RPA@PBE0/TZ with TZ :math:`\to` QZ extrapolation from RPA@PBE and
    RPA@PBE0/QZ calibration checks).
  - Dissociation subset: CP2K revPBE0-D3(0)/ADMM energies (5 Å truncated exchange,
    3D periodicity).
