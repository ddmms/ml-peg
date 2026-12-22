====
NEBs
====

Li diffusion
============

Summary
-------

Performance in predicting activation energies of Li diffusion along the [010] and [001]
directions of LiFePO_4.

Metrics
-------

1. [010] (path B) energy barrier error

The initial and final structures for the diffusion of lithium along [010] are created
through deletion an atom from the initial structure. These structures are relaxed,
and the Nudged Elastic Band method is used to calculate the energy barrier. This is
compared to the reference activation energy for this path.


2. [001] (path C) energy barrier error

The initial and final structures for the diffusion of lithium along [001] are created
through deletion an atom from the initial structure. These structures are relaxed,
and the Nudged Elastic Band method is used to calculate the energy barrier. This is
compared to the reference activation energy for this path.

Benchmark speed
------------------

Fast: the benchmark takes around one minute for ``mace-mp-0a`` on an A100 GPU.


Data availability
-----------------

Input structure:

* Downloaded from Materials Project (mp-19017): https://doi.org/10.17188/1193803

Reference data:

* Manually taken from https://doi.org/10.1149/1.1633511.
* GGA (Perdew-Wang) exchange correlation functional

Si defects
==========

Summary
-------

Performance in predicting DFT singlepoint energies and forces along fixed nudged-elastic-band
(NEB) images for a silicon interstitial migration pathway.

Metrics
-------

For each of the three NEB datasets (64 atoms, 216 atoms, and 216 atoms di-to-single), MLIPs are
evaluated on the same ordered NEB images as the reference.

1. Energy MAE

Mean absolute error (MAE) of *relative* energies along the NEB, shifting image 0 to 0 eV
for both the DFT reference and the MLIP predictions.

2. Force MAE

Mean absolute error (MAE) of forces across all atoms and images along the NEB.

Benchmark speed
------------------

Fast: the benchmark takes around one minute for ``mace-mp-0a`` on an A100 GPU.

Data availability
-----------------

Input/reference data:

* Reference extxyz trajectories (including per-image DFT energies and forces) are distributed as a
  separate zip archive and downloaded on-demand from the ML-PEG data store.
  The calculation script uses the public ML-PEG S3 bucket to retrieve these inputs.
* The reference DFT energies/forces come from Quantum ESPRESSO (PWscf) single-point calculations
  with:

  - Code/version: Quantum ESPRESSO PWSCF v.7.0
  - XC functional: ``input_dft='PBE'``
  - Cutoffs: ``ecutwfc=30.0`` Ry, ``ecutrho=240.0`` Ry
  - Smearing: ``occupations='smearing'``, ``smearing='mv'``, ``degauss=0.01`` Ry
  - SCF convergence/mixing: ``conv_thr=1.0d-6``, ``electron_maxstep=250``, ``mixing_beta=0.2``,
    ``mixing_mode='local-TF'``
  - Diagonalization: ``diagonalization='david'``
  - Symmetry: ``nosym=.false.``, ``noinv=.false.`` (symmetry enabled)
  - Pseudopotential: ``Si.pbe-n-kjpaw_psl.1.0.0.UPF`` (PSLibrary)

  K-points by case:

  - 64 atoms: Γ-only (``K_POINTS automatic 1 1 1 0 0 0``)
  - 216 atoms: Γ-only (``K_POINTS gamma``)
  - 216 atoms di-to-single: Γ-only (``K_POINTS gamma``)

Oxygen adatom diffusion on 2D TMDs
==================================

Summary
-------

Performance in predicting diffusion barriers for oxygen adatom migration on monolayer 2D transition metal dichalcogenide (TMD) surfaces.

Metrics
-------

1. Diffusion barrier error

The diffusion barrier is defined as the maximum energy along the climbing-image NEB
(cNEB) minimum energy path (MEP), relative to the initial state energy. This is
compared to the reference DFT-PBE calculated barrier for each material.

The benchmark includes the following 2D TMD materials (2H phase):

* MoS₂
* MoSe₂
* MoTe₂
* WS₂
* WSe₂
* WTe₂

For each material, the endpoints are first relaxed using LBFGS until the maximum force
component is below 0.1 eV/Å or 100 steps is reached. The cNEB band is constructed with
11 images, and interpolation is attempted with pymatgen's structure interpolation,
falling back to ASEs interpolation if any exceptions are raised during optimisation,
which is carried out by ASE's NEBOptimizer.


Benchmark speed
------------------

Fast: the benchmark takes around one minute per model on an A100 GPU.

Data availability
-----------------

Input structures:

* Primitive cells can downloaded from the Materials Project (2H bulk structures):

  - MoS₂: mp-2815 https://legacy.materialsproject.org/materials/mp-2815/
  - MoSe₂: mp-1634 https://legacy.materialsproject.org/materials/mp-1634/
  - MoTe₂: mp-602 https://legacy.materialsproject.org/materials/mp-602/
  - WS₂: mp-224 https://legacy.materialsproject.org/materials/mp-224/
  - WSe₂: mp-1821 https://legacy.materialsproject.org/materials/mp-1821/
  - WTe₂: mp-1019322 https://legacy.materialsproject.org/materials/mp-1019322/

* Chalcogen-chalcogen thicknesses extracted from these bulk structures by computing intra-layer vertical separations.
* In-plane lattice constants manually extracted from Liu et al. (see reference data below):
    - MoS₂ 3.183 Å, MoSe₂ 3.318 Å, MoTe₂ 3.547 Å, WS₂ 3.182 Å, WSe₂ 3.317 Å, WTe₂ 3.551 Å.
* Monolayer 6x6x1 supercells built using ASE ``build.mx2`` (https://wiki.fysik.dtu.dk/ase/ase/build/surface.html#ase.build.mx2) using the lattice constants and thicknesses reported here.
* End pairs created by placing an oxygen adatom in adjacent sites with initial heights of around 1.5-1.7 Å depending on the chalcogen atom.
* Structures are then relaxed by the foundation model being tested.

Reference data:

* Manually taken from https://doi.org/10.1039/C4RA17320A
* GGA (PBE) exchange correlation functional


OC20NEB
=======

Summary
-------

Performance in running NEB for surface reactions on multiple catalytic surfaces from OC20NEB dataset.

Metrics
-------

1. Reaction energy difference compared to DFT reference

2. Activation barrier difference compared to DFT reference

3. NEB convergence

Benchmark speed
------------------

Very slow: tests may take over 10 hours to run on GPU.


Data availability
-----------------

Input structure:

* OC20NEB dataset : https://dl.fbaipublicfiles.com/opencatalystproject/data/oc20neb/oc20neb_dft_trajectories_04_23_24.tar.gz

Reference data:

* Manually taken from https://doi.org/10.1021/acscatal.4c04272
* GGA RPBE exchange correlation functional


Grambow organics
================

Summary
-------

Performance in converging nudged elastic band (NEB) simulations for 100
elementary organic reactions sampled from the Grambow dataset, involving small
neutral molecules containing H, C, N and O. The benchmark assesses whether a
model can produce a stable, converged reaction path and accurate forward barriers.

Metrics
-------

The reactant and product structures of each reaction are first minimised for up
to 50 steps each. A NEB simulation with 10 images is then run between the
minimised endpoints for up to 500 steps, using the provided transition state
structure to build the initial path. This is followed by up to a further 500
climbing-image NEB steps from the resulting images.

1. Convergence rate

A reaction counts as converged when the maximum force of the final climbing-image
NEB falls below 0.05 eV/Å. The reported metric is the fraction of the 100 reactions
that converged. If any simulation errors or is missing, the metric is reported
as NaN.

2. Barrier height MAE

Mean absolute error of the forward barrier, calculated as the highest final NEB
image energy minus the reactant energy, against the DFT transition-state barrier.
All reactions contribute, including unconverged paths as barrier estimates.
Missing reactions or invalid energies give NaN rather than an error over only
successful reactions.


Benchmark speed
---------------

Very slow: approximately 12-24 hours per model for 100 NEB calculations,
depending on hardware and convergence. Each reaction uses 10 images, up to
500 ordinary and 500 climbing-image NEB steps, plus up to 50 minimisation
steps per endpoint.

Data availability
-----------------

Input structures:

* Grambow, C.A., Pattanaik, L. & Green, W.H. Reactants, products, and
  transition states of elementary chemical reactions based on quantum
  chemistry. Sci Data 7, 137 (2020). DOI: 10.1038/s41597-020-0460-4

Reference data:

The input geometries come from calculations at the
:math:`\omega B97X-D3/def2-TZVP` level of theory. The barrier metric compares
against energies at this level of theory. The benchmark protocol is adapted from
MLIP Audit, which is credited through the test suite citation.


Al2O3 defects
=============

Summary
-------

Performance in predicting DFT singlepoint energies, migration barriers, and forces
along fixed nudged-elastic-band (NEB) images for substitutional dopant migration in
:math:`\alpha\text{-Al}_2\text{O}_3`.

Metrics
-------

MLIPs are evaluated on the 152 CASTEP PBE single points reported in the MACE-MP paper:
22 dopant migration paths (Si, S, Ti, V, Cr, Fe, Co, Ni, Cu, Y, Ag, Pt) in a 120-atom
:math:`2\times 2\times 1` :math:`\alpha\text{-Al}_2\text{O}_3` supercell (one dopant atom
plus one neighbouring vacancy, 119 atoms per frame). The paths are fixed 51-image NEBs
obtained with MACE-MP-0b3; images 0, 10, ..., 50 and the highest-energy image of each path
were evaluated with DFT. As in the silicon interstitial benchmark, this tests only the
sampled MACE-MP-0b3 paths, not whether each model recovers the DFT minimum-energy path.

1. Force MAE

Component-wise mean absolute error (MAE) of forces across all atoms and images
along the dopant NEB paths. The corresponding root-mean-square error (Force RMSE) is
also reported, unscored, for comparison with the MACE-MP paper (0.35 eV/Å for
MACE-MP-0b3).

2. Relative Energy MAE

Mean absolute error (MAE) of relative single-point energies along each dopant NEB
path, shifting image 0 to 0 eV for both reference and prediction and evaluating over
images :math:`i > 0`.

3. Barrier MAE

Mean absolute error (MAE) of forward migration barrier heights
(:math:`\max_i(E_i - E_0)`) across all dopant NEB paths.

Benchmark speed
---------------

Fast: 152 single-point evaluations take ~9 seconds for ``mace-mp-0a`` on an A100 GPU
(and ~2 minutes for ``mace-mp-0b3`` on a laptop CPU, float64).

Data availability
-----------------

Input/reference data:

* Reference frames (CASTEP PBE energies and forces, in CASTEP atom ordering, labelled
  by ``NEB_label`` and ``NEB_index``) are distributed as a zip archive downloaded on-demand
  from the ML-PEG S3 store (``inputs/nebs/al2o3_defects/al2o3_defects.zip``), built with
  ``ml_peg/calcs/nebs/al2o3_defects/data_generation/build_reference.py``.
* Reference DFT single-point calculations come from the MACE-MP study
  (Batatia et al., 2025) using spin-polarised CASTEP PBE with EDFT, 520 eV plane-wave
  cutoff, 0.05 :math:`\text{\AA}^{-1}` k-point spacing and 0.05 eV smearing.


Al2O3 NEB stability
===================

Summary
-------

Path-finding stability of MLIPs on live, model-driven dopant migration NEBs in a
120-atom :math:`2\times 2\times 1` :math:`\alpha\text{-Al}_2\text{O}_3` supercell.

Metrics
-------

For each dopant and substitution site (default: Y at Al site 0 and O site 12), all
in-cell nearest neighbours within a 2.0 Å dopant cutoff define candidate vacancy-hop
paths. Each model relaxes both endpoints (fixed cell, 10 steps) and runs a short
5-image, 10-step ASE-interpolated NEB via ``janus-core``.

1. NEB failure rate

Fraction of dopant-hop NEBs that fail stability sanity checks: crashing or producing
non-finite/unphysical initial endpoint forces (:math:`> 10^4\ \text{eV/\AA{}}`),
exhibiting a barrier above the higher endpoint
(:math:`\text{barrier} - \max(\Delta E, 0)`) exceeding 5.0 eV, exceeding 50 eV in
:math:`|\Delta E|`, or exceeding 50 eV/Å in final maximum force. Incomplete sweeps
missing any expected hop are reported as NaN.

Benchmark speed
---------------

Fast: takes ~2.2 minutes for ``mace-mp-0a`` (33 Y hops, float64) on an A100 GPU.

Data availability
-----------------

Input structure:

* :math:`\alpha\text{-Al}_2\text{O}_3` conventional cell from Materials Project
  (``mp-1143``), bundled in ``ml_peg/calcs/nebs/al2o3_neb_stability/data/al2o3_mp-1143.xyz``.
* Adapted from the alumina dopant NEB protocol in Batatia et al. (2025).
