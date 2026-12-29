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


Wadsley-Roth Li diffusion
=========================

Summary
-------

Performance in predicting energy barriers for Li diffusion in Wadsley-Roth oxides, a
family of fast-charging battery anode materials. The benchmark contains 127 Li hops
in 14 structures containing Nb, O, and optionally Fe, Mo, P, Ti, V, or W, with 93 to
211 atoms each.

Metrics
-------

The first and last images of each DFT band are relaxed with a fixed cell, to a maximum
force of 0.01 eV/Å. A band with four times as many images as the DFT band is then
interpolated between them using the image dependent pair potential, and optimised using
the improved tangent NEB method to a maximum force of 0.1 eV/Å. A climbing image is not
used for the MLIPs, as the band is finely spaced.

1. Barrier MAE

Mean absolute error of the forward and reverse barriers, calculated as the highest
image energy minus the energy of the first and last images, respectively. Hops with
unconverged NEBs are included, using the energies of the final band. A band that breaks
down during optimisation can therefore dominate this error.

2. Reaction Energy MAE

Mean absolute error of the energy of the last image minus the energy of the first.
Hops with unconverged NEBs are included.

3. Unconverged Percentage

Percentage of hops for which the NEB failed, or did not converge within 800 FIRE steps
followed by 1000 LBFGS steps. This is a diagnostic to help interpret the errors, and has
no weight in the score by default.

If the calculation fails for any hop, leaving no energies, both errors are undefined for
that model.

If both end points relax to the same minimum, the model does not predict a hop. The
barrier is then approximately zero, and is included in the errors.

Benchmark speed
---------------

Very slow: the 127 hops require bands of 24 to 36 images. Each material is run as a
separate case, so interrupted calculations can be resumed using ``--skip-completed``.

Data availability
-----------------

Input structures and reference data:

* Climbing image NEB calculations performed for this dataset, using PBE, with Hubbard U
  corrections where applicable. Six hops with both forward and reverse barriers
  below 20 meV are excluded.

Related work that inspired this benchmark:

* C. Sturgill, M. Kumar, N. Karimitari, et al., 'Role of Wadsley Defects and Cation
  Disorder to Enhance MoNb12O33 Diffusion', Advanced Energy Materials 16, e06454 (2026).
  DOI: 10.1002/aenm.202506454
