===========
Physicality
===========

Locality
========

Summary
-------

Performance in respecting locality, by measuring deviations from a neglible interactions
between acetone and distance atoms.

Metrics
-------

1. Maximum difference in force due to "ghost atoms"

Forces on an isolated acetone molecule are calculated, and the forces on the same atoms
are calculated after 20 Ne atoms are placed in a 60 Å cubic box, at least 40 Å from the
acetone's centre of mass. The magnitude of the maximum difference in force is reported.

2. Mean difference in force due to a distance hydrogen

Forces on an isolated acetone molecule are calculated, and the forces on the same atoms
are calculated after a single hydrogen atom is placed between 20 and 50 Å from the
acetone's centre of mass. This is repeated for 30 different random placements of the
hydrogen atom, the mean force difference on the acetone atoms is calculared.

3. Standard deviation in force due to a distance hydrogen

Same as (2), but the standard deviation of the force difference on the acetone atoms is
calculated.


Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.


Data availability
-----------------

None required.


Extensivity
===========

Summary
-------

Performance in respecting extensivity, by measuring differences in energy between
isolated systems, and the same systems combined, but significantly separated.

Metrics
-------

1. Absolute energy difference between isolated and combined slabs

The energy of two isolated slabs is calculated, and the energy of the combined system,
with the two slabs separated by 100 Å is calculated. The absolute energy difference
between the sum of the isolated slabs and that of the combined system is calculated.


Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.


Data availability
-----------------

None required.


Diatomics
=========

Summary
-------

This benchmark probes the short- to medium-range behaviour of every homonuclear and
heteronuclear diatomic pair in the periodic table. Each MLIP is evaluated on a 100-point
linear distance grid spanning 0.18-6.0 Å and the resulting energies and projected forces
are analysed for unphysical oscillations.

Metrics
-------

1. Force flips

   Average number of times the projected bond force changes sign. Forces are projected
   onto the bond axis and values below :math:`10^{-2}` eV/Å are rounded to zero to avoid
   counting noise-induced flips. A smooth curve should switch from attraction to repulsion
   only once at the minimum.


2. Energy minima

   Mean count of distinct minima in the energy-distance profile. Local minima are
   found from the second derivative, where a physical diatomic should show a single
   minimum.


3. Energy inflections

   Mean number of inflection points obtained from the second derivative of the energy
   curve. Inflections are flagged when the second derivative changes sign with a
   tolerance of 0.5 eV/Å² to avoid counting noise-induced inflections. A physical diatomic
   curve should show one inflection point.

4. :math:`\rho(E, \text{repulsion})`

   Spearman correlation between atomic separation and energy on the repulsive side of the well
   (bond lengths ≥ the equilibrium spacing). A perfect diatomic curve should show a strong
   negative correlation, so a value of -1, indicating that as atoms get further apart, the energy
   decreases.

5. :math:`\rho(E, \text{attraction})`

   Spearman correlation between distance and energy on the attractive side (bond lengths
   shorter than the equilibrium spacing). A perfect diatomic curve should show a strong
   positive correlation, so a value of +1, indicating that as atoms get closer together, the
   energy increases.

Metrics 6-10 compare the homonuclear curves of H to U with PBE reference curves and are
averaged over those pairs. Metric 11 compares the forces of a model with its own energies
for the same pairs. They are defined as in Matbench Discovery [1], whose values
differ slightly because it samples the models at different separations. Both leave out
Po, At, Rn, Fr and Ra, which the Materials Project and models trained on its elements do
not cover, so that all models are averaged over the same pairs.

Pairs for which a model returns no energy at all are skipped as unsupported elements. If
a model fails at only some of the compared separations of a pair, or its curve ends
early, the affected metrics are NaN for that model, rather than averages over the pairs
that worked.

Energies are set to zero at 6 Å, the largest reference separation. PBE is not fully
dissociated there (the energy still changes by 0.08 eV between 5 and 6 Å for the median
pair, and by up to 0.36 eV), so part of each energy error is a constant offset, which a
model with a cutoff of 6 Å or less cannot avoid.

Metrics 6-9 and 11 leave out the repulsive wall by starting at the first reference separation at
which the PBE energy is at most 5 eV. Without such a cap, six pairs with steep walls (He,
Ne, Ar, Kr, Xe and F) contribute about a third of the energy MAE of the median model on
Matbench Discovery, and 6% with it. The 5 eV is a convention: caps of 2 and 10 eV give
nearly the same rankings of the 59 models there (Spearman correlations above 0.97).

6. Energy MAE vs PBE

   Mean absolute energy error at 200 evenly spaced separations of the compared range, to
   which both curves are interpolated linearly.

7. Force MAE vs PBE

   Mean absolute error of the force on an atom, averaged in the same way. It is the
   absolute error along the bond plus the absolute values of the two components
   perpendicular to it, which are zero by symmetry but not for all non-equivariant
   models. The sum is not divided by three, as that would dilute the error along the
   bond.

8. Bond length error

   Absolute error of the equilibrium bond length, from a quadratic fit to the five points
   around the lowest one of each curve. Only pairs bound by at least 0.05 eV in PBE are
   included, which leaves out the noble gases and Hg\ :sub:`2`. The lowest point is
   searched over the whole compared range, so a model that does not bind a pair has its
   minimum at an end of the range and an error of several Å (as for F\ :sub:`2` with some
   models), and a few such pairs can dominate the mean.

9. Well depth error

   Absolute error of the depth of the lowest point relative to the energy at 6 Å, for the
   same pairs.

10. Wall distance error

    Mean absolute error of the separations at which the repulsive wall is 1, 5, 10, 20,
    50 and 100 eV above the well minimum, skipping the energies that the PBE curve does
    not reach. Each curve is followed inwards from its own minimum in the compared range
    to its shortest separation (0.18 Å for the models), and the separation at which it
    first reaches each energy is interpolated linearly between the two points around it.
    A model has no wall at an energy that it never reaches, or before which it falls that
    far below the well (a hole) or returns no energy. That counts as a wall at zero
    separation, an error of the full reference separation.

11. Force-energy mismatch

    Mean absolute difference between the force along the bond and the negative slope of the
    model's own energy curve. The energy change between neighbouring separations is compared
    with the work done by the forces, interpolated with a cubic spline, and the absolute
    differences are summed and divided by the length of the compared range. It is near zero
    for models that derive their forces from the energy, unless their energy jumps between
    sampled separations, for instance at the cutoff. Unlike for the other metrics, the median
    over the pairs is reported, as single exploding curves would otherwise decide the value.

The good and bad thresholds of metrics 6-11 do not depend on any MLIP. Good is the mean
error of r\ :sup:`2`\ SCAN curves from the same source as the PBE ones [1], as a model that
close to PBE differs from it no more than another density functional does. Bad is the mean
error of a guess that ignores the elements: no interaction at all for the energy and
force, and the median PBE value for every pair for the bond length, well depth and wall
distance. For the force-energy mismatch, good is that of the r\ :sup:`2`\ SCAN curves
themselves, and bad that of the PBE energies combined with zero forces. All are rounded:

.. list-table::
   :header-rows: 1

   * - Metric
     - r\ :sup:`2`\ SCAN
     - Good
     - Guess
     - Bad
   * - Energy MAE (eV)
     - 0.19
     - 0.2
     - 0.82
     - 0.8
   * - Force MAE (eV/Å)
     - 0.26
     - 0.25
     - 2.07
     - 2.0
   * - Bond length (Å)
     - 0.13
     - 0.15
     - 0.67
     - 0.7
   * - Well depth (eV)
     - 0.42
     - 0.4
     - 1.51
     - 1.5
   * - Wall distance (Å)
     - 0.026
     - 0.03
     - 0.26
     - 0.25
   * - Force-energy mismatch (eV/Å)
     - 0.028
     - 0.03
     - 1.89
     - 2.0

Benchmark speed
------------------

Slow: expected to take hours to run on GPU, or around one day for slower MLIPs.

Data availability
-----------------

Click a metric to select its model and plot. The gallery shows model predictions as solid lines and PBE as dashed lines for scored homonuclear pairs. Click a pair to compare the curves at full size. Switch between energy and the force on the second atom projected along the bond. Clear the pair selection to return to the table.

PNG and SVG export the selected plot. CSV and JSON include both quantities on each source's original distance grid. Each pair's ``view`` is ``homonuclear`` or ``heteronuclear``. The top-level JSON ``view`` is ``mixed`` when both occur. CSV labels the reference rows as ``PBE`` in the ``model`` column. JSON nests the reference under ``pbe`` for each matching pair. When updating an existing deployment, rerun the diatomics analysis to generate ``curves/pbe.json`` alongside the model curves.

Diatomics are generated in ASE. The PBE reference curves were computed with VASP for
Matbench Discovery [1]: 48 to 50 separations from about 0.8 covalent radii to 6 Å in a 15 Å box,
taking the lowest energy over constrained spin states at each separation.

[1] Riebesell, J. et al. "A framework to evaluate machine learning crystal stability
predictions." Nature Machine Intelligence 7, 836-847 (2025).


Oxidation States
================

Summary
-------

Examines the model's ability to capture different oxidation states of Fe in aqueous solution [1, 2]. Two systems containing Fe 2Cl (Fe+2 state) and Fe 3Cl (Fe+3 state) in water are simulated at 300K for 20ps with NVT MD.
The solvation cell is expected to be tighter for iron in the Fe+3 state. This effect, if an MLIP can correctly capture the Fe oxidation state, appears as a split on the Fe-O RDF peaks.
This test examines whether a split appears between the Fe-O RDF peaks of the two systems. Additionally, the benchmark examines whether the peaks fall into the expected experimental range [1].

[1] Kocer, Emir, et al. "Machine learning potentials for redox chemistry in solution." arXiv preprint arXiv:2410.03299 (2024).
[2] Batatia, Ilyes, et al. "MACE-POLAR-1: A Polarisable Electrostatic Foundation Model for Molecular Chemistry." arXiv preprint arXiv:2602.19411 (2026).

Metrics
-------

1. Fe-O RDF Peak Split

The similarity of the aqueous Fe 2Cl and Fe 3Cl system RDFs is examined.
If a split is present the score is +1 and in the case there is no clear split the score is 0.
This metric determines whether a model can capture the different oxidation states of Fe and is therefore weighted as 5x more important than the two following metrics.


2. Fe +2 Peak Experimental Ref Deviation

Deviation of the Fe 2Cl system's RDF peak position from the experimental range.


3. Fe +3 Peak Experimental Ref Deviation

Deviation of the Fe 3Cl system's RDF peak position from the experimental range.

Benchmark speed
------------------

Very slow: expected to take hours to run on GPU, or around one day for slower MLIPs.

Data availability
-----------------

Starting configurations for the MD are available on S3 bucket. Experimental reference ranges for the RDF peaks were taken from [1].

[1] Kocer, Emir, et al. "Machine learning potentials for redox chemistry in solution." arXiv preprint arXiv:2410.03299 (2024).


Compression
===========

Summary
-------
This benchmark is a many-body analogue to the diatomics benchmark.
Single element crystal structures are generated using common prototypes, namely (sc, bcc, fcc, hcp and diamond).
Further structures are randomly generated, subject to minimum distance constraints, using pyxtal.
The final structures are then isotropically scaled such that min(d_ij/(r_i + r_j)) = 1.0,
where d_ij is the distance between atoms i and j, and r_i and r_j are the covalent radii of the respective atoms.
A linear grid of scale factors containing 100 points is generated from 0.25 to 3.0.
The structures are then scaled (scale factor applied to all cell vectors) and the energy and pressure are calculated.
The resulting energies and pressures are analysed for unphysical oscillations and "holes".
All structures were generated by running ml_peg/calcs/physicality/compression/calc_compression.py directly.

Metrics
-------

1. Pressure sign flips and Big Pressure sign flips

   Analogous to force flips in the diatomics benchmark, this metric counts the number of times the isotropic pressure changes sign.
   Pressure sign flips uses a tolerance of 0.001 GPa whilst Big Pressure sign flips uses a tolerance of 1 GPa, to avoid counting noise-induced flips.
   Whilst it is plausible that some, very contrived, configurations should show multiple sign flips in the pressure curve almost all materials should show 1.


2. Energy minima and Deep Energy minima

   Mean count of distinct minima in the energy-scale factor profile. Local minima are
   found from the second derivative using tolerance of 1meV/atom and 100 meV/atom for Energy minima and Deep Energy minima respectively.


3. Holes

   A "hole" is defined as a point on the energy-scale factor curve where the energy is less than the energy at the largest scale factor (largest volume) by more than 100 eV/atom.
   This is a crude and "cautious" definition, with the idea of flagging catastrophic model failures only.

4. :math:`\rho(-E, V_{\text{small}})`

   Spearman correlation between scale factor and minus energy for :math:`scale < scale(E_{\min})` (i.e. the compressed side of the curve).
   A perfect curve should show a strong positive correlation, so a value of +1, indicating that as the structure is compressed, the energy increases.
   As above, this assumes a single minimum in the energy-scale factor curve, which is the case for almost all materials.
   This metric will be polluted in models containing holes.

5. :math:`\rho(E, V_{\text{large}})`

   Spearman correlation between scale factor and energy for :math:`scale > scale(E_{\min})` (i.e. the expanded side of the curve).
   A perfect curve should show a strong positive correlation, so a value of +1, indicating that as the structure is expanded, the energy increases.
   As above, this assumes a single minimum in the energy-scale factor curve, which is the case for almost all materials.
   This metric will be polluted in models containing holes.

6. Failed fraction

   Fraction of scale factors per structure at which the energy or pressure evaluation failed (returned NaN),
   averaged over all structures. Failures typically occur under strong compression, e.g. from neighbour-count
   caps or out-of-memory errors. Failed points are excluded from all other metrics, so this metric records the
   portion of each curve that was not assessed.

Benchmark speed
------------------

Very slow: expected to take hours to run on GPU, or around one day for slower MLIPs.

Data availability
-----------------

None required; prototype structures are generated in ASE and random structures are generated using pyxtal.

Water Slab Dipoles
==================

Summary
-------

Distribution of dipole of water slab, checking for width of distribution and structures with dielectric breakdown.


Metrics
-------

1. Standard Deviation of Dipole Distribution

For a number of samples from an MD simulation, the total dipole is calculated. Compare to a reference of a LR model trained on revPBE-D3.

2. Number of structures with dielectric breakdown

Estimate band gap based on dipole, count structures where band gap disappears.


Benchmark speed
------------------

Very slow: requires around 500 ps of MD of a 40 Å slab to obtain a converged
distribution, taking around one day on one GPU.


Data availability
-----------------

https://arxiv.org/html/2603.04228v1


Water-Cl2 cluster relaxation
============================

Summary
-------

This test is mainly for long-range models to probe the stability of a Cl2 molecule when two solvated Cl- ions are present far outside the receptive field of the Cl2 molecule, and the total charge of the system being -2.

Geometry relaxation may lead to the Cl2 molecule dissociating (incorrect behaviour) or staying stable (correct behaviour).

Metrics
-------

1. Dissociation of the Cl-Cl bond based on the interatomic distance.

Benchmark speed
------------------

Fast: requires up to 1000 optimiser steps for a 400-atom system, taking several
GPU-minutes to complete.


Data availability
-----------------

The initial structures were generated for MACE-POLAR-1 https://arxiv.org/abs/2602.19411


Jacobian Symmetry
=================

Summary
-------

Performance in predicting conservative forces, by measuring the antisymmetric fraction
of the finite-difference force Jacobian [1].


Metrics
-------

1. Mean lambda

For ten diverse structures (eight molecules and two periodic carbon systems: diamond
and a 2D sheet), the Jacobian of predicted forces with respect to atomic positions is built by
central finite differences, perturbing each degree of freedom by :math:`\pm 10^{-3}` Å.
For a conservative force field, where forces are the gradient of an energy, this
Jacobian must be symmetric. Lambda is the fraction of the Jacobian's Frobenius norm that
is antisymmetric, :math:`\lambda = \lVert J_{\text{anti}} \rVert / \lVert J \rVert`
where :math:`J_{\text{anti}} = (J - J^T)/2`. Lambda is 0 for perfectly conservative
forces, and increases towards 1 for models predicting more decoupled, non-conservative
forces. Lambda is calculated for each structure, and the mean across all structures is
reported.

2. Max lambda

Same as (1), but the maximum (worst-case) lambda across all structures is reported.


Benchmark speed
------------------

Fast: tests are likely to take a few minutes to run on CPU.


Data availability
-----------------

None required; structures are generated in ASE.

[1] Bigi, Filippo, Marcel Langer, and Michele Ceriotti. "The dark side of the forces:
assessing non-conservative force models for atomistic machine learning." arXiv preprint
arXiv:2412.11569 (2024).


Rotational Symmetry
===================

Summary
-------

Performance in respecting rotational symmetry. Under a rigid rotation of a structure the
energy is invariant and the forces are equivariant (they rotate with the structure), so
any deviation reflects the model's implementation rather than physics. Architectures
that predict forces directly, rather than as the gradient of the energy, are not
equivariant by construction, and this test measures how far they deviate.

Ten diverse structures are evaluated: eight molecules (H2O, CH4, NH3, C2H4, C2H2, SO2,
CH3OH and C6H6) and two periodic systems (diamond and graphene), matching the
translational symmetry test. Diamond is rattled with a fixed seed so that the atoms
carry forces of a realistic magnitude: a perfect crystal's true forces vanish by
symmetry, so any violation that scales with the size of the forces is understated
there. Each structure is evaluated before and after each of 114
rigid rotations about the origin, forming a single cumulative walk through
orientation space: 14 steps increasing from 1 to 40°, followed by 100 uniformly random
steps, all generated with a fixed seed so that every model sees the identical walk. For the periodic structures the cell is rotated together with
the positions, preserving fractional coordinates: a rotation of the positions alone is
not a symmetry of a periodic crystal.
Random rotations sample orientation space rather than trusting one hand-picked axis
and angle, and generically avoid the special rotations (90 or 180° about a coordinate
axis) that permute or negate coordinates exactly in floating point and can cancel real
violations out of the comparison. Two uniformly random orientations are almost never
within 40° of each other, so the first 14 steps supply successive pairs at small and
intermediate relative angles: a smooth model must fail gently at small relative
angles, and an abrupt small-angle violation signals an implementation artifact rather
than learned approximate symmetry.

.. note::

    Forces are compared after rotating those of each orientation back into a common
    frame, where a perfect model gives identical forces for every orientation. The
    back-rotated forces are computed and stored during the calculation, so that the
    comparison is unaffected by the precision the output files are written at.

Metrics
-------

Successive orientations (the unrotated structure, then each rotation in turn) are
compared pairwise, giving 114 orientation pairs per structure; each metric is computed
over all pairs of all ten structures. Comparing each orientation with the next, rather
than every orientation with a fixed reference, means no single orientation is
privileged. A model that fails to complete the calculation for any structure is not
scored on the remainder: the metrics are left blank. Per-model plots resolve the
individual pairs, showing each structure's violation against the relative rotation
angle within the pair.

1. Mean ΔE

Mean absolute change in energy per atom between successive orientations.

2. Max ΔE

Worst-case absolute change in energy per atom between successive orientations.

3. Mean ΔF

Mean of the per-pair force MAE: the mean absolute difference between the two
orientations' force predictions, compared component-wise in a common frame, adapted
from the force rotational equivariance metric of MLIP Arena [1].

4. Max ΔF

Worst-case per-pair force MAE, as above.

[1] Chiang, Y., et al. "MLIP Arena: Advancing Fairness and Transparency in Machine
Learning Interatomic Potentials via an Open, Accessible Benchmark Platform." arXiv
preprint arXiv:2509.20630 (2025).

Benchmark speed
------------------

Fast: single-point evaluations only (10 structures evaluated in 115
orientations each), likely to take seconds to minutes per model on GPU, or
minutes to tens of minutes on CPU.

Data availability
-----------------

None required; all structures are generated in ASE.


Translational Symmetry
======================

Summary
-------

Performance in respecting translational invariance. Energy and forces depend only on the
relative positions of atoms, so rigidly translating every atom in a structure must leave
both unchanged, and any deviation reflects the model's implementation rather than
physics.

Ten diverse structures are evaluated: eight molecules (H2O, CH4, NH3, C2H4, C2H2, SO2,
CH3OH and C6H6) and two periodic systems (diamond and graphene), matching the
rotational symmetry test. Diamond is rattled with a fixed seed so that the atoms carry
forces of a realistic magnitude: a perfect crystal's true forces vanish by symmetry, so
any violation that scales with the size of the forces is understated there.
Each structure is evaluated before and after a rigid translation
along a fixed, non-axis-aligned direction, at magnitudes of 1, 40 and 1000 Å. The direction is deliberately not axis-aligned: for a
shift along a single axis the rounding error can be identical for every atom, cancelling
out of the relative geometry and hiding the effect entirely.

Testing more than one magnitude distinguishes a model that breaks under any shift at all
from one that degrades as atoms move further from the origin, which is the signature of
finite precision coordinates.

.. note::

    For periodic structures the effective displacement is bounded by the cell, since a
    rigid translation is wrapped back into it. The larger translations therefore probe
    diamond (a 3.567 Å cell) no more strongly than the 1 Å translation does.
    Graphene is built with 20 Å of vacuum, giving a 40 Å cell, so that the 40 Å
    translation is not wrapped away to under 1 Å.

Metrics
-------

Each metric is reported separately for each translation magnitude (1, 40 and 1000 Å).
A model only receives scores for a magnitude if it evaluated all ten structures
successfully at it; any failed evaluation leaves that magnitude's metrics blank.

1. Mean ΔE

Mean absolute change in energy per atom, across the ten structures.

2. Max ΔE

Worst-case absolute change in energy per atom, across the ten structures.

3. Mean ΔF

Each structure's force change is the largest absolute change in any force component,
over every atom and Cartesian direction. Note that this differs from the identically
named metric of the rotational symmetry test, which reports a force MAE. The mean of
that per-structure worst case, across the ten structures, is reported.

4. Max ΔF

Same as (3), but the maximum (worst-case) across all structures is reported.

Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.

Data availability
-----------------

None required; all structures are generated in ASE.


Permutation Symmetry
====================

Summary
-------

Performance in respecting permutational invariance. Atoms of the same element are
indistinguishable, so reordering them in the input must leave the energy unchanged and
simply reorder the forces; any deviation reflects the model's implementation rather
than physics. Many models are invariant by design.

The same ten structures as the rotational and translational symmetry tests are
evaluated. Each structure is evaluated in its original atom order and again after
permuting identical atoms (same atomic number). Every non-identity permutation is used
if there are at most 10; otherwise 10 distinct permutations are drawn at random with a
fixed seed, so that every model sees the same permutations.

Metrics
-------

Each permutation is compared with the original structure. Means are taken over the
permutations of each structure first, and then over structures with equal weight, so
that structures with many permutations do not dominate; maxima are taken over all
permutations of all structures. A model only receives scores if it evaluated all ten
structures successfully; any failed evaluation leaves the metrics blank.

1. Mean ΔE

Mean absolute change in energy per atom.

2. Max ΔE

Worst-case absolute change in energy per atom.

3. Mean ΔF

Each permutation's force change is the largest absolute change in any force
component, over every atom and Cartesian direction, as in the translational symmetry
test. The mean is reported.

4. Max ΔF

Same as (3), but the maximum (worst-case) is reported.

Benchmark speed
------------------

Fast: tests are likely to take about a minute to run on CPU, and a few seconds on GPU.

Data availability
-----------------

None required; all structures are generated in ASE.


Parity Symmetry
===============

Summary
-------

Performance in respecting parity (inversion) symmetry. Under the inversion of all
atomic positions through the origin (r → -r), the energy must be unchanged and, since
forces are polar vectors, every force must change sign. A model that is only
rotationally equivariant, and not equivariant under improper rotations, can
distinguish a structure from its inverted (mirror-image) counterpart.

14 structures are evaluated, each in its original form and after inversion:

- the eight molecules of the rotational and translational symmetry tests (H2O, CH4,
  NH3, C2H4, C2H2, SO2, CH3OH and C6H6)
- the lowest-energy glucose conformer of the Glucose205 benchmark, which is chiral
- rattled copies of CH3OH, C6H6 and glucose, with every atom displaced at random
  (standard deviation 0.05 Å, fixed seed)
- rattled supercells of diamond (8-atom cubic cell) and graphene (8-atom 2×2 cell,
  including out-of-plane displacements)

The unrattled molecules are all achiral, so their inverted copies are rotated and
relabelled versions of the originals. Their energies are therefore unchanged by
inversion for any model that is invariant to rotation and permutation, and any parity
breaking shows up only in the forces. Even then it is limited to deformations that
change sign under mirror reflection, such as the twist of planar C2H4 about its C=C
bond. Rattling removes all symmetry, making each structure chiral, so its inverted
copy is a true mirror image and parity breaking also shows up directly in the energy.
The periodic structures are supercells because any two-atom cell is symmetric under
inversion about the midpoint of its atoms, so inverting it would only translate and
relabel the original.

.. note::

    For periodic structures only the positions are inverted and the cell is left
    unchanged: the lattice is itself inversion symmetric, so this inverts the whole
    crystal.

Metrics
-------

Each inverted structure is compared with the original. A model only receives scores if
it evaluated all 14 structures successfully; any failed evaluation leaves the metrics
blank.

1. Mean ΔE

Mean absolute change in energy per atom, across the 14 structures.

2. Max ΔE

Worst-case absolute change in energy per atom, across the 14 structures.

3. Mean ΔF

Each structure's force change is the largest absolute component of F_inv + F_orig,
over every atom and Cartesian direction, which vanishes for an exactly
parity-equivariant model. The mean across the 14 structures is reported.

4. Max ΔF

Same as (3), but the maximum (worst-case) across all structures is reported.

Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU, and a few seconds on GPU.

Data availability
-----------------

None required; all structures are generated in ASE, and the glucose coordinates are
included in the test (taken from the Glucose205 benchmark).


Stress Consistency
==================

Summary
-------

Consistency of the predicted stress with the energy of the same model, following the
stress-gradient probe of the reference-free certification of Hänseroth and Dreßler [1].
For a conservative model the stress is the strain derivative of one scalar energy
:math:`E(\boldsymbol{\varepsilon})`. Models that predict the stress with a separate
output head, rather than by differentiating the energy, need not satisfy this. A stress
that disagrees with the energy drives inconsistent cell dynamics in variable-cell
relaxations and NPT simulations. No reference calculation is needed: every target is
exactly zero.

Six boxes of 27 water molecules at 1 g/cm³ are evaluated, each packed with packmol
from a different seed. Water is within the training domain of models for molecules
and for materials alike, so every model is tested on chemistry it was trained on, and
several boxes average over where individual atom pairs happen to sit, for example
relative to a model's cutoff. Each box is deformed by a fixed random strain (up to 2%)
and its atoms are rattled (standard deviation 0.03 Å), both seeded. The strain makes
the stress sizeable and every cell triclinic; the rattle removes any residual order.
Packmol places molecules differently across versions even with the same seed, so the
prepared boxes are generated once and stored in the ML-PEG S3 bucket, and every
calculation downloads the stored boxes. The calculation writes a copy of the boxes to
its outputs, which the analysis reads, so the analysis downloads nothing. A model's
outputs of a different structure are left unscored.

Energy and stress are evaluated at each box and at strains of :math:`\pm\delta`
and :math:`\pm 2\delta` (:math:`\delta = 3 \times 10^{-3}`) along each of the six Voigt
components, with the atoms scaled with the cell. Strain derivatives use the
fourth-order central difference.

.. note::

    The structures are not relaxed, so every model is evaluated on identical
    geometries. The identities below therefore keep the term in the stress that
    vanishes at a relaxed, stress-free configuration, which makes them exact at any
    configuration.

Metrics
-------

Models are run in float64 where they support it. For a model that obtains its stress
from the energy, both deviations are then below about 1e-4, set by the finite
differences; models that only run in float32 have a floor of about 1e-3 from round-off.

Each metric is a relative deviation, averaged over the six boxes. A model only
receives scores if its calculation completed and every frame of all six boxes has a
finite energy and stress; otherwise both metrics are left blank. A model without a
stress output is therefore not scored.

Both metrics share the thresholds good 0 and bad 0.01. Since they are relative and
share the same numerical floors, one cutoff serves both: 0.01 is ten times the
largest floor (float32 round-off): numerical error alone lowers a score by up to
0.1, and only deviations above the floors indicate an inconsistency of the model. A
model whose stress is off by 1% of its magnitude scores 0.

Each deviation is measured relative to a reference response, and a response below a
floor counts as degenerate and is given a deviation of 1 (a score of 0). This
prevents a model that predicts a constant energy and zero stress, which is trivially
consistent, from scoring full marks. The floors are 1e-4 eV/Å³ for the stress and
1e-3 eV for the strain-strain block, far below the responses of real models on these
boxes (at least 5e-2 eV/Å³ and 1e3 eV for MACE-MP-0b3).

1. Stress-energy deviation

The stress must be the strain derivative of the energy,
:math:`\sigma_m = V^{-1}\,\partial E / \partial \varepsilon_m`, with shear strains taken
as engineering strains. The stress is rebuilt from finite differences of the energy and
compared with the predicted stress,
:math:`\lVert \sigma^{\text{pred}} - \sigma^{\text{FD}} \rVert / \lVert \sigma^{\text{FD}} \rVert`,
with Frobenius norms of the 3×3 stress tensors, or 1 if
:math:`\lVert \sigma^{\text{FD}} \rVert < 10^{-4}` eV/Å³.

Besides a stress that is not the energy derivative, this metric also flags an energy
that is not smooth on the scale of the strain step: an energy that jumps when an atom
pair crosses the model cutoff. This is a physical defect, but it is found only where
a crossing falls within the finite-difference stencil.

2. Strain-strain asymmetry

The strain gradient of the energy at a strained cell is
:math:`g_m = (V \boldsymbol{\sigma} \mathsf{F}^{-1}) : \mathsf{S}_m`, with
:math:`\mathsf{F} = \mathsf{I} + \boldsymbol{\varepsilon}` the deformation gradient and
:math:`\mathsf{S}_m` the unit strain of Voigt component :math:`m`. Its strain Jacobian
:math:`B_{mn} = \partial g_m / \partial \varepsilon_n` is the second strain derivative
of an energy, so it must be symmetric if the stress is the gradient of any energy at
all. The metric is :math:`\lVert B - B^\top \rVert / \lVert B \rVert`, with Frobenius
norms of the 6×6 block (in eV), or 1 if :math:`\lVert B \rVert < 10^{-3}` eV. It tests
the stress output on its own, independently of the predicted energy.

Benchmark speed
---------------

Fast: about 20 seconds for MACE-MP-0b3 in float64 on a CPU (AMD Ryzen 9 9900X,
including model loading), from 25 evaluations per box, 150 evaluations in total.

Data availability
-----------------

The water boxes are downloaded from the ML-PEG S3 bucket.

[1] Hänseroth, Jonas, and Christian Dreßler. "Reference-free certification of
machine-learning interatomic potentials." arXiv preprint arXiv:2610.00585 (2026).


NVE energy conservation
=======================

Summary
-------

Performance in conserving the total mechanical energy ``E = PE + KE`` during
microcanonical (NVE) molecular dynamics. Four systems are simulated: a 46 atom organic
molecule in vacuum, a periodic box of 500 water molecules, and two solvated peptides
(Oxytocin, and Neurotensin with counter-ions), spanning 46 to 2642 atoms. Each runs for
50,000 velocity-Verlet steps at a 1 fs timestep, i.e. 50 ps, with velocities initialised
at 300 K and no thermostat.

Without a thermostat, the total energy is a conserved quantity of the dynamics, so this
benchmark needs no external reference: any systematic drift is a defect of the potential
energy surface or of the consistency between the energies and forces derived from it.

Metrics
-------

1. Energy drift
2. Energy drift ratio
3. Systems completed
4. NVE score
5. MLIP Audit score

The total energy is recorded at every snapshot and its deviation from the first frame is
fitted with a straight line. The magnitude of the fitted slope, divided by the number of
atoms, gives the energy drift in meV/atom/ps, which is the form usually quoted in the
literature and is comparable between the four systems. Taking the magnitude means
heating and cooling are not distinguished in the table, though the plot keeps the sign.
Dividing the fitted drift over the whole trajectory by the standard deviation of the
kinetic energy instead gives the dimensionless energy drift ratio, where a value of 1
means the accumulated drift has grown as large as the natural kinetic energy
fluctuation of the system. The NVE score maps that ratio through
MLIP Audit's soft threshold at 1 and averages over the systems, and is the only scored
metric; the two drift columns, the count of completed systems and the MLIP Audit score
are reported for information.

Both drift metrics average over the systems that completed, so the number of systems
completed is reported alongside them: a model that only manages one of the four is not
comparable to one that manages all four. A trajectory that stops early, because the
simulation exploded, does not count as completed: it scores 0, and is excluded from the
two drift metrics, which would otherwise flatter it by fitting over a shorter window.

Exploding is distinguished from erroring. A model that blows up still produces a
trajectory, up to the point the dynamics were stopped, and is scored 0 on that system.
A model that raises instead, because it does not support an element of the system or
cannot run it at all, produces no trajectory, and is not scored: a model that errors on
any of the four has no NVE score, since averaging over the rest would compare it
against models that ran the whole benchmark.

The MLIP Audit score is the score MLIP Audit itself reports, included so results here
can be compared with their leaderboard. It follows their conventions rather than the
two above, scoring an errored system 0 and fitting a trajectory that stopped early over
the shorter window it produced. It is reported for information only and is not weighted,
so those conventions do not feed into ML-PEG's score.

Clicking a row shows the total energy drift per atom along the trajectory for each of
that model's systems, keeping its sign, so heating can be told apart from cooling.
Systems that stopped early are shown as well, labelled as such, with their trace ending
where the simulation did.

Benchmark speed
---------------

Very slow: 4 systems of 46 to 2642 atoms, one MD simulation each, of 50,000 steps, i.e.
50 ps at a 1 fs timestep. That is 200,000 force evaluations per model, and three of the
four systems are periodic and over 1300 atoms, so tests are likely to take many hours to
run on GPU. The simulations are driven through ASE, one calculator call per step, with
no jit and no episode batching; faster inference can be achieved using the
jax-accelerated simulations in MLIP Audit directly.

Data availability
-----------------

Input structures:

* MLIP Audit benchmark suite, InstaDeep. The equilibrated 500-molecule water box is
  shared with the water radial distribution benchmark. The peptides are Oxytocin
  (PDB: 7OFG) and Neurotensin with counter-ions (PDB: 2LNF).

Reference data:

* None. Energy conservation is an internal consistency property of the potential, so
  there is no reference method to compare against.
