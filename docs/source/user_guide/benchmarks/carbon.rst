======
Carbon
======

Structural and energetic properties of carbon allotropes, ported from the test suite
used to validate GAP-20. The first three benchmarks share one reference dataset:

* Rowe, P. et al. An accurate and transferable machine learning potential for carbon.
  *J. Chem. Phys.* **153**, 034702 (2020). https://doi.org/10.1063/5.0005084
* optB88-vdW exchange-correlation functional, PAW pseudopotentials, 500 eV plane-wave
  cutoff (VASP), ``ISPIN = 1`` throughout.
* Data repository: https://github.com/patrickwrowe/Carbon_GAP

A D3 dispersion correction is added to models not already trained with dispersion
corrections.

The GAP-20 data and D3 correction described above apply only to the lattice
parameter, surface energy and nanotube formation energy benchmarks.
The pathway energetics benchmark uses a separate dataset and applies no
D3 correction.

Lattice parameters
==================

Summary
-------

Lattice parameters, neighbour bond lengths, and energy above graphite for seven
allotropes: graphite, graphene, diamond, lonsdaleite, the (9,0) nanotube, C60 and
C100.

Metrics
-------

1. Lattice parameter MAPE

The five periodic systems are relaxed, cell and positions (``fmax`` 1e-4 eV/Å for
graphite, 1e-3 eV/Å otherwise). Relaxed and reference parameters are each divided by
the system's supercell repeat factor (graphite a/6 and c/2; diamond a/3; graphene
a/5; lonsdaleite a/2 and c/2; NT(9,0) c/5) before the mean absolute percentage error
is taken across all resulting values.

Reference cells were relaxed at fixed cell (``ISIF = 2``) except lonsdaleite, so the
model is less constrained than DFT was. Graphite, graphene and lonsdaleite sit within
0.25 GPa of their optB88-vdW minima; diamond's cell carries -2.4 GPa, about 0.2% in
``a``, and NT(9,0)'s axial repeat is an idealised 3 × 1.42 Å build. These set the
resolution floor of the metric.

2. Bond length MAPE

For C60 and C100 only atomic positions are relaxed (``fmax`` 1e-3 eV/Å). Interatomic
distances are binned into a first shell (< 1.6 Å) and a second shell (2.2-2.6 Å), and
each shell's mean bond length is compared to the DFT reference.

3. Energy above graphite MAE

Energy is measured relative to graphite, the stable allotrope:

``energy_above_graphite_ev_per_atom = E(X)/n_X - E(graphite)/n_graphite``

computed identically for model and reference. Graphite is 0 by construction and
excluded; the other six systems contribute. Reference values span 72-450 meV/atom, so
a percentage error would be dominated by the smallest denominator and this is
reported as a mean absolute error in meV/atom.

If graphite's relaxation does not converge, energies are measured from its final step
and the failure is penalised by the Convergence metric.

4. Convergence

Percentage of the seven relaxations whose largest residual force, cell included, falls
below the threshold. An unconverged relaxation is reported as NaN for every quantity
measured from it, with a warning, and is excluded from the metrics above rather than
voiding them; it is penalised here instead.

Computational cost
------------------

Fast: around two minutes per model on GPU; relaxations of up to 288 atoms.

Data availability
-----------------

Monkhorst-Pack k-point grids: graphite and diamond 2×2×2; graphene and lonsdaleite
3×3×3; NT(9,0) 1×1×2; C60 and C100 1×1×1.

Surface energies
================

Summary
-------

As-cut and relaxed surface energies for diamond {100}, graphite (0001) and amorphous
carbon. Every value is a single-point evaluation of the model's calculator at a
shipped DFT reference geometry; the benchmark performs no geometry optimisation.

Metrics
-------

1. As-cut surface energy MAPE

For diamond {100} and graphite (0001), the model evaluates a single point at each of
the three shipped geometries — bulk, as-cut and relaxed — unmodified:

``surface_energy_j_m2 = 0.5 * (E_slab - E_bulk) / |a1 x a2| * (units.m**2 / units.J)``

where ``a1`` and ``a2`` are the first two vectors of the reference bulk cell, and
``units.m**2 / units.J`` converts eV/Å² to J/m².

Amorphous carbon has no unique cleavage plane, so its reference is ten independently
generated bulk configurations, each cut along four or five planes (49 cuts); its
as-cut value is the mean over all 49 (bulk, slab) pairs.

The reported error is the mean absolute percentage error across all three surfaces.

2. Relaxed surface energy MAPE

A single point at the shipped relaxed geometry for diamond {100} and graphite (0001).
The provenances differ: every diamond reference INCAR has ``NSW = 0``, so its
"relaxed" reference is a single point at a distinct GAP-20 geometry, whereas
graphite's is a genuine DFT ionic relaxation (``NSW = 1000``, atoms moving up to
0.104 Å). The benchmark relaxes nothing either way.

Computational cost
------------------

Fast: around 90 seconds per model on GPU; 65 single points per model — three each for
diamond {100} and graphite (0001), plus 59 for the amorphous ensemble (10 bulk, 49 slab,
up to 216 atoms each).

Data availability
-----------------

Monkhorst-Pack k-point grids: diamond {100} 15×15×2 (bulk) and 15×15×1 (slabs);
graphite (0001) 7×7×1 throughout; amorphous carbon 2×2×2 (bulk) and 2×2×1 (slab).
Surface references add 15 Å of vacuum along the third cell vector.

Nanotube formation energies
===========================

Summary
-------

Strain energy relative to graphene for ten armchair (n, n) and ten zigzag (n, 0)
carbon nanotubes, n = 5..14. Every value is a single-point evaluation of the model's
calculator at a shipped DFT reference geometry; the benchmark performs no geometry
optimisation.

Metrics
-------

1. Armchair strain energy MAE
2. Zigzag strain energy MAE

``strain_energy_ev_per_atom = E_tube / n_tube - E_graphene / n_graphene``

Each side uses its own graphene energy: the model's own graphene single point for the
model series, the DFT ``REF_energy`` for the reference series. Graphene is a fixed
reference value, not a benchmarked system, and is excluded from both metrics and from
the parity plot.

Reference strain energies span roughly 20-530 meV/atom, so the reported error is a
mean absolute error in meV/atom for the reason given under lattice parameters Metric
3, split by chirality so a model weak on one series is not averaged away.

Computational cost
------------------

Fast: around 30 seconds per model on GPU; 21 single points per model, 20 tubes plus
one graphene reference.

Data availability
-----------------

Monkhorst-Pack k-point grids: 1×1×8 for all 20 nanotubes, 3×3×3 for the graphene
reference. Every nanotube reference INCAR uses ``NSW = 1`` (single point).

Pathway energetics
==================

Summary
-------

This benchmark uses a separate set of structures and r²SCAN reference
energies. It adds no D3 correction to the models.

Two pathways connect graphite to diamond in an eight-atom periodic cell.
The single-step pathway involves one transition state, while the two-step
pathway involves two transition states separated by an intermediate minimum.

The minima and transition states were located on the MACE energy landscape.
Each MLIP and the DFT reference calculation use the same fixed atomic
positions and cell vectors. Lines in the plots connect the sampled structures.
The transition states have not been optimised with DFT.

Metrics
-------

Both metrics report mean absolute errors (MAEs) in meV/atom.

1. Relative energy MAE

Each method uses its own graphite energy as the reference. The MAE compares
MLIP and DFT relative energies for the three transition states, the intermediate
minimum and diamond. The shared diamond endpoint is counted once.

2. Stepwise energy difference MAE

For each forward step, the energy difference between the transition-state
geometry and its preceding minimum is calculated. The MAE compares these
energy differences between the MLIP and DFT across all three steps.

The scoring thresholds are based on two energy scales from the DFT
reference calculations. The highest sampled energies of the two pathways
differ by 22.3 meV/atom, while the smallest forward energy difference
is 41.7 meV/atom. The ``bad`` thresholds are therefore set to 20 and
40 meV/atom, respectively, with the ``good`` thresholds set to 10% of
these values.

Computational cost
------------------

Six single-point calculations per model, each with eight atoms. A local
run with ``mace-matpes-r2scan`` took about four seconds on an Apple silicon Mac.

Data availability
-----------------

The structures in ``structures.extxyz`` come from the 0 GPa MACE database of
Neuman et al., *J. Phys. Chem. Lett.* **17**, 11747–11753 (2026).
https://doi.org/10.1021/acs.jpclett.6c02357

In the data files and plots, M and TS denote minima and transition states,
respectively, with numerical indices corresponding to their identifiers
in the original database.

* Single-step pathway: ``M121 → TS251 → M17``
* Two-step pathway: ``M121 → TS253 → M119 → TS133 → M17``

M121 and M17 correspond to graphite and diamond, respectively, and M119
is the intermediate minimum.

The reference energies in ``reference_1280.json`` are the estimated 0 K
energies from spin-polarised CASTEP 25.12 calculations with r²SCAN, NCP19
pseudopotentials, a 1280 eV plane-wave cutoff and 0.05 eV Gaussian smearing.
The Monkhorst-Pack grids were 12×8×4 (M121), 11×8×6 (TS251), 9×9×8 (TS253
and M119) and 8×8×8 (TS133 and M17).

Tool and computational resource disclosure
------------------------------------------

The DFT calculations ran on the Pat cluster in the Department of Chemistry
at the University of Cambridge.
