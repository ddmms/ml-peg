==================
Molecular dynamics
==================

Metal self-diffusion
====================

Summary
-------

Performance in predicting self-diffusion in liquid metals compared to experimental
measurements. Ideal crystal structures of about 8000 atoms are heated for 10 ps at
1.5 times the measurement temperature in kelvin, followed by 10 ps equilibration
and 25 ps production at the measurement temperature. These NPT stages use zero
external pressure, allowing the model density to differ from experiment.
States sampled every 1 ps during production start 25 separate 1 ps NVE
trajectories. All stages use a 2 fs timestep. The diffusion coefficient is
computed by integrating the velocity autocorrelation function
(VACF) using the Green–Kubo relation
described by Tuckerman [tuckerman2015]_. Sensitivity to the cosine-taper onset
is checked with 11 tapers starting over 0.45–0.60 ps and all ending at 1.0 ps,
taking the median diffusion coefficient.
A spread above 5% of the absolute median triggers a warning and leaves the
model unscored. Models missing any VACF, for any element or temperature, are
also left unscored.

Metrics
-------

1. Diffusion coefficient log error

For each element, the absolute natural logarithm of the model/reference diffusion
ratio is averaged over temperatures, then equally over elements.

The good target is set to :math:`\ln(1.05)`, corresponding to a 5% multiplicative
deviation, comparable to typical experimental uncertainties (except Al) and
the estimated residual finite-size bias. Using experimental viscosities, the
Yeh–Hummer approximation [yeh2004]_ predicts a roughly 4–5% reduction in diffusion
for these cells compared to an infinite system.
The bad target is set to :math:`\ln(1.25)`, corresponding to a 25% multiplicative
deviation and a factor-1.25 difference in the diffusion timescale.

Arrhenius fits are shown for reference, with their prefactor :math:`D_0` and
activation energy :math:`E_0` shown on hover.

Benchmark speed
---------------

Very slow: tests are expected to take 10 hours to a day on GPU, depending on the model.

As reference: The ``dpa-4-nano-omat`` and ``grace-2l-omat`` models take about 8 and 18 hours on an RTX6000 GPU for the full benchmark.

Each run covers one element, selected with ``--system`` (0–4).

Data availability
-----------------

Input structures:

Prepared with ASE using crystallographic data from the Crystallography Open Database:

* Al: COD 9008460
* Cu: COD 9008468
* Fe: COD 2300200
* Ni: COD 2100652
* Ti: COD 9008554

Reference data (DOI):

* Al: 10.1088/1742-6596/340/1/012077
* Cu: 10.1103/PhysRevB.81.012102
* Fe: 10.1088/1361-648X/ab2855
* Ni: 10.1103/PhysRevB.77.092201
* Ti: 10.1103/PhysRevB.80.212203

.. [tuckerman2015] Mark E. Tuckerman, *Statistical Mechanics: Theory and Molecular
   Simulation*. Oxford University Press (2015).
   ISBN 978-0-19-852526-4.

.. [yeh2004] In-Chul Yeh and Gerhard Hummer, *System-Size Dependence of Diffusion
   Coefficients and Viscosities from Molecular Dynamics Simulations with Periodic
   Boundary Conditions*. J. Phys. Chem. B 108, 15873–15879 (2004).
   DOI: 10.1021/jp0477147.


Liquid densities
================

Summary
-------

Performance in predicting densities for 61 organic liquids, each system consisting of
about 1000 atoms. The dataset covers aliphatic, aromatic molecules, as well as different
functional groups and halogenated molecules.

Metrics
-------

1. Density error

For each system, the density is calculated by taking the average density of an NPT molecular
dynamics run. The initial part of the simulation, here 500 ps, is omitted from the density
calculation. This is compared to the reference density, obtained from experiment.

The 95 % confidence interval of each predicted density, from sampling noise and
accounting for correlation between frames, is shown as an error bar. Confidence
intervals of the metrics, propagated from these by a parametric bootstrap, are shown in
the table cell tooltips and included in table downloads.

Benchmark speed
---------------

Multi-day: tests take several days to run on GPU.

Data availability
-----------------

Input structures:

* Weber et al., Efficient Long-Range Machine Learning Force Fields for
    Liquid and Materials Properties.
    arXiv:2505.06462 [physics.chem-ph]

Reference data:

* Same as input data
* Experimental


Thermodynamic properties
========================

Summary
-------

Performance in predicting the thermodynamic properties of 146 organic
liquids from the
`Virtual Chemistry database <https://www.virtualchemistry.org/>`.
The dataset covers a range of chemical functional groups, molecular
sizes and intermolecular interactions.

Liquid-phase simulations are performed in the NPT ensemble, while
isolated molecules are simulated in the NVT ensemble.

The benchmark is available in two variants: one performing molecular
dynamics simulations and one analysing precomputed simulation results.
Both variants use the same analysis procedure and experimental
reference data.

Metrics
-------

The following thermodynamic properties are compared against experimental
reference values:

1. Liquid density
2. Enthalpy of vaporisation
3. Isothermal compressibility
4. Isobaric thermal expansion coefficient

The density is obtained from the average instantaneous density.
The enthalpy of vaporisation is calculated from the difference between
gas- and liquid-phase energies, including the pressure-volume
contributions and assuming ideal-gas behaviour.

The isothermal compressibility and thermal expansion coefficient are
obtained from equilibrium fluctuations in the NPT ensemble.

For each property, two metrics are reported:

* Mean absolute error (MAE).
* Mean absolute z error (MAZE), calculated by normalising each absolute
  error by the corresponding standard error of the simulation estimate
  before averaging over the systems.

Statistical uncertainties are estimated using block analysis.

Benchmark speed
---------------

Multi-day: molecular dynamics simulations can take more than one
day per system. The precomputed variant requires no additional
molecular dynamics simulations.

Data availability
-----------------

Input structures and reference data:

.. [Caleman2012] Carl Caleman, Paul J. van Maaren, Minyan Hong,
   Jochen S. Hub, Luciano T. Costa, and David van der Spoel,
   **Force Field Benchmark of Organic Liquids: Density,
   Enthalpy of Vaporization, Heat Capacities, Surface Tension,
   Isothermal Compressibility, Volumetric Expansion Coefficient,
   and Dielectric Constant**.
   Journal of Chemical Theory and Computation 8 (1), 61–74 (2012).
   https://doi.org/10.1021/ct200731v

Benchmark methodology and analysis:

.. [smith2026transferable] Imogen Daisy Smith and Marcello Sega,
   **Towards more accurate transferable machine-learned interatomic
   potentials: chemistry-dependent errors in organic liquid
   thermodynamics**. arXiv:2612.28723 [physics.chem-ph] (2026).
   https://doi.org/10.48550/arXiv.2612.28723

Polymer densities
=================

Summary
-------

Performance in predicting room-temperature amorphous densities for 130
polymers. Starting structures are prebuilt polymer cells, and the reference
data are experimental densities.

Metrics
-------

1. Density error

For each polymer, the density is calculated by averaging over the final 500 ps
NPT production stage of a 24-stage Polymatic-style equilibration protocol. The
protocol uses a 0.5 fs timestep and runs for about 2.06 ns per model and
polymer at the default time prefactor. The predicted density is compared to the
experimental reference density.

The 95 % confidence interval of each predicted density, from sampling noise and
accounting for correlation between frames, is shown as an error bar. Confidence
intervals of the metrics, propagated from these by a parametric bootstrap, are shown in
the table cell tooltips and included in table downloads.
These only include sampling noise within each trajectory, not variation between
independent simulations (e.g. from different chain packings).
Densities taken from precomputed values, rather than trajectories, have no uncertainty
estimate. These are shown without error bars, and metrics that use them have no
confidence interval.

Benchmark speed
---------------

Multi-day: tests are likely to take several days to run on GPU.

Data availability
-----------------

Input structures:

* Built from the SimPoly polymer dataset and stored as prebuilt structures for
  ML-PEG calculations.

Reference data:

* Simm et al., SimPoly: Simulation of Polymers with Machine Learning Force
  Fields Derived from First Principles. arXiv:2510.13696 [physics.comp-ph]
* Experimental



Water density
=============

Summary
-------

Performance in predicting the density of water at temperatures of 270, 290, 300, and 330 K.
The water systems consist of 333 molecules.

Metrics
-------

1. Density error

For each system, the density is calculated by taking the average density of an NPT molecular
dynamics run. The initial part of the simulation, here 500 ps, is omitted from the density
calculation. This is compared to the reference density, obtained from experiment.

The 95 % confidence interval of each predicted density, from sampling noise and
accounting for correlation between frames, is shown as an error bar. Confidence
intervals of the metrics, propagated from these by a parametric bootstrap, are shown in
the table cell tooltips and included in table downloads.

Benchmark speed
---------------

Multi-day: tests take several days to run on GPU.

Data availability
-----------------

Input structures:

* Weber et al., Efficient Long-Range Machine Learning Force Fields for
  Liquid and Materials Properties. arXiv:2505.06462 [physics.chem-ph]

Reference data:

* Same as input data
* Experimental


Water ethanol density curves
============================

Summary
-------

Benchmark of the density of water-ethanol mixtures for different concentrations of ethanol, compare to experiment.
1 ns of NPT MD on about 120 water/ethanol molecules for 6 concentrations.

Metrics
-------

1. rms of the density difference.
2. rms of the excess volume difference.
3. Concentration of the minimal excess volume.


For each system, the density is calculated by taking the average density of an NPT molecular
dynamics run. The first half of the simulation, here 500 ps, is omitted from the density
calculation. This is compared to the reference density, obtained from experiment.
The excess volume is computed as the difference between the actual molar volume of the mixture and the ideal molar volume obtained by linear combination of the pure-component molar volumes.
The concentration of the minimal excess volume is estimated by fitting a quadratic to the three grid points surrounding the minimum and taking the vertex of the parabola.

The 95 % confidence interval of each predicted density, from sampling noise and
accounting for correlation between frames, is shown as an error bar on the density
curve. Confidence intervals of the metrics, propagated from these by a parametric
bootstrap, are shown in the table cell tooltips and included in table downloads. These
do not include uncertainties in the experimental reference data.

For all three metrics, the ``good`` threshold is the measurement error plus the error
from the density grid resolution. Both are negligible for the two RMSEs, so those
thresholds are 0. The only non-negligible case is the grid resolution for the
concentration of the minimum, which gives 0.02. Sampling noise is not included.

Benchmark speed
---------------

Multi-day: tests take several days to run on GPU.


Data availability
-----------------
Input structures:
Packmol generated

Reference data:
* M. Southard and D. Green, Perry’s Chemical Engineers’ Handbook, 9th Edition. McGraw-Hill Education, 2018.
* Experimental


Bond length distribution
========================

Summary
-------

Performance in maintaining physically reasonable covalent bond lengths during molecular
dynamics of small organic molecules. For each of a set of molecules covering the C-C, C=C,
C#C, C-N, C-O, C=O and C-F bond types, an NVT molecular dynamics simulation is run at 300 K
starting from a QM-optimised reference geometry, and the deviation of a tracked bond from
its reference length is measured along the trajectory.

Metrics
-------

1. Bond length deviation

The length of the tracked bond is measured at each frame of the trajectory, and its absolute
deviation from the reference bond length is averaged over the trajectory and across all
molecules. A well behaved potential keeps bonds close to their reference length, so a lower
deviation is better.

A histogram shows the distribution of the sampled bond length deviations for each model.

Benchmark speed
---------------

Slow: 8 molecules of 4-13 atoms, one MD simulation each, of 1,000,000 steps, i.e. 1 ns at a
1 fs timestep. The molecules are small, so the cost per step is dominated by per-call
overhead rather than by system size, and tests are likely to take a couple of hours per
model on GPU. Faster inference can be achieved using the jax-accelerated simulations in
MLIP Audit directly.

Data availability
-----------------

Input structures:

* MLIP Audit benchmark suite, InstaDeep. Reference geometries selected from the QM9 dataset
  (Ramakrishnan et al., Scientific Data 1, 140022, 2014).

Reference data:

* QM-optimised equilibrium bond lengths of the reference geometries.


Ring planarity
==============

Summary
-------

Performance in maintaining planar aromatic rings during molecular dynamics simulations
of small organic molecules, evaluated on 6 molecules with aromatic ring systems
selected from the QM9 dataset. For each molecule, an NVT molecular dynamics simulation
is run at 300 K starting from the QM9-optimised geometry, and the deviation of
the ring atoms from their best-fit plane is measured along the trajectory.

Metrics
-------

1. Planarity deviation

At each frame of the trajectory, the ring atoms are fitted to a plane and the root mean
square deviation of the atoms from that plane is calculated. This is averaged over the
trajectory and across all molecules. Aromatic rings are planar, so a well-behaved
potential keeps this deviation small; a lower deviation is better. If any molecule is
unstable (fails with an error or the simulation explodes), the metric is reported as
NaN, as is the benchmark score.

2. Planarity deviation (stable only)

The planarity deviation, averaged only over the molecules whose simulations were
stable. This is identical to the metric above unless any molecule was unstable, in which
case it still gives a value while the metric above is NaN. It is reported for
information only and does not contribute to the benchmark score.

A histogram shows the distribution of the sampled planarity deviations for each model,
using only stable simulations.

Benchmark speed
---------------

Slow: 6 molecules of 12-16 atoms, one MD simulation each, of 1,000,000 steps, i.e. 1 ns at a
1 fs timestep. The molecules are small, so the cost per step is dominated by per-call
overhead rather than by system size, and tests are likely to take a couple of hours per
model on GPU. Faster inference can be achieved using the jax-accelerated simulations in
MLIP Audit directly.

Data availability
-----------------

Input structures:

* MLIP Audit benchmark suite, InstaDeep. Starting geometries selected from the QM9 dataset
  (Ramakrishnan et al., Scientific Data 1, 140022, 2014).

Reference data:

* QM-optimised starting geometries from QM9 (:math:`B3LYP/6-31G(2df,p)` level of theory).


Stability
=========

Summary
-------

Performance in running stable molecular dynamics across a diverse set of
systems: small molecules (containing H/C/N/O, sulfur, and halogens), peptides
in vacuum (neurotensin, PDB: 2LNF; cyclic oxytocin, PDB: 7OFG), a protein in
vacuum (PDB: 1A7M), and solvated peptides with and without counter-ions.
Each system is run with a 100,000 step NVT molecular dynamics simulation at 300 K,
with a frame saved every 100 steps.

Metrics
-------

1. Stability score

The stability score as computed by MLIP Audit. Computed as:

.. math::

   S =
   \begin{cases}
   0, & \text{the simulation failed with an error} \\
   \frac{1}{2} \frac{f_\mathrm{e}}{N}, & \text{the simulation exploded} \\
   \frac{1}{2} + \frac{1}{2} \frac{f_\mathrm{h}}{N}, &
   \text{no explosion, but a hydrogen was lost} \\
   1, & \text{stable for the whole trajectory}
   \end{cases}

where :math:`N` is the total number of frames the simulation is run for,
:math:`f_\mathrm{e}` is the frame where the system exploded, and
:math:`f_\mathrm{h}` is the frame where a hydrogen drifted at least 2.5 Å away
from all heavy atoms. The reported value is the mean of :math:`S` over all systems.
The mean is between 0 and 1, where higher is better.

A scatter plot below the table shows the stability score for each system and
model. Individual models can be toggled via the legend.

Benchmark speed
---------------

Very slow: tests are likely to take many hours on GPU. Faster simulation times can be
achieved using the jax accelerated simulations in MLIP Audit directly.

Data availability
-----------------

Input structures:

* MLIP Audit benchmark suite, InstaDeep.
  Structures derived from PDB entries 2LNF, 7OFG, and 1A7M.


Inference speed
===============

Summary
-------

Measure of model inference speed and how it scales with system size. A
size-stratified dataset of 13 biomolecular structures (71-6714 atoms) is used.
For each system the model forward pass (energy + forces) through the model's
ASE calculator is timed.

Metrics
-------

1. Forward time / atom

For each structure, the mean wall-clock time of a single model forward pass
(energy + forces) is measured, excluding warm-up passes, and divided by the number of
atoms. The reported metric is the mean of this per-atom forward time across
structures, omitting the slowest 20% of passes, in microseconds per atom. Lower is faster.
If the forward pass fails for any structure, the metric is reported as NaN.

Models are timed through their ASE calculators in low (float32) precision, as used for
the molecular dynamics benchmarks. Each timed pass forces a full ``calculate()`` call,
so the timing can include the calculator's own neighbour-list construction and per-call
overhead. By contrast, MLIP Audit times its native force fields on the pure network
forward pass over a pre-built graph. The two paths measure different work, so these
timings should not be compared directly with MLIP Audit's own inference-speed results.

The accompanying scaling plot shows the model throughput (number of atoms divided by the
forward-pass time, in atoms per second) against the number of atoms on log-log axes,
with a power-law fit per model.

This is a wall-clock, hardware-dependent measurement rather than a level of theory:
results are only comparable across models run on the same hardware. The reference
hardware is an NVIDIA H100 GPU.

Benchmark speed
---------------

Low: tests are likely to take minutes to run on GPU.

Data availability
-----------------

Input structures:

* MLIP Audit benchmark suite, InstaDeep. A size-stratified set of 13 structures
  taken from the PDB (elements C, N, H, O, S, P): mostly protein chains, plus a
  peptide and an RNA fragment.

Reference data:

* Not applicable: this is a wall-clock hardware measurement, not a comparison to a
  reference level of theory.
