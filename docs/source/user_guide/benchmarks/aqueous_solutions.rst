==================
Aqueous solutions
==================

Bulk water
==========

Summary
-------

Performance in reproducing the structure and dynamics of liquid water, compared to
ab initio molecular dynamics. The system is 64 water molecules (192 atoms) in a
12.42 Å cubic box.

Metrics
-------

Each model is used to run Langevin NVT molecular dynamics at 330 K with a 0.5 fs
timestep and a friction coefficient of 5 ps\ :sup:`-1`. The thermostat damps the
velocity correlations that the VDOS and VACF scores compare, so it is kept weak. The
first 25 ps are discarded as equilibration, and the following 300 ps are used for
analysis, with frames stored every 2 fs.

All three metrics are curve similarity scores. For each curve ``f`` (e.g. one element
pair's RDF), the model curve is interpolated onto the reference grid and the score is
``100 * (1 - sum|f_ref - f_model| / (sum f_ref + sum f_model))``, so 100 corresponds to
perfect agreement. Each metric is the mean score over all curves of that type.

1. RDF score

Radial distribution functions for the O-O, O-H and H-H pairs, computed up to half the
box length.

2. VDOS score

Vibrational density of states for O and H, obtained from the Fourier transform of the
velocity autocorrelation function.

3. VACF score

Velocity autocorrelation function for O and H, normalised to one at zero time, and
compared up to a lag of 1 ps, the half-width of the window from which the VDOS is
computed. Beyond this the VACF has decayed into statistical noise, which would otherwise
dominate the score. As VACFs can be negative, absolute values are used in the
denominator of the score.

Benchmark speed
---------------

Very slow: 650,000 MD steps (325 ps at a 0.5 fs timestep) of a 192-atom system.
Measured runtime with ``mh-1-omol`` is just over 10 hours.

Data availability
-----------------

Input data:

* The initial configuration is a periodic box of liquid water at the experimental
  density under ambient conditions, containing 64 water molecules in a 12.42 Å cubic
  cell.

Reference data:

* A 100 ps ab initio molecular dynamics trajectory of the same system, generated
  with CP2K at the PBE-D3(0) level (zero-damping D3 dispersion) and used in the
  MACE-MP-0 study [1]_.
* The curve similarity metrics also follow the scoring framework of Advincula
  et al. [2]_.
* RDF, VDOS and VACF analysis is adapted from:

  * C. Schran, F. L. Thiemann, P. Rowe, E. A. Müller, O. Marsalek, and A. Michaelides,
    "Machine learning potentials for complex aqueous systems made simple," Proc. Natl.
    Acad. Sci. U.S.A., vol. 118, e2110077118, Sept. 2021.
    https://doi.org/10.1073/pnas.2110077118


Ice Ih
======

Summary
-------

Performance in reproducing the structure and dynamics of hexagonal ice Ih, compared to ab initio
molecular dynamics. The system is 96 water molecules (288 atoms) in a
13.49 x 15.58 x 14.64 Å orthorhombic cell.

Metrics
-------

Each model is used to run Langevin NVT molecular dynamics at 250 K with a 0.5 fs
timestep and a friction coefficient of 5 ps\ :sup:`-1`, as for bulk water. The first
25 ps are discarded as equilibration, and the following 300 ps are used for analysis,
with frames stored every 2 fs.

The metrics are the same curve similarity scores as for `Bulk water`_:

1. RDF score

Radial distribution functions for the O-O, O-H and H-H pairs, computed up to half the
shortest cell length.

2. VDOS score

Vibrational density of states for O and H.

3. VACF score

Velocity autocorrelation function for O and H, normalised to one at zero time, and
compared up to a lag of 1 ps, as for bulk water.

Benchmark speed
---------------

Very slow: 650,000 MD steps (325 ps at a 0.5 fs timestep) of a 288-atom system.
Measured runtime with ``mh-1-omol`` is approximately 15 hours.

Data availability
-----------------

Input data:

* A supplied ice Ih configuration containing 96 water molecules in an orthorhombic
  simulation cell. Its original construction procedure and source have not been
  established.

Reference data:

* A 100 ps ab initio molecular dynamics trajectory of the same system, generated
  with CP2K at the PBE-D3(0) level (zero-damping D3 dispersion) and used in the
  MACE-MP-0 study [1]_.
* RDF, VDOS and VACF analysis is adapted from Schran et al. (2021), with the
  curve similarity metrics also following Advincula et al. [2]_, as for
  `Bulk water`_.


Ca2+ in water
=============

Summary
-------

Performance in reproducing the hydration structure of a Ca\ :sup:`2+` ion in water,
compared to molecular dynamics with reference MLIPs at the PBE-D3, r2SCAN and
CCSD(T) levels.
The system is one Ca\ :sup:`2+` ion and 125 water molecules in a 15.577 Å cubic box.

.. note::

    All three references are molecular dynamics with MLIPs (MACE models trained on
    PBE-D3, r2SCAN and MP2 + Δ-CCSD(T) data), not ab initio molecular dynamics. Ab
    initio MD cannot reach the nanosecond timescales needed to sample the exchange of
    water in the first hydration shell of Ca\ :sup:`2+`. The metrics therefore
    measure agreement with each reference MLIP, which stands in for its level of
    theory.

Metrics
-------

1. CN error (CCSD(T) MLIP)

Absolute error in the Ca-O coordination number compared to the CCSD(T) MLIP reference.

Each model runs Langevin NVT molecular dynamics at 298 K. The
first 100 ps are discarded, and the following 500 ps are analysed. Oxygen atoms are
counted within the first minimum of the Ca-O g(r) of each model and reference. 95 %
confidence intervals, from sampling noise and accounting for correlation between frames,
are shown in the table cell tooltips.

The first minimum is found as follows:

* The peak is the highest point of the unsmoothed g(r).
* g(r) is smoothed with a Savitzky-Golay filter, and searched from the peak to 1.5 Å
  beyond it, keeping track of the lowest value so far.
* The search stops once the lowest value so far is below half the height of the
  unsmoothed peak, and the smoothed g(r) is more than 0.1 above that lowest value. Rises
  before g(r) has fallen below half the peak height are treated as noise and ignored.
* The first minimum is the lowest point of the smoothed g(r) before the search stopped,
  or in the whole 1.5 Å range if it did not stop.

2. RDF score (CCSD(T) MLIP)

Similarity of the Ca-O and Ca-H radial distribution functions to the CCSD(T) MLIP
reference.

Each RDF is scored as for `Bulk water`_, and the two scores are averaged. A score of
100 indicates perfect agreement.

3. CN error (PBE-D3 MLIP)

Same as (1), but compared to the PBE-D3 MLIP reference. Not scored by default.

4. RDF score (PBE-D3 MLIP)

Same as (2), but compared to the PBE-D3 MLIP reference. Not scored by default.

5. CN error (r2SCAN MLIP)

Same as (1), but compared to the r2SCAN MLIP reference. Not scored by default.

6. RDF score (r2SCAN MLIP)

Same as (2), but compared to the r2SCAN MLIP reference. Not scored by default.

Benchmark speed
---------------

Multi-day: 1,200,000 MD steps (600 ps at a 0.5 fs timestep) of a 376-atom system;
about 3 days per model for ``mace-polar-1-m`` on an NVIDIA H100 GPU.

Data availability
-----------------

Input structures:

* One Ca\ :sup:`2+` ion and 125 water molecules, the starting structure of all
  the reference trajectories.

Reference data:

* NVT MD trajectories at 298 K, run with a PBE-D3 MACE model (785 ps) and an
  unpublished r2SCAN MACE model (2482 ps). The PBE-D3 model was trained on PBE-D3
  energies and forces recomputed for the structures of the training set of O'Neill
  et al. [3]_.
* An NVT MD trajectory (9139 ps) at 300 K, run in LAMMPS with the MP2 + Δ-CCSD(T)
  MACE model of O'Neill et al. [3]_.
* Each reference trajectory is the whole run after 100 ps of equilibration, with
  frames 1 ps apart. The references are longer than the models' 500 ps, so that
  they add little sampling noise to the comparison. They are analysed once, in the
  same way as the model trajectories, giving coordination numbers of 6.00 (PBE-D3),
  6.83 (r2SCAN) and 7.56 (CCSD(T)).
* The benchmark data contain the results of that analysis for each reference (the
  Ca-O and Ca-H RDFs, the Ca-O running coordination number, its first minimum,
  and the mean coordination number with its uncertainty), not the trajectories.

Tool and computational resource disclosure
------------------------------------------

The benchmark code, tests and this documentation were drafted with Claude
(Anthropic), then reviewed and revised by the implementer. The implementer takes full
responsibility for the code and documentation.

.. [1] I. Batatia et al., "A foundation model for atomistic materials chemistry,"
   The Journal of Chemical Physics **163**, 184110 (2025).
   https://doi.org/10.1063/5.0297006

.. [2] X. R. Advincula, Y. Litman, J. Shi, F. Della Pia, C. Schran, and
   A. Michaelides, "How Good Is DFT for Solid-Liquid Interfaces? A Comparison
   With the Random-Phase Approximation for Water on Graphene,"
   arXiv:2610.09685 (2026). https://arxiv.org/abs/2610.09685

.. [3] N. O'Neill, B. X. Shi, W. C. Witt, B. I. Armstrong, A. Niyogi, W. J. Baldwin,
   P. Raiteri, C. Schran, A. Michaelides, and J. D. Gale, "From Accurate Quantum
   Chemistry to Converged Thermodynamics for Ion Pairing in Solution," Journal of the
   American Chemical Society **148**, 49885-49897 (2026).
   https://doi.org/10.1021/jacs.6c20276
