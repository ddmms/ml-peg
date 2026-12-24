==========
Landscapes
==========

Benchmarks built on Landscape17, a set of potential energy conformational landscapes
for six rMD17 molecules, here reconverged at ωB97M-V/def2-TZVPD, the OMol25 level
of theory. Each landscape is a network of minima connected by transition states:
29 minima and 67 transition states in total, with a DFT Hessian for every
stationary point.

Every number in the tables is pooled over the six molecules, and so leans
heavily on aspirin: aspirin alone is 11 of the 29 minima and 37 of the 67
transition states.

Every benchmark here runs the model in float64. That is a requirement rather than a
preference: the saddle search takes its curvature from finite differences of
forces, which in float32 are dominated by noise. A model that stays in float32
whatever it is asked for is held to the same criteria, and can lose minima to
its precision: L-BFGS-B stops once the energy no longer changes at that
precision, which on these molecules can leave more force than a minimum may
keep.

Every benchmark here needs topsearch and Sella, both in the ``topsearch``
dependency group (``uv sync --group topsearch``), and is skipped without them.
It is a group, not an extra, as the topsearch fork is not on PyPI. The saddle
searches run in a process of their own, which loads the model again, and only
that process imports Sella, because importing it reconfigures JAX for the whole
process: float64, the CPU unless ``JAX_PLATFORMS`` is set, and a persistent
compilation cache under ``~/.cache/sella`` unless ``JAX_COMPILATION_CACHE_DIR``
is set. The rest of the session, and any JAX model in it, is left as it was.

.. _stationary-points:

Stationary points
=================

Summary
-------

The model is handed the DFT stationary points and judged on what it does with
them. Nothing is searched for: every geometry is supplied.

Metrics
-------

1. Energy and force at each stationary point

   The energy error at the 96 DFT minima and transition states, each method
   measured from its own per-molecule mean so that a constant offset cancels.

   DFT forces are zero there to within the reference's convergence (an RMS of
   2.6 meV/Å), so there is no reference to compare against. What the model
   reports is the residual: how far from stationary the DFT geometry is under
   this model, as an RMSE over every force component. It is reported but not
   scored (see Scoring). It predicts whether the structure will survive
   reconvergence, and it is not interchangeable with the RMSD on reconvergence
   below -- a model can disagree sharply along a stiff direction and barely
   move, or mildly along a soft one and travel far.

2. RMSD on reconvergence

   Each reference minimum is relaxed under the model and each transition state
   refined with Sella. A good model leaves the structure where it is; the
   distance it travels is the metric. Saddles are the harder case, having one
   direction of negative curvature, and a model may have no saddle nearby at
   all. Saddles converged is the fraction of the 67 for which Sella reaches a
   first-order saddle within its step budget, and Minima converged the fraction
   of the 29 minima whose relaxation converges and ends at a minimum of the
   model: no atom has more than 1e-2 eV/Å of force left, and with translations
   and rotations projected out, the model's Hessian there has no curvature
   below −1e-3 eV/Å² and some above +1e-3 eV/Å², so a surface flat in every
   direction holds no minimum. The distances are taken over every reference
   structure, a failure counting as worse than any distance (see Scoring).

3. Connectivity preserved

   The fraction of 66 of the 67 reference transition states whose reconverged
   saddle is still within 0.3 Å of DFT's and joins the same two minima, so a
   saddle that fails to reconverge counts against it. A saddle further away is
   another transition state, as in the landscape search, where it would not be
   matched. This is reported with the saddle reconvergence rather than as a
   test of its own, because the search already
   descends from each saddle to the minima it joins; separating them would
   mean running the whole search twice for a result already in hand.

   Azobenzene's ts0_1_0 is left out, as in the landscape search: one nitrogen
   inverts through a linear C-N=N, and as the saddle and its reaction mode are
   mirror-symmetric, which minima a descent from it reaches is decided by
   numerical noise -- two identical runs of mace-omol disagreed there. It still
   counts towards Saddles converged and the saddle drift. Even without it, two
   identical runs can differ by a connection, though every saddle lands in the
   same place.

4. Hessian comparison

   Normal mode overlaps against the DFT Hessian, the overlap of the reaction
   mode at saddles, and how much softer or stiffer than DFT the model is
   overall, in percent. It also reports the curvature error over the softest
   third of the modes, where a landscape lives, and the ratio of the model's
   negative eigenvalue at a saddle to DFT's: the curvature along the reaction
   coordinate, a proxy for the imaginary frequency that enters the tunnelling
   correction and the transition state theory prefactor. That ratio is folded as
   ``min(r, 1/r)``, so a barrier top too sharp counts against a model as much
   as one too flat by the same factor. Reaction modes present is the fraction of
   the 67 saddles where the model, at the DFT geometry, curves like a
   first-order saddle along DFT's reaction: downhill along the mode matched to
   DFT's reaction mode, and along no other direction more than a hundredth as
   steep. The hundredth is a tolerance for a nearly flat direction rather than a
   measured threshold; DFT has a single downhill direction at every saddle, so
   it passes at all 67. A surface that curves downhill in several directions is
   downhill along the matched mode too, so that alone is not enough. The
   reaction mode overlap is taken over those saddles alone, and the curvature
   over all 67, a saddle without the reaction mode counting as 0. It is a
   snapshot at the DFT
   geometry, unlike Saddles converged, which counts searches that walk to a
   saddle of the model's own, and the two can differ widely.

   The model's Hessian is taken by central finite differences of its forces,
   with a 1e-3 Å step, at the DFT geometry. Both Hessians are compared with
   translations and rotations projected out, and modes are matched one to one
   by overlap. The Hessians are Cartesian, not mass-weighted, so their
   eigenvalues are curvatures rather than squared vibrational frequencies.

Scoring
-------

Stiffness error, Soft mode curvature error, Reaction modes present and
Reaction mode curvature carry half the weight of the other metrics. They depend
on the level of theory a model was trained at: a model trained at another level
is not curved like these Hessians, even if it reproduces its own level
perfectly. Normal mode overlap keeps full weight, as mode directions barely
depend on the level: the four molecular MACE models tested score 0.990 to 0.995
against the ωB97X/6-31G(d) Hessians of Landscape17 v2 and 0.998 to 1.000
against these.

Reaction mode overlap is reported but not scored. It is taken over the saddles
where the model has the reaction mode, so scoring it would reward a model for
losing the mode at its hardest saddles: mace-mp-0a's 0.984 is over 2 of the
67. Force RMSE is not scored either: its target is no force at all, so a model
with zero force everywhere would score it perfectly. The reconverged RMSDs
measure what that force does to the structure, which no such model can fake.

No scored metric counts a failure as better than a miss. The drift metrics are
taken over every reference structure, each
drift capped at 0.34 Å, their *bad*, and a relaxation or search that did not
converge counted as 0.5 Å, beyond it: failing a structure never improves them,
and a drift metric above 0.34 Å shows failures. Reaction mode curvature counts
a saddle where the model does not have the reaction mode as 0. Minima
converged, Saddles converged and Reaction modes present say how many such
structures there are.

Models whose run failed or was interrupted are not read: they score NaN, and
the app reports why. A model whose outputs of one kind are incomplete -- a
structure missing, a file that cannot be read, or a record that lacks a field
its metrics read or holds an infinite value in one -- scores NaN on every metric
built on them, rather than being scored on the structures it has. The reference
itself, the mock model's outputs, is read only once the mock's run completed at
the current protocol, and must hold as many structures of each molecule as
Landscape17 v3 (29 minima and 67 transition states in all), or the analysis
stops; otherwise a model with the same gap as the reference would be scored on
the rest.

The thresholds come from the reference wherever it supplies one:

* **Energies.** *Bad* is what a model that knows nothing scores -- the same
  energy for every structure of a molecule -- which is the spread of the
  reference's own relative energies: 12.6 meV/atom at the stationary points.
  *Good* is 1 meV/atom, a judgement call: about half a kcal/mol over the
  largest molecule, azobenzene (24 atoms).
* **Forces** (unscored). *Good* is the reference's own residual force, 2.6 meV/Å: its
  geometries are converged until no force component exceeds 1e-3 eV/Å at the
  minima and 1e-2 eV/Å at the transition states. *Bad* is 129 meV/Å, the RMS
  of the analytic forces ωB97M-V/def2-TZVPD feels at the same structures
  optimised at ωB97X/6-31G(d) (Landscape17 v2; gpu4pyscf, direct SCF,
  (99, 590) grid, (50, 194) VV10 grid): the force one level of theory's
  stationary points carry at another.
* **Drift** (minima and saddle RMSD, median and 90th percentile). *Bad* is
  0.34 Å, the separation of the closest two distinct reference minima: past it,
  a structure that drifted cannot be told from one that landed on another
  minimum. *Good* is 0.01 Å, a judgement call. A model trained at the
  reference's own level of theory meets it at the median minimum but not at the
  median saddle: the reference's saddles and the search both stop at forces of
  about 1e-2 eV/Å, which pins a saddle only loosely along its soft modes. The
  search itself repeats to 2e-5 Å.
* **Coverage** (saddles converged, connectivity preserved). *Good* is 1, with
  no slack: a perfect model of the reference scores 1 by construction, since
  every search starts at its own saddle. A model trained at another level of
  theory may lose a little here, and rightly: reconverging the reference from
  ωB97X/6-31G(d) to this level kept all 67 saddles but changed the minima 4 of
  them join. *Bad* is 0, what a model that finds nothing scores.
* **Minima converged.** *Good* is 1, with no slack: a model that has lost a
  reference minimum still relaxes to one of its own, and its drift records the
  loss. *Bad* is 0.
* **Reaction modes present.** *Good* is 1, with no slack: DFT has a reaction
  mode at all 67 saddles, and unlike a search, this snapshot at the DFT geometry
  needs no room for a saddle lost elsewhere. *Bad* is 0, a model with none.
* **Mode overlaps** (Reaction mode overlap unscored). *Good* is 0.99,
  an 8° misalignment. *Bad* is what a model that knows nothing scores. The
  reference eigenvalues on modes pointing in random directions, through the
  same projection and matching, give 0.33 on both overlaps, a 71°
  misalignment. A model predicting a constant energy has a zero Hessian, whose
  modes are the projection's own basis; on these Hessians they align better
  than random, at 0.426, so Normal mode overlap's *bad* is 0.43. A zero Hessian
  has no reaction mode, so Reaction mode overlap keeps 0.33.
* **Stiffness.** *Good* is 2%, a judgement call, about 1% in frequency. *Bad*
  is 20%. An error
  that scales the whole Hessian scales every frequency by its square root, so
  20% is about 10% in frequency, the error of uncorrected Hartree-Fock
  frequencies. A know-nothing score cannot serve as *bad*, as the metric
  measures overall scale only: modes in random directions, or the reference's
  mean curvature on every mode, score 58%, but one well-chosen curvature on
  every mode (90 eV/Å²) scores 1.6%. The other Hessian metrics catch such a
  model.
* **Soft mode curvature.** 0.02 and 0.2 eV/Å², about 1% and 8% of the median
  curvature of the softest third of the reference modes, 2.61 eV/Å².
* **Reaction mode curvature.** *Good* is 1. *Bad* is 0.53, what a single
  imaginary eigenvalue predicted for every saddle scores, so a model at or
  below it shows no skill there.

Protocol
--------

The settings are fixed in ``calc_stationary_points.py``:

* Minima are relaxed with topsearch's L-BFGS-B to a gradient criterion of
  1e-6 eV/Å, within 1000 iterations; it usually stops just short of that, once
  the energy no longer decreases at machine precision, leaving forces of at
  most 5.3e-5 eV/Å. topsearch bounds every coordinate, so L-BFGS-B's first
  step moves each atom by its force, read in Å, and a model with a hole within
  that reach can fall into it. A relaxation that scipy does not report as
  converged (the iteration limit, or a line search that could go no further),
  or whose end point is not a minimum of the model (see Metrics), has not
  converged: it counts against Minima converged, and as a failure in the
  minima drift. scipy's report alone is not enough: L-BFGS-B stops an atom at
  a coordinate bound and reports convergence whatever force is left on it.
* Transition states are refined by Sella (first order, internal coordinates)
  within 150 steps, until no atom has more than 1e-2 eV/Å of force left,
  starting from the model's Hessian (central differences, 1e-3 Å steps). Sella
  measures the forces projected onto its internal coordinates, which leave out
  any net force or torque on the molecule, so the model's own forces must meet
  the criterion too. The result counts only if the model's Hessian there makes
  it a first-order saddle: with translations and rotations projected out, its
  lowest curvature is below −1e-3 eV/Å², and any second negative one is at most
  a tenth of it. A search is stopped if it brings two atoms within 0.7 Å of
  each other, or would need more than 20 Hessians.
* From each saddle, topsearch's steepest descent pushes off along the reaction
  mode both ways and minimises with the same L-BFGS-B to 1e-3 eV/Å, within a
  budget of 200 iterations that more than half of the descents use up. Its
  first step is the same too, so a hole within its reach can lose the
  connection. Each endpoint is then relaxed as the minima are, and has reached
  a minimum when it is one of the model's, as for the minima; it is identified
  with the nearest
  reference minimum within 0.3 Å, and connectivity is credited only when both
  endpoints reach minima, from a saddle within 0.3 Å of the reference's. A
  saddle not reached within the budget, or not first order, counts against
  Saddles converged and Connectivity preserved, and as a failure in the saddle
  drift.
* Every structure is a neutral singlet.
* No dispersion correction is added to any model, although the reference,
  ωB97M-V, includes dispersion through its VV10 term: a model trained without
  it, such as mace-mp-0a (PBE), is compared as it is.

A model error on a structure is warned about and recorded where it happened,
and the run carries on with the rest. A NaN or infinite energy, force or
Hessian from the model at a DFT geometry counts as an error too. Once
everything else is written, the run fails, so that ml-peg's run log records it:
the analysis leaves the model out until it is rerun, and ``--skip-completed``
reruns it. An error is no result, so outputs read without a log still score NaN
on the metrics it feeds: in a relaxation, Minima converged and the minima
RMSDs; in a saddle search, Saddles converged, the saddle RMSDs and Connectivity
preserved; in the descents from a saddle found, or their endpoints,
Connectivity preserved alone, the saddle kept; in a single point, the energy or
force metric that failed; in a Hessian, every Hessian metric. A relaxation or
search that runs out of steps is the model's result, not an error, and still
counts against it.

Benchmark speed
---------------

Slow: about 45 minutes to 1.6 hours of NVIDIA H200 time per model for the MACE
models tested, about three quarters of it the saddle reconvergence (mace-omol:
76 minutes for the saddles, 20 for everything else). The saddles and the rest
can run at once on separate GPUs; these times were measured with ten such jobs
sharing one eight-GPU machine.

Data availability
-----------------

Input structures:

* The 29 minima and 67 transition states of Landscape17 v3, reconverged at the
  OMol25 level of theory by Luke Dicks (Xyme) from those of Landscape17:
  Cărare, V. et al. Global properties of the energy landscape: a testing and
  training arena for machine learned potentials. npj Comput. Mater. (2025).
  https://doi.org/10.1038/s41524-025-01878-x

This benchmark uses Landscape17 v3
(https://github.com/VladCarare/mlp-landscapes/releases/tag/landscape17-data-v3-omol-level).
Its README lists what changed from the previous release, v2, at
ωB97X/6-31G(d): the level of theory, one new malonaldehyde minimum, and four
transition states that join different minima, each checked by IRC.

Reference data:

* Energies, geometries and Hessians at the 96 stationary points:
  ωB97M-V/def2-TZVPD in PySCF 2.14 / GPU4PySCF 1.9, grid level 3, SCF
  converged to 1e-10 Hartree. Minima are converged until no force component
  exceeds 1e-3 eV/Å, and transition states, by hybrid eigenvector following,
  until none exceeds 1e-2 eV/Å. The Hessians come with translations and
  rotations projected out.
