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

Every benchmark here asks for the model in float64. That matters rather than being a
preference: the saddle search takes its curvature from finite differences of
forces, which in float32 are dominated by noise. Some backends cannot run in float64
and ignore the request, so their results here are in float32. Such a model is
held to the same criteria, and can lose minima to its precision: L-BFGS-B stops
once the energy no longer changes at that precision, which on these molecules
can leave more force than a minimum may keep.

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

.. _landscape-search:

Landscape search
================

Summary
-------

The harder question: given one conformer and no further reference
information, how much of the landscape does the model find on its own, and how
accurately?

A model can hold every stationary point it is handed and still fail to locate
them unaided, and it can also invent minima the reference does not contain.

This tests the model and the search together, which is the point -- a potential
is only useful for exploring a surface if a search can traverse it -- but it
means the search settings form part of the benchmark. They are fixed, and the
same for every model.

Metrics
-------

A found structure counts only if the model holds it as what the search says it
is, judged on the model's Hessian with translation and rotation projected out.
A minimum is judged by the stationary points benchmark's rule: no atom with
more than 0.01 eV/Å of force left, no curvature below -0.001 eV/Å², and some
curvature above 0.001 eV/Å². A transition state must be a first-order saddle:
its lowest curvature is below -0.001 eV/Å², and any second negative curvature
is at most a tenth of it -- the rule Landscape17 itself was built with, under
which two negative modes are one saddle when one dominates. The search itself
checks neither: topsearch ends a saddle search on the force alone, and adds the
minima its steepest descents end in without checking them. Its own check for a
minimum is not used, as it keeps translation and rotation in and passes a
second-order saddle whose forces are small.

The five searches find most structures several times, so copies are merged and
each structure counts once. Two found structures are copies when they are
closer than 0.15 Å for minima or 0.09 Å for saddles: just under half the gap
between the two closest distinct DFT structures of each kind (paracetamol's
minima 2 and 3, 0.340 Å apart; aspirin's two closest saddles, 0.195 Å apart),
so that a model that finds both of such a pair is not taken to have found one.
A merged structure is compared with DFT through its closest copy, and a
structure the model does not hold is never merged with ones it does. Only
structures the model holds that have the molecule's bonding and no distorted
bond (items 5 and 6) are matched to the reference or measured against it: the
others count in none of items 1 to 4, 7 and 8.

1. Minima and transition states recovered

   The fraction of reference stationary points the search locates, within
   0.3 Å RMSD (permutation- and inversion-aware). Matching is one to one, so
   it counts the reference structures that have a match: two found minima
   near the same DFT minimum recover it once. The pairing makes as many
   matches as it can, then picks the closest. One reference saddle,
   paracetamol's ts2_3_2, is so flat (curvature -0.0045 eV/Å²) that its
   position along the reaction mode is uncertain by about 0.3 Å, the matching
   radius itself: the four models that find most saddles sit 0.239 to
   0.325 Å from it, three inside the radius and one just outside, so whether
   it counts as recovered can turn on that uncertainty rather than on the
   model.

2. RMSD to the matched reference structure

   How accurately the recovered structures are placed, over the matched pairs
   only and so always within the 0.3 Å matching radius.

3. Connectivity preserved

   The fraction of 66 of the 67 reference transition states that the search
   both recovered and found joining the same pair of minima as in the
   reference, through any of its copies of the saddle. Taken over every
   reference rather than the recovered ones, so a model that finds few cannot
   score well on the few it finds. Both endpoints must be minima the model
   holds as such, within 0.3 Å of the reference pair, and two different minima
   of the search: a saddle whose steepest descents end in the same structure
   joins nothing. Where the reference records a saddle joining a minimum to
   itself, a rearrangement between symmetry-equivalent copies, the model is
   credited when its saddle joins two distinct copies of that minimum. Like
   recovery, it is one to one: each found saddle connects at most one
   reference. Eight pairs of reference saddles join the same minima less than
   0.6 Å apart, so one found saddle can lie within the matching radius of
   both, and it is credited with one of them.

   Azobenzene's ts0_1_0 is left out. It is the saddle where one nitrogen
   inverts through a linear C-N=N, recorded as joining minima 0 and 1. It and
   its reaction mode are mirror-symmetric, and a descent that keeps the mirror
   plane stops on two other saddles, ts0_0_0 on the cis side and ts1_1_0 on
   the trans side, both symmetric bifurcation points: DFT reaches minima 0
   and 1 only by breaking the symmetry. A search cannot be expected to show
   the connection. It still counts towards the transition states recovered.

4. Extra minima and transition states

   Structures with the molecule's bonding and no distorted bond, held by the
   model, further than 0.3 Å from every reference structure, per reference
   structure. Divided by the reference count rather than by what the model
   found, so that finding more cannot dilute it. Neither is scored. The
   reference maps the low-energy landscape, and a search can wander far above
   it: all ten of mace-omol's extra minima come from one of its five salicylic
   acid searches, each a reference conformer with the benzene ring bent into a
   boat, 4 to 5 eV above its lowest minimum in its own energies. How many such
   structures a model turns up depends on where its searches happen to go.
   Extra transition states may also be genuine DFT saddles the reference lacks,
   as it was built with a narrower search than this one.

5. Off-reference minima

   Minima whose bonding differs from the molecule's. The search only sets out
   to change conformation, with basin-hopping steps that rotate dihedral
   angles, so in an ideal case the bonding framework never changes. These are
   not automatically wrong -- a model may find a genuine isomer and only place
   it at the wrong energy -- but a model producing many of them lets bonds
   break or form where only the conformation should change.

6. Distorted minima

   Minima with the molecule's bonding but one of its bonds more than 20% away
   from its mean length over the DFT minima. The off-reference test compares
   bonding graphs and cannot see these: a bond crushed to two thirds of its
   length is still a bond, so the structure reads as the right molecule at an
   impossible geometry. The flagged structures are written out beside the
   model's results. Like the off-reference fraction, it is a fraction of the
   minima the model holds, and so, like it, is not scored: a model that holds
   no minima would score it perfectly.

7. RMSD to the nearest found structure

   For every reference minimum and transition state, the distance to the
   closest structure the model holds, matched or not, averaged with each
   distance capped at 0.34 Å: a reference missed by more, or with nothing found
   near it, counts as 0.34 Å, the row's *bad*, so a miss scores as a miss
   however far it is. Unlike item 2 this does not condition on success, so it
   does not flatter a model that found two structures precisely and missed the
   rest. It is a mean rather than a median. Every model measured misses a
   third or more of the saddles, so the median falls among the furthest found
   ones, or past half on the cap itself: over three runs of an earlier version
   of these searches, scored
   against Landscape17 v2, it moved by up to 0.13 Å, the capped mean by at
   most 0.01 Å.

8. Minima near-missed

   Reference minima whose closest found structure lies between the 0.3 Å
   matching radius and 0.45 Å. Recovery is a pass rate over a hard radius, so
   a reference missed by 0.31 Å scores the same as one missed by 3 Å; this
   separates the two. Low recovery with many near misses means the model is
   systematically displaced rather than failing to find the structures, which
   is a correctable offset.

Scoring
-------

The score weights saddles recovered, connectivity and the two nearest-structure
distances by 1, and minima recovered by 0.5; the remaining columns are shown
but not scored. A model that finds nothing scores 0 on every scored column.

Models whose run failed or was interrupted are not read: ml-peg's run log
records it, and their results are partial. A model whose outputs are incomplete
-- a search missing, one the protocol does not run, a file that cannot be read,
or found structures the check step has not judged -- scores NaN on every
metric, rather than being scored on the searches that happen to exist. So does
a model with a search that raised, or with a found structure it could not
evaluate in the check step: an error is no result, and every metric pools every
search. A search that ran and found nothing is the model's result, and counts
as one. A search whose results could not be written stops the run and is left
missing, so the model scores NaN until a rerun writes it.

The thresholds:

* **Coverage** (minima and saddles recovered, connectivity). *Good* is 1, the
  whole reference, and *bad* is 0, what a model that finds nothing scores. No
  model reaches 1 on saddles or connectivity: the search has a fixed budget,
  the same for every model, and a model that agreed with DFT exactly would
  still miss reference saddles that the search does not propose. mace-omol,
  trained at the reference's own level of theory, recovers all 29 minima but
  43 of the 67 saddles.
* **Distances** (nearest and matched RMSD). As for drift in the stationary
  points benchmark: *bad* is 0.34 Å, the separation of the closest two
  distinct reference minima, and *good* 0.01 Å. The matched RMSD cannot exceed
  the 0.3 Å matching radius, which is its *bad*. A reference with nothing found
  within 0.34 Å counts as 0.34 Å, and each of the five models measured misses
  over a third of the saddles, so the nearest saddle distance is in large part
  a second measure of saddle coverage.
* **Extra structures.** *Good* is 0. *Bad* is 0.5, half as many extra
  structures as the reference holds, a judgement call. Neither is scored
  (item 4).
* **Bonding and shape** (off-reference, distorted, near-missed). *Good* is 0,
  which every DFT structure satisfies, and *bad* 0.2, one in five, a judgement
  call.

Protocol
--------

The settings are fixed in ``calc_landscape_search.py``:

* Each molecule is searched five times, each from a different rMD17 conformer
  with its own random seed, by topsearch's network sampling: basin hopping for
  minima, then each minimum paired with its six nearest and the pairs
  connected by nudged elastic band and Sella.
* Basin hopping takes 100 steps, each perturbing up to two dihedral angles by
  up to 180°; each minimisation runs L-BFGS-B to a gradient criterion of
  1e-3 eV/Å within 1000 iterations. Structures within 0.3 Å and
  5 meV of each other are one, but symmetry copies are kept apart so that a
  rearrangement between copies can be searched for, which departs from the
  published runs.
* Six neighbours is the furthest a reference saddle sits down the neighbour
  list of the minima it joins, counting a conformer and its mirror image as one
  structure. The search's own comparison keeps mirror images apart, and under
  it two of aspirin's saddles sit further down, eighth and tenth, so a search
  over exactly the reference minima would not propose them. Because symmetry
  copies are kept, and topsearch
  ranks neighbours by a distance under which a copy is zero away, copies take
  some of the six places: in mace-omol's searches the six nearest hold 2.4
  distinct structures on average in aspirin and 1.3 in paracetamol. Coverage
  is limited accordingly, equally for every model.
* Each pair gets up to three connection attempts. Each saddle guess from the
  band is converged by Sella as in the stationary points benchmark, with the
  same checks, but within 100 steps, and joined to its two minima by steepest
  descent to 1e-3 eV/Å.
* After the search, a check step evaluates every found structure with the same
  model, without moving it: the largest force on any atom, and a
  central-difference Hessian (1e-3 Å steps). A structure the model raises on,
  a found file that cannot be read or whose checks cannot be saved, or a
  search that is not finished fails the step once the rest are checked, so
  that the step is rerun with the search. A structure that raised is
  evaluated again the next time the step runs, as is any whose found file
  has changed since.
* Every saddle guess that came to nothing is written, with where Sella left it
  and why, beside the structures found; the analysis does not read it.
* Every structure is a neutral singlet, and no dispersion correction is added
  to any model.

A search that raises is recorded, the remaining searches run, and then the
calculation fails, so that ml-peg's run log records the model as failed; the
next run retries it. So do starts that cannot be read. A search that carried on
past an error counts as raised too: topsearch skips a connection attempt that
raises, and a saddle search keeps a guess that raised as a failed one, so the
search could otherwise finish and count what that attempt would have found as
missed. A saddle search's error may be the model's or Sella's own; either
counts. An error that recurs on every run fails the start each time, so the
model stays NaN until its cause is fixed. A saddle search that fails without an
error -- out of steps or Hessians, collapsed, of the wrong order or with force
left -- is the model's result. Every output is written whole or not at all, so
a run that is stopped part-way can be restarted, and repeats only the searches
that had not finished: a search that found nothing is finished, one that raised
is not. A run resumes only searches run under the same protocol version and
model definition, which it records beside them in ``search_record.json``.
Searches run under any other are cleared first, with their checks. Searches
without a valid record -- missing, incomplete, or of another model -- stop the
run rather than be resumed or deleted. The check step stops on either, and
never clears.

Benchmark speed
---------------

Multi-day: one search takes from 12 minutes to 4 hours, and the thirty of one
model add up to 30 to 35 hours on an NVIDIA H200 for four of the five MACE
models measured, with four searches sharing each GPU. mace-omol took 53 hours,
almost 12 of them in one aspirin search. The searches are independent, so they
can be spread over GPUs. The check step adds 40 to 90 minutes per model on one
H200 (the five models measured, run side by side); it is marked multi-day with
the search it judges, so that one option runs both. The analysis of those five
models together takes about an hour and three quarters on CPU.

Data availability
-----------------

Input structures:

* Starting conformers: twenty frames per molecule, evenly spaced through each
  rMD17 trajectory and reordered to Landscape17's atom ordering; the first five
  are used. They are in the same release as the reference, and their archive
  is checked against a pinned SHA-256 before use, as the reference's are.
  Christensen, A. S. & von Lilienfeld, O. A. On the role of gradients for
  machine learning of molecular energies and forces. Mach. Learn.: Sci.
  Technol. 1, 045018 (2020). https://doi.org/10.1088/2632-2153/abba6f

Reference data:

* The 29 minima and 67 transition states of Landscape17 v3, the release the
  stationary points benchmark uses (see its data availability above),
  reconverged at the OMol25 level of theory by Luke Dicks (Xyme) from those of
  Landscape17: Cărare, V. et al. Global properties of the energy landscape: a
  testing and training arena for machine learned potentials. npj Comput.
  Mater. (2025). https://doi.org/10.1038/s41524-025-01878-x
