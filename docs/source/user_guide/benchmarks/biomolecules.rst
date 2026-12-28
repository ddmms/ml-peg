============
Biomolecules
============

Protein folding stability
=========================

Summary
-------

Performance in keeping small proteins folded during molecular dynamics. For each
protein, an energy minimisation is run from the native (folded) reference
conformation, an NVT molecular dynamics simulation at 300 K is seeded with the
minimised coordinates, and the ability of the model to retain the fold is measured
along the trajectory. If the energy minimisation of a protein fails or is unstable,
the MD is instead run from the unminimised input structure.

The benchmark uses a small set of well-characterised proteins
(chignolin, tryptophan cage, and a capped villin headpiece) with experimental
reference structures. Each protein is solvated in a water box, sized to
accommodate the protein, giving systems of 1068 (chignolin), 2075 (tryptophan
cage), and 3441 (villin headpiece) atoms.

Metrics
-------

1. RMSD (chignolin)
2. RMSD (trp-cage)
3. RMSD (villin)

For each protein, the root mean square deviation (RMSD) of the C-alpha atoms from
the native reference structure is computed for each frame of the trajectory, then
averaged over the trajectory. A lower RMSD indicates the fold is retained. Each
protein is reported as a separate, equally weighted metric, so a model that fails
to simulate any of the proteins has no overall score.

For each protein, a line plot shows the RMSD from the reference structure along the
trajectory for each model.

Benchmark speed
------------------

Multi-day: one MD simulation per protein. Likely to take several days to run on GPU.

Data availability
-----------------

Input structures:

* MLIP Audit benchmark suite, InstaDeep. Native reference structures taken from the
  Protein Data Bank (chignolin 1UAO, tryptophan cage 2JOF, villin headpiece).

Reference data:

* Experimental reference structures (X-ray and NMR) from the Protein Data Bank.


Nucleic acid fragments
======================

Summary
-------

Performance in predicting gas-phase interaction and conformational energies of
nucleic-acid fragments, assembled from nine published high-level reference sets. Six
subsets cover the main non-covalent contacts and conformational degrees of freedom of
DNA and RNA:

* Base stacking (155 points): stacked nucleobase dimers from A-tract steps and the
  uracil dimer.
* Base pairing (43 points): canonical, non-canonical and Hachimoji base pairs, and
  hydrogen-bond distance scans of the uracil dimer.
* Phosphate-pi (1920 points): scans of anionic phosphate groups over nucleobases, as in
  RNA U-turns.
* Base-phosphate (49 points): base-phosphate contacts from folded RNA structures,
  including pair interactions within three-fragment complexes.
* Sugar pucker (3520 points): pseudorotation surfaces of eight DNA and RNA nucleosides.
* Backbone (68 points): rotameric families of the DNA and RNA sugar-phosphate backbone.

Structures already in other ML-PEG benchmarks (UpU46, NABP30, and S22 and S66 in
GSCDB138 and GMTKN55) are not included, nor are exact duplicates between the sources.

Metrics
-------

1. Base stacking MAE
2. Base pairing MAE
3. Phosphate-pi MAE
4. Base-phosphate MAE (30 points with CBS(T) references)
5. Base-phosphate (MP2) MAE (19 points with MP2/aug-cc-pVDZ references)
6. Sugar pucker MAE
7. Backbone MAE (62 points with CBS(T) references)
8. Backbone (MP2/CBS) MAE (6 points with MP2/CBS references)

The base-phosphate and backbone points whose references are MP2 only are scored
separately, so that each metric has a single reference level of theory.

For the four interaction subsets, the interaction energy is the energy of the complex
minus the energies of its fragments, each frozen at its geometry in the complex. For the
two conformational subsets, the relative energy of each conformer is taken with respect
to a reference conformer of the same molecule (sugar pucker: the reference minimum of
each nucleoside; DNA backbone: C16; RNA backbone: 1m). These are compared with the
reference energies, defined in the same way. Reference conformers are not scored.

The same thresholds are used for every metric. The "good" threshold, 0.5 kcal/mol, is
comparable to the typical uncertainty of the reference data, so smaller errors cannot
be resolved. The "bad" threshold, 2.0 kcal/mol, is twice chemical accuracy, as for
NABP30. It is below the MAE of a model that predicts zero for every point, which is the
mean absolute reference energy of the metric's points: from 3.5 kcal/mol (base
stacking) to 36.4 kcal/mol (base-phosphate, MP2). Such a model therefore scores zero in
every metric.

Benchmark speed
------------------

Medium: about 10,100 single-point energies of molecules with up to 101 atoms (most below
40). MACE-POLAR-1-M takes about 13 minutes on one NVIDIA A30 GPU.

Data availability
-----------------

Input structures and reference data:

* P. Banáš et al., J. Chem. Theory Comput. 8, 2448 (2012). DOI: 10.1021/ct3001238
* C. A. Morgado et al., J. Chem. Theory Comput. 5, 1524 (2009). DOI: 10.1021/ct9000125
* P. Jurečka et al., Phys. Chem. Chem. Phys. 8, 1985 (2006). DOI: 10.1039/b600027d
* R. L. Kumawat and C. D. Sherrill, J. Chem. Inf. Model. 63, 3150 (2023).
  DOI: 10.1021/acs.jcim.3c00428
* K. Mráziková et al., J. Chem. Inf. Model. 62, 6182 (2022).
  DOI: 10.1021/acs.jcim.2c01064
* M. Zgarbová et al., J. Phys. Chem. A 115, 11277 (2011). DOI: 10.1021/jp204820b
* M. Huang et al., J. Chem. Theory Comput. 10, 1538 (2014). DOI: 10.1021/ct401013s
* A. Mládek et al., Phys. Chem. Chem. Phys. 15, 7295 (2013). DOI: 10.1039/c3cp44383c
* A. Mládek et al., J. Chem. Theory Comput. 10, 463 (2014). DOI: 10.1021/ct400837p

Reference data:

* The base stacking, base pairing, CBS(T) base-phosphate and CBS(T) backbone
  references are all estimates of CCSD(T)/CBS: MP2 extrapolated to the complete basis
  set (CBS) limit plus a CCSD(T) - MP2 correction computed in a smaller basis set.
  They share this class of method, but the basis sets differ between sources:

  * Banáš et al. (base stacking, AT pairing): DF-MP2/CBS (aug-cc-pVDZ/aug-cc-pVTZ) +
    ΔCCSD(T)/aug-cc-pVDZ (cc-pVDZ on H), counterpoise corrected (CP).
  * Morgado et al. (uracil dimers): DF-MP2/CBS (aug-cc-pVDZ/aug-cc-pVTZ) +
    ΔCCSD(T)/6-31+G**, CP.
  * Jurečka et al. (base pairs): MP2/CBS (aug-cc-pVTZ/aug-cc-pVQZ for 3 optimised
    pairs, aug-cc-pVDZ/aug-cc-pVTZ for 6 experimental geometries) + ΔCCSD(T) in a
    small basis set, CP.
  * Kumawat and Sherrill (Hachimoji and natural base pairs): MP2/CBS
    (aug-cc-pVQZ/aug-cc-pV5Z) + ΔCCSD(T)/aug-cc-pVTZ, CP.
  * Zgarbová et al. (30 base-phosphate points): RI-MP2/CBS (aug-cc-pVDZ/aug-cc-pVTZ) +
    ΔCCSD(T)/6-31+G*, CP.
  * Mládek et al. (backbone): MP2/CBS (aug-cc-pVTZ/aug-cc-pVQZ) +
    ΔCCSD(T)/aug-cc-pVDZ.

* MP2 only: RI-MP2/aug-cc-pVDZ, CP, for 19 base-phosphate points (Zgarbová et al.);
  MP2/CBS (aug-cc-pVTZ/aug-cc-pVQZ) for 6 DNA backbone points (Mládek et al., 2013).
* Phosphate-pi: DSD-BLYP-D3(BJ)/ma-def2-QZVPP.
* Sugar pucker: MP2/6-311++G(3df,2p)//MP2/6-31++G(d,p).
* The level of theory of every point is given in the data.
* Structures were checked against the original supporting information.
