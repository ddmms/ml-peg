=============
Bulk Crystals
=============

Lattice constants
=================

Summary
-------

Performance in evaluating lattice constants for 23 solids, including pure elements,
binary compounds, and semiconductors.


Metrics
-------

1. MAE (Experimental)

Mean lattice constant error compared to experimental data

For each formula, a bulk crystal is built using the experimental lattice constants and
lattice type for the initial structure. This structure is optimised for each model
using the LBFGS optimiser, with the FrechetCellFilter applied to allow optimisation of
the cell, until the largest absolute Cartesian component of any interatomic force is
less than 0.03 eV/Å. The lattice constants of this optimised structure are then
compared to experimental values.


2. MAE (PBE)

Mean lattice constant error compared to PBE data

Same as (1), but optimised lattice constants are compared to reference PBE data.


Benchmark speed
------------------

Fast: tests are likely to take less than a minute to run on CPU.


Data availability
-----------------

Input structures:

* Built from experimental lattice constants in
  ``lattice_constants_ref_exp.json`` inside the S3 archive
  ``inputs/bulk_crystal/lattice_constants/lattice_constants.zip``.
  The same archive contains the MACE-MP PBE reference values in
  ``lattice_constants_ref.json`` and crystal types in
  ``lattice_constants_ref_types.json``.

Reference data:

* Experimental data are the same as the input data, using the following sources:

  * Ag, Pd, Rh, Li, Na, K, Rb, Ca, Sr, Ba, Al and Cu: the publications below.
    Values are rounded to three decimal places in Å.

    .. list-table:: Elemental lattice-constant references
       :header-rows: 1
       :widths: 10 15 20 55

       * - Element
         - a (Å)
         - Temperature (K)
         - Source
       * - Ag
         - 4.086
         - 293
         - `Suh, Ohta and Waseda (1988) <https://doi.org/10.1007/BF01174717>`_
       * - Pd
         - 3.8898
         - Not recorded
         - Wyckoff (1963)
       * - Rh
         - 3.8031
         - Not recorded
         - Wyckoff (1963)
       * - Li
         - 3.5093
         - 293
         - Wyckoff (1963)
       * - Na
         - 4.2906
         - 293
         - Wyckoff (1963)
       * - K
         - 5.328
         - Not recorded
         - `Liu (1986) <https://doi.org/10.1016/0022-3697(86)90073-9>`_, 0 GPa
       * - Rb
         - 5.699
         - 293.15
         - `Arblaster (2018), Table 37a, p. 298
           <https://my.asminternational.org/asm-store?store-path=/products/05244G>`_
       * - Ca
         - 5.5884
         - 299.15
         - `Bernstein and Smith (1959) <https://doi.org/10.1107/S0365110X59001268>`_
       * - Sr
         - 6.0847
         - Not recorded
         - Wyckoff (1963)
       * - Ba
         - 5.025
         - 300
         - Wyckoff (1963)
       * - Al
         - 4.04961
         - 298.15
         - `Straumanis (1949) <https://doi.org/10.1063/1.1698520>`_
       * - Cu
         - 3.6150
         - Not recorded
         - `Otte (1961) <https://doi.org/10.1063/1.1728392>`_

    Ag, Pd, Rh, Ca, Sr, Al and Cu use fcc cells. Li, Na, K, Rb and Ba use
    bcc cells. Wyckoff refers to *Crystal Structures*, volume 1, second edition
    (Interscience Publishers, 1963). Except for Rb, values and available measurement
    conditions were cross-checked against COD records. Missing conditions are not
    assumed to imply ambient conditions. Rb uses Arblaster's recommended value
    of 5.699 ± 0.002 Å at 20 °C.
    The Al value includes the kX-to-Å conversion documented in
    `COD entry 9012002 <https://www.crystallography.net/cod/9012002.cif>`_.
  * Cs: `Weir, Piermarini and Block (1971)
    <https://doi.org/10.1063/1.1675251>`_, ambient bcc Cs, 6.141 Å.
    This value is also tabulated in the
    `NIST-hosted review, Table 3, reference 413
    <https://srd.nist.gov/jpcrdreprint/1.3253148.pdf>`_.
  * C (diamond), Si and Ge: `Hom, Kiszenik and Post (1975)
    <https://doi.org/10.1107/S0021889875010965>`_. Their measured lattice
    constants round to the values used here.
  * GaAs: `Ioffe Institute NSM Archive
    <https://www.ioffe.ru/SVA/NSM/Semicond/GaAs/basic.html>`_, 300 K.
  * LiF, LiCl, NaF and NaCl: `Joung and Cheatham (2008), Table 3
    <https://doi.org/10.1021/jp8001614>`_, room-temperature lattice constants.
  * MgO: the experimental column of `Oganov, Gillan and Price (2003), Table I
    <https://doi.org/10.1063/1.1570394>`_, 300 K and zero pressure.
  * 2H-SiC: `Li et al. (2014), Table 1
    <https://doi.org/10.1088/2053-1591/1/4/045023>`_, which reproduces ICSD
    entry 41487.

  LiF, LiCl, NaF and NaCl use 4.027, 5.140, 4.634 and 5.640 Å, respectively.
  For 2H-SiC, ``a = 3.076 Å`` and ``c = 5.048 Å``.

* Benchmark and DFT data

  * Batatia, I., Benner, P., Chiang, Y., Elena, A.M., Kovács, D.P., Riebesell, J.,
    Advincula, X.R., Asta, M., Avaylon, M., Baldwin, W.J. and Berger, F., 2025. A
    foundation model for atomistic materials chemistry. The Journal of Chemical
    Physics, 163(18).
  * PBE-D3(BJ)


Elasticity
==========

Summary
-------

Bulk and shear moduli calculated for 12122 bulk crystals from the materials project.


Metrics
-------

(1) Bulk modulus MAE

Mean absolute error (MAE) between predicted and reference bulk modulus (B) values.

MatCalc's ElasticityCalc is used to deform the structures with normal (diagonal) strain
magnitudes of ±0.01 and ±0.005 for ϵ11, ϵ22, ϵ33, and off-diagonal strain magnitudes of
±0.06 and ±0.03 for ϵ23, ϵ13, ϵ12. The Voigt-Reuss-Hill (VRH) average is used to obtain
the bulk and shear moduli from the stress tensor. Both the initial and deformed
structures are relaxed with MatCalc's default ElasticityCalc settings. For more information, see
`MatCalc's ElasticityCalc documentation
<https://github.com/materialsvirtuallab/matcalc/blob/main/src/matcalc/_elasticity.py>`_.

Analysis excludes materials with:
    * B ≤ 0, B > 500 and G ≥ 0, G > 500 structures.
    * H2, N2, O2, F2, Cl2, He, Xe, Ne, Kr, Ar
    * Materials with density < 0.5 (less dense than Li, the lowest density solid element)

(2) Shear modulus MAE

Mean absolute error (MAE) between predicted and reference shear modulus (G) values

Calculated alongside (1), with the same exclusion criteria used in analysis.

(3) Elastic tensor MAE

Element-wise mean absolute error of the 6x6 Voigt-form elasticity tensor.

Symmetry-independent elastic constants are extracted based on crystal system:
triclinic, monoclinic, orthorhombic, tetragonal, trigonal, hexagonal, or cubic.
Symmetry checks are applied to components on the diagonal with a relative tolerance of 10%. If checks fail, a triclinic symmetry is assumed. Tensor components which are zero in both the reference and comparison tensors are excluded.

Benchmark speed
------------------

Very slow: around 20 hours per model on an A100 GPU.

Data availability
-----------------

Input structures:

* 1. De Jong, M. et al. Charting the complete elastic properties of
  inorganic crystalline compounds. Sci Data 2, 150009 (2015).
* Dataset release: mp-pbe-elasticity-2025.3.json.gz from the Materials Project database.

Reference data:

* Same as input data
* PBE


Phonons: Diamond
================

Summary
-------

Performance in predicting the phonon dispersion and thermal properties of bulk
diamond (Carbon).

The benchmark evaluates (1) phonon frequency accuracy along a fixed high-symmetry
path in the Brillouin zone, and (2) the Grüneisen parameter, Debye temperature, and
Slack-formula lattice thermal conductivity — all compared against RSCAN DFT references.
The total phonon density of states (DOS) is additionally computed and displayed
alongside the dispersion in the app for qualitative comparison.
The thermal metrics probe two physically independent aspects of the force constants:
anharmonicity (Grüneisen parameter) and absolute stiffness (Debye temperature).


Metrics
-------

1. Band MAE

Mean absolute error (MAE) between predicted and reference phonon frequencies.
It is evaluated over all q-points and all phonon branches.


2. Δγ

Absolute error in the mean Grüneisen parameter relative to the DFT reference.
The mean Grüneisen parameter is computed on a 20×20×20 q-mesh by finite differences
between force constants at volumes V\ :sub:`0` ± 1% (see the Method section below).

3. Δθ\ :sub:`D` (K)

Absolute error in the Debye temperature relative to the DFT reference. The Debye
temperature is estimated from the maximum phonon frequency on a 20×20×20 mesh:
θ\ :sub:`D` = ℏω\ :sub:`max` / k\ :sub:`B`.

4. Δκ\ :sub:`L` (W/m·K)

Absolute error in the Slack-formula lattice thermal conductivity at 300 K relative
to the DFT reference. Both prediction and reference use the identical Slack formula,
so this metric isolates MLIP error in the force constants rather than Slack
approximation error.

**Score thresholds**

The ``bad`` thresholds in ``metrics.yml`` are set as follows. The band MAE bar
(1 THz) corresponds to 2.5% of diamond's 40 THz spectrum — a deliberately strict
choice, so that only quantitatively accurate force constants score. Δγ = 0.2
corresponds to a 20% error in the predicted thermal expansion
(α ∝ γ) and to the spread among experimental determinations of diamond's Grüneisen
parameter. Δθ\ :sub:`D` = 90 K corresponds to a ~1.9 THz error in the highest phonon
frequency (θ\ :sub:`D` = ħω\ :sub:`max`/k\ :sub:`B` ≈ 48 K per THz), consistent with
the band-structure threshold. Δκ\ :sub:`L` = 400 W/m/K (≈50% of the reference κ)
approximately equals the κ error obtained by propagating the Δγ and Δθ\ :sub:`D`
bars through the Slack formula (κ ∝ θ\ :sub:`D`\ ³/γ²), keeping the three thermal
thresholds mutually consistent.


Method
------

All MLIP calculations (band structure and thermal) use the **512-atom conventional
supercell** (cubic 8-atom cell × 4×4×4). All DFT references (band structure and
thermal) use the **128-atom primitive supercell** (CASTEP/RSCAN), which is sufficient
for DFT due to the rapid decay of diamond's interatomic force constants.

**Relaxation**

Before computing force constants, atomic positions are relaxed for each model using
the FIRE optimiser with symmetry fixed (``fmax=0.005``, up to 1000 steps).
The cell is kept fixed at the reference geometry so
that band paths remain directly comparable to the DFT reference.

**Phonon band structure**

Force constants are computed from phonopy-generated ±0.01 Å displacements, equivalent
to the displacement dataset used for the DFT reference. MLIP forces are evaluated for
each displaced supercell and used to produce second-order force constants via phonopy,
which are then symmetrised. The force constants are Fourier-interpolated to the
reference q-point path, and phonon frequencies are compared mode-by-mode after sorting
to avoid branch-labelling ambiguities.

**Phonon density of states**

The total DOS is computed from the same equilibrium force constants on a 20×20×20
q-mesh via phonopy (``run_mesh`` + ``run_total_dos``), as in the general and Ti64
phonon benchmarks, and rendered next to the band structure in the interactive
dispersion plot. No DOS-based metric is scored.

**Grüneisen parameter**

The mode Grüneisen parameter describes how phonon frequencies shift with volume:

.. math::

   \gamma_i(\mathbf{q}) = -\frac{V}{\omega_i(\mathbf{q})}
   \frac{\partial \omega_i(\mathbf{q})}{\partial V}

It is computed from three sets of second-order force constants:

1. Equilibrium volume :math:`V_0` — force constants at the relaxed volume.
2. Expanded volume :math:`V_0(1 + \delta)` — force constants at +1% volumetric strain.
3. Compressed volume :math:`V_0(1 - \delta)` — force constants at −1% volumetric strain.

The volumetric strain is applied as a uniform scaling of the unit cell
(:math:`\delta = 0.01` by default). Atomic positions are scaled affinely with the cell,
no re-relaxation is performed at the strained volumes. Mode Grüneisen parameters are
evaluated on a 20×20×20 sampling mesh via phonopy's ``PhonopyGruneisen`` interface. The
reported scalar :math:`\bar{\gamma}` is the q-point- and mode-weighted mean over all
positive-frequency modes.

**Debye temperature**

The Debye temperature is estimated from the maximum phonon frequency on the sampling
mesh:

.. math::

   \theta_D = \frac{\hbar \omega_{\max}}{k_B}

where :math:`\omega_{\max} = 2\pi f_{\max}` and :math:`f_{\max}` is the largest
frequency (THz) found on the 20×20×20 mesh.

**Lattice thermal conductivity**

The lattice thermal conductivity is estimated using the Slack formula (Slack, 1973):

.. math::

   \kappa_L = A \frac{\bar{M} \, \theta_D^3 \, \delta_a}
                     {\bar{\gamma}^2 \, n^{2/3} \, T}

where :math:`A = 2.43 \times 10^{-6}`, :math:`\bar{M}` is the mean atomic mass (amu),
:math:`\delta_a = (V_\text{prim}/n)^{1/3}` is the cube root of the volume per atom (Å),
:math:`\bar{\gamma}` is the mean Grüneisen parameter, :math:`n` is the number of atoms
in the primitive cell, and :math:`T` is temperature (K). The result is in W/(m·K).

The Slack formula is a semi-empirical approximation that captures the dominant anharmonic
scattering channel. It does not include phonon–phonon scattering from third-order force
constants and should be treated as an order-of-magnitude estimate.


Benchmark speed
------------------

Fast: band-structure and thermal-property calculations together typically take
several minutes to tens of minutes per model on CPU. Both steps use the same 512-atom
conventional supercell and share the equilibrium force constants; the thermal step
adds force-constant evaluations at V\ :sub:`0` + δ and V\ :sub:`0` − δ, so total wall
time is roughly three times the band-structure-only run. Calculations were run as a
single process on CPU on an x86_64 machine (11th Gen Intel(R) Core(TM) i5-1145G7;
4 cores / 8 threads). No explicit parallel execution (MPI or multiprocessing) was used
in the benchmark driver.




Data availability
-----------------

* ``diamond.xyz``: conventional cubic cell (8 atoms, a = 3.56 Å), the
  CASTEP/RSCAN-relaxed geometry used for the DFT reference calculations; each MLIP
  re-relaxes atomic positions (fixed cell and symmetry) and computes force constants
  on a 4×4×4 (512-atom) supercell.

* DFT phonon band structure for bulk diamond along a fixed high-symmetry path,
  computed with CASTEP using the RSCAN functional, pre-converted to the shared phonon
  benchmark format, along with the q-path metadata used for the MLIP band structures.

* DFT total phonon DOS (``diamond_dos.npz``), computed from the same DFT force
  constants on a 20×20×20 q-mesh in the shared phonon benchmark format (phonopy
  ``get_total_dos_dict()``: frequency points in THz and total DOS).

* DFT Grüneisen parameter and lattice thermal conductivity computed using the same
  Grüneisen + Slack pipeline as the MLIP predictions, with CASTEP/RSCAN force constants
  at V\ :sub:`0`, V\ :sub:`0` + 1%, and V\ :sub:`0` − 1% on a 128-atom primitive
  supercell.

Thermal conductivity method:

* Slack, G.A. (1973). Nonmetallic crystals with high thermal conductivity.
  *Journal of Physics and Chemistry of Solids*, 34(2), 321–335.
  https://doi.org/10.1016/0022-3697(73)90092-9

The reference data is independent of public DFT databases, though diamond chemistry
should be in-domain for models trained on bulk-materials datasets such as OMat24.


Phonons: Ti64
=============

Summary
-------

Performance in predicting phonon dispersions, vibrational densities of states (DOS),
and thermodynamic Helmholtz free energies for a suite of 10 Ti–Al–V alloy phases.

Each case is evaluated by comparing ML-predicted phonon frequencies to CASTEP reference
phonon frequencies along a fixed high-symmetry q-path. For a subset of cases,
Helmholtz free-energy errors per atom are additionally reported.


Metrics
-------

1. ω_avg MAE

   Mean absolute error (MAE) in the average phonon frequency ω_avg over the 10 Ti64 cases.

   For each case, ω_avg is computed as the arithmetic mean of all phonon frequencies after
   interpolating the reference dispersion onto the ML band-path grid. The per-case absolute
   error is then averaged across cases. Frequencies are averaged as stored; if imaginary modes
   are present as negative values, they contribute directly.

2. ω_max MAE

   Mean absolute error in the maximum phonon frequency ω_max over the 10 Ti64 cases.

   For each case, ω_max is the largest frequency after interpolating the reference
   dispersion onto the ML band-path grid. The per-case absolute error is then
   averaged across cases.

3. ΔF (0 K) mean

   Mean absolute error in Helmholtz free energy at 0 K, reported as eV/atom, over the
   subset of cases where thermodynamic outputs are available.

   For applicable cases, a reference Helmholtz free energy is provided, computed in the
   harmonic approximation from CASTEP q-point phonon frequencies and weights (zero-point
   plus thermal contributions) on a temperature grid spanning 0–2000 K in 10 K steps, and
   interpolated to the ML temperatures. The ML free energy is computed with phonopy on the
   same temperature grid. The absolute difference between ML and reference free energy at
   0 K is divided by the number of atoms and averaged across thermodynamics-enabled cases.
   Weights are taken directly from CASTEP; no explicit renormalisation is applied.

4. ΔF (2000 K) mean

   Mean absolute error in Helmholtz free energy at 2000 K, reported as eV/atom, over the
   subset of cases where thermodynamic outputs are available.

   Computed as in (3), but using the final temperature point (2000 K).

**Score thresholds**

The ``bad`` thresholds in ``metrics.yml`` are set as follows. The ω_avg and ω_max
MAE bars (1 THz, 10% of the spectrum) bound systematic softening or stiffening
of the lattice and errors at the top of the phonon spectrum. The Helmholtz free-energy
bars (7 meV/atom at 0 K, ≈20% of the ~35 meV/atom zero-point energy; 30 meV/atom at
2000 K) are set so that errors beyond them are comparable to the phase free-energy
differences (tens of meV/atom) that such calculations are used to resolve.


Benchmark speed
------------------

Fast: dispersion, DOS and thermodynamic calculations typically take minutes per model on CPU.
Thermodynamic calculations are enabled for a 7/10 subset of cases.
Ti64 calculations were run as a single process on CPU on an
x86_64 machine (11th Gen Intel(R) Core(TM) i5-1145G7; 4 cores / 8 threads). No explicit
parallel execution (MPI or multiprocessing) was used in the benchmark driver.



Data availability
-----------------

Full details on the data and benchmark:

* Allen, C. S. & Bartók, A. P. Multi-phase dataset for Ti and Ti-6Al-4V.
       Preprint at https://arxiv.org/abs/2501.06116 (2025).

* Radova, M., Stark, W. G., Allen, C. S., Maurer, R.J. & Bartók, A. P.
       Fine-tuning foundation models of materials interatomic potentials
       with frozen transfer learning.
       npj Comput Mater 11, 237 (2025).
       https://doi.org/10.1038/s41524-025-01727-x

* Per-case structures, phonon dispersions, DOS, and (subset) harmonic Helmholtz free
  energies for 10 Ti–Al–V alloy cases, pre-converted from CASTEP (PBE) outputs to the
  shared phonon benchmark formats.

Ti, Ti–Al, Ti–V and Ti–Al–V compounds exist in Alexandria, so metallic Ti-alloy
environments are in-domain for models trained on datasets derived from it, such as
OMat24. However, the 8-atom hcp/bcc/hex supercells with particular Al/V substitution
patterns studied here come from the Allen & Bartók dataset and do not appear in these
training sets.
Energy-volume curves for metals
===============================

Summary
-------

Energy-volume (equation of state) curves and phase stability for metals (W, Nb, Mo, Ta, Ti, Zr, Cr, Fe), benchmarked against PBE reference data.

Metrics
-------

1. Δ metric is adapted from `Lejaeghere, K., et. al. Reproducibility in density functional theory
   calculations of solids. (2016). Science, 351(6280), aad3000.
   <https://doi.org/10.1126/science.aad3000>`_. It measures difference between predicted and reference energy-volume curves and is calculated as the square root of the integrated squared energy difference between the predicted and reference curves. It is normalized by the volume range and provides a single number in meV/atom. Here we use it to extimate how good the model reproduce the reference PBE energy-volume curve for the ground state structure of each metal. Note that the volume range is larger than in the original paper, so the Δ metric values are not directly comparable to those reported in the original paper.

   .. math::

      \Delta = \sqrt{\frac{\int_{V_i}^{V_f} \left[ E_\text{model}(V) - E_\text{ref}(V) \right]^2 \mathrm{d}V}{V_f - V_i}}

   where :math:`E(V)` is the Birch-Murnaghan energy-volume curve and the integral runs over
   a fixed volume range :math:`[V_i, V_f]` around the reference equilibrium volume.
   The result is in meV/atom.

2. Phase energy MAE

   Mean absolute error of the phase energy differences (relative to the ground-state
   phase) evaluated on a uniform volume grid from BM-fitted curves:

   .. math::

      \text{Phase energy MAE} = \frac{1}{N_\phi N_V}
      \sum_{\phi,\, j}
      \left| \Delta E_\text{model}^{\phi}(V_j) - \Delta E_\text{ref}^{\phi}(V_j) \right|

   where :math:`\Delta E^\phi(V) = E^\phi(V) - E^{\phi_0}(V)` is the energy of phase
   :math:`\phi` relative to the ground-state phase :math:`\phi_0`.

   Result in meV/atom. It measures how well the model reproduces the relative energies of different phases across the volume range.

3. Phase stability

   Percentage of volume grid points at which the model correctly identifies all non-ground-state phases as higher in energy than the ground-state phase. A value of 100 % means the model preserves the correct phase ordering at every
   volume point. This metric is practically important: it indicates whether a model predicts spurious phase transitions under extreme conditions, such as the high tensile stresses at a crack tip.

Benchmark speed
------------------

Fast. Every EOS curve requires 50 calls on unit cells.

Data availability
-----------------

Input structures:

The perfect bulk crystal cells are created automatically from parsed names from the reference data.

Reference data (PBE):

* W, Nb, Mo, Ta `Čák, M., Hammerschmidt, T., Rogal, J., Vitek, V., & Drautz, R. (2014). Analytic bond-order potentials for the bcc refractory metals Nb, Ta, Mo and W. Journal of Physics Condensed Matter, 26(19), 195501. <https://doi.org/10.1088/0953-8984/26/19/195501>`_
* Ti and Zr: `Nitol, M. S., Dickel, D. E., & Barrett, C. D. (2022). Machine learning models for predictive materials science from fundamental physics: An application to titanium and zirconium. Acta Materialia, 224, 117347. <https://doi.org/10.1016/j.actamat.2021.117347>`_
* non-magnetic Cr: `Soulairol, R., Fu, C. C., & Barreteau, C. (2010). Structure and magnetism of bulk Fe and Cr: From plane waves to LCAO methods. Journal of Physics Condensed Matter, 22(29), 295502. <https://doi.org/10.1088/0953-8984/22/29/295502>`_
* ferromagnetic Ni: `He, X., Kong, L. T., & Liu, B. X. (2005). Calculation of ferromagnetic states in metastable bcc and hcp Ni by projector-augmented wave method. Journal of Applied Physics, 97(10). <https://doi.org/10.1063/1.1903104>`_
* ferromagnetic Fe: `Dézerald, L., Marinica, M. C., Ventelon, L., Rodney, D., & Willaime, F. (2014). Stability of self-interstitial clusters with C15 Laves phase structure in iron. Journal of Nuclear Materials, 449(1–3), 219–224. <https://doi.org/10.1016/j.jnucmat.2014.02.012>`_ and `Wang, K., Shang, S. L., Wang, Y., Liu, Z. K., & Liu, F. (2018). Martensitic transition in Fe via Bain path at finite temperatures: A comprehensive first-principles study. Acta Materialia, 147, 261–276. <https://doi.org/10.1016/j.actamat.2018.01.013>`_


Equation of state (ACWF)
========================

Summary
-------

Energy-volume curves of the 960 crystals of the ACWF verification set: four unaries
(BCC, FCC, SC and diamond) and six oxides (XO, XO2, XO3, X2O, X2O3 and X2O5) for each
element from H to Cm (Z = 1-96). The curves are compared with the all-electron PBE
reference data published with the ACWF verification study, using its measures.

For each structure, the model energy is computed at seven volumes, 0.94, 0.96, ...,
1.06 times the central volume, scaling the cell isotropically. These are single-point
calculations on the structures of the ACWF set, as for the DFT codes in the ACWF study:
neither the central volume nor the atomic positions are relaxed with the model. A
third-order Birch-Murnaghan equation of state is fitted to these points as in the
reference data, giving the equilibrium volume :math:`V_0`, the bulk modulus
:math:`B_0` and its pressure derivative :math:`B_1`.

Metrics
-------

Following Bosoni *et al.*, the ε, ν and Δ measures are computed with the
equations of the published ACWF implementation. Each metric is the median over all
structures. Structures for which a calculation failed or the fitted curve has no
minimum count as infinitely bad, and also towards the unphysical E(V) metric.

1. ε

   Root-mean-square difference between the model and reference curves, both aligned
   at their minimum, divided by the geometric mean of the standard deviations of the
   two curves. All three are taken over 0.94-1.06 times the average :math:`V_0` of
   the two curves:

   .. math::

      \varepsilon = \sqrt{\frac{\langle (E_\text{model} - E_\text{ref})^2 \rangle}
      {\sqrt{\langle (E_\text{model} - \langle E_\text{model} \rangle)^2 \rangle
      \langle (E_\text{ref} - \langle E_\text{ref} \rangle)^2 \rangle}}}

   ε does not depend on the scale of the bulk modulus, so it can be compared across
   all elements. As in the published implementation, the mean of the model curve is
   used for both variances.

   The colour scale runs from 0.2, the ACWF threshold for good agreement between DFT
   codes, to 1.7, which corresponds to a 5% error in :math:`V_0`. The ACWF study uses
   0.06 for excellent agreement and 1 for outliers. ε saturates near 2 for large
   errors, above the bad threshold, so this does not affect the score.

2. ν

   Weighted relative differences in the Birch-Murnaghan parameters:

   .. math::

      \nu = 100 \sqrt{\left(\frac{V_0^\text{model} - V_0^\text{ref}}{\bar{V}_0}\right)^2
      + \left(\frac{1}{20} \frac{B_0^\text{model} - B_0^\text{ref}}{\bar{B}_0}\right)^2
      + \left(\frac{1}{400} \frac{B_1^\text{model} - B_1^\text{ref}}{\bar{B}_1}\right)^2}

   where :math:`\bar{X}` is the average of the model and reference values. ν is close
   to the percentage error in :math:`V_0`, as the errors in :math:`B_0` and
   :math:`B_1` are weighted down. The good threshold, 0.33, is the ACWF threshold for
   good agreement between DFT codes; the bad threshold, 5, corresponds to a 5% error in
   :math:`V_0`. The ACWF study uses 0.1 for excellent agreement and 1.65 for
   outliers.

3. Unphysical E(V)

   Percentage of structures for which a calculation failed, including elements the
   model does not support, or the fitted curve has no minimum. A minimum outside the
   sampled volumes is not counted, as ν already penalises the error in :math:`V_0`.

4. ε (no +U or magnetic)

   ε excluding structures for which the reference and typical MLIP training data
   differ: elements that are magnetic in spin-polarised PBE (Cr, Mn, Fe, Co, Ni,
   lanthanides and actinides), and oxides of the elements for which Materials Project
   applies +U (Co, Cr, Fe, Mn, Mo, Ni, V and W). The reference is non-spin-polarised
   PBE without +U. Not included in the score.

5. Δ

   Root-mean-square energy difference between the curves, aligned at their minimum,
   over 0.94-1.06 times their average :math:`V_0`, in meV/atom (Lejaeghere *et al.*).
   This is the ACWF definition. The values cannot be compared with the Δ metric of the
   *Energy-volume curves for metals* benchmark, which uses a wider volume range. Not
   included in the score.

6. V0, B0 and B1 errors

   Median absolute relative differences in :math:`V_0`, :math:`B_0` and :math:`B_1`.
   Not included in the score.

Each metric can also be shown on a periodic table, as the median over the ten
structures of each element, printed below its symbol. Clicking an element shows its ten E(V) curves; hovering
over a fitted curve shows the residuals (1 - R²) of the fit.

Clicking a V0, B0 or B1 error shows box plots of the signed relative differences in
:math:`V_0`, :math:`B_0` and :math:`B_1` for all models, as in Figure 1 of Yu *et al.*
The results of FLEUR, WIEN2k and VASP from the ACWF study are shown above the models,
as baselines of the differences between DFT codes. Structures without a fitted minimum
are not shown.

Computational cost
------------------

Fast: 6720 single-point calculations on cells of 1 to 14 atoms. With ``mace-mp-0a``,
the calculations take a few minutes on a laptop CPU (Apple M-series).

Data availability
-----------------

Input structures:

* PBE input structures of the ACWF verification set (``xsfs-*-verification-PBE-v1``),
  from https://github.com/aiidateam/acwf-verification-scripts.

Reference data (PBE):

* All-electron Birch-Murnaghan parameters averaged over WIEN2k and FLEUR, as published
  with Bosoni *et al.*
  (``acwf_paper_plots/code-data/results-*-verification-PBE-v1-AE-average.json``), from
  https://github.com/aiidateam/acwf-verification-scripts.
* Birch-Murnaghan parameters of FLEUR, WIEN2k and VASP, shown as baselines
  (``results-*-verification-PBE-v1-{fleur,wien2k-dk_0.06,vasp}.json`` in the same
  directory).
* E. Bosoni *et al.*, How to verify the precision of density-functional-theory
  implementations via reproducible and universal workflows, Nat. Rev. Phys. 6, 45
  (2024). https://doi.org/10.1038/s42254-023-00655-3
* K. Lejaeghere *et al.*, Reproducibility in density functional theory calculations
  of solids, Science 351, aad3000 (2016). https://doi.org/10.1126/science.aad3000
* H. Yu *et al.*, Systematic assessment of various universal machine-learning
  interatomic potentials, Mater. Genome Eng. Adv. 2, e58 (2024).
  https://doi.org/10.1002/mgea.58


.. _equation-of-state-extreme:

Equation of state (compression and tension)
===========================================

Summary
-------

Equation-of-state pressure-volume evaluation across elemental solids of the ACWF
verification set (BCC, FCC, SC, and diamond phases) extended deep into compression
and tension (:math:`0.70\text{--}1.30\,V_0`, typically sampled at
:math:`0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30\,V_{\text{ref}}`).
Unlike near-equilibrium EOS tests (:math:`0.94\text{--}1.06\,V_0`), this benchmark
probes short-range repulsion and medium-range tensile stability where some
foundation MLIPs exhibit pressure rollover (:math:`\mathrm{d}P/\mathrm{d}V > 0`,
negative pressure under strong compression) or severe high-pressure blowups.

Each model is evaluated via single-point hydrostatic stress predictions without
structural or cell relaxation on its own :math:`0.70\text{--}1.30\,V_0^{\text{MLIP}}`
grid against converged PBE and r²SCAN DFT references across 224 non-lanthanide
elemental solids (excluding lanthanides ``La``--``Lu``, gases, and ``Z > 88``
actinides; GPAW plane-wave mode, :math:`E_{\text{cut}} = 700\text{ eV}` across
the set with :math:`800\text{ eV}` used for ``Al-BCC``, ``Al-FCC``, and
``Si-Diamond``, ``nbands=-10``, :math:`12\times 12\times 12` :math:`\Gamma`-centered
:math:`k`-points, ``FermiDirac(0.05)`` smearing, collinear spin polarization for
``Cr``, ``Mn``, ``Fe``, ``Co``, and ``Ni``, and non-spin-polarized elsewhere; each
entry in ``extreme_eos_reference.json`` records its exact ``ecut_ev``, ``kpts``,
and ``spin_polarized`` metadata).
Each DFT reference curve is rescaled to its own zero-pressure volume
(:math:`V / V_0^{\text{DFT}}`) when an equilibrium crossing is established and compared
strictly over the overlapping compression range (:math:`[0.70, 0.90]\,V_0`) without
out-of-range clamping.

Metrics
-------

1. Compression P MAE (PBE) and Compression P MAE (r2SCAN)

   Median per-solid mean absolute hydrostatic pressure error (GPa) across
   overlapping compressed reference points (:math:`0.70\text{--}0.90\,V_0`)
   relative to DFT PBE (primary weight ``1.0``) and r²SCAN (diagnostic ``weight: 0``)
   references.

2. Unphysical Turning Points

   Percentage of evaluated elemental solids exhibiting non-monotonic compression
   pressure (:math:`\mathrm{d}P/\mathrm{d}V > 0`) below :math:`1.00\,V_0`.

3. Tensile Limit Error (PBE) and Tensile Limit Error (r2SCAN)

   Median absolute error (GPa) in the minimum (most negative) tensile pressure
   across :math:`1.00\text{--}1.30\,V_0` (diagnostic, zero weight).

Score thresholds
----------------

* **Compression P MAE (PBE and r2SCAN)** (``good = 2.0 GPa``, ``bad = 20.0 GPa``):
  ``2.0 GPa`` reflects typical cross-code DFT pressure agreement under strong
  compression (:math:`0.70\text{--}0.90\,V_0`), whereas ``20.0 GPa`` marks large
  qualitative errors in short-range repulsion.
* **Unphysical Turning Points** (``good = 0.0%``, ``bad = 10.0%``):
  ``0.0%`` requires every solid to exhibit monotonically decreasing pressure with
  increasing volume on the compression branch (and flags flat, zero-variation
  curves as failed), while ``10.0%`` indicates widespread mechanical instability or
  pressure rollover across the elemental set.
* **Tensile Limit Error (PBE and r2SCAN)** (``good = 0.5 GPa``, ``bad = 5.0 GPa``):
  ``0.5 GPa`` represents tight accuracy on the ideal hydrostatic tensile limit,
  whereas ``5.0 GPa`` is comparable to or exceeds the full tensile strength of many
  elemental solids.

Benchmark speed
------------------

Fast: evaluating ``mace-matpes-r2scan-0`` takes ~2.3 s per solid (~9 minutes total
across all 224 solids on a single CPU thread, including per-solid equilibrium volume
search plus the 9 saved compression/tension points).

Data availability
-----------------

Input structures:

* PBE input structures of the ACWF unary verification set
  (``xsfs-unaries-verification-PBE-v1``) from
  https://github.com/aiidateam/acwf-verification-scripts.

Reference data:

* Converged PBE and r²SCAN hydrostatic pressures and energies stored in
  ``reference_data/extreme_eos_reference.json`` (GPAW ``PW(700)``, validated
  against ACWF all-electron PBE :math:`V_0`/`B_0` references and 800 eV pilots).
* A. Loew *et al.*, Universal Machine Learning Potentials under Pressure,
  https://arxiv.org/abs/2508.17792 (2025).


High-Pressure Relaxation
========================

Summary
-------

Performance in relaxing bulk crystal structures under high-pressure conditions.
3000 structures from the Alexandria database are relaxed at 7 pressure conditions
(0, 25, 50, 75, 100, 125, 150 GPa) and compared to PBE reference calculations.


Metrics
-------

For each pressure condition (0, 25, 50, 75, 100, 125, 150 GPa):

(1) Volume MAE

Mean absolute error of volume per atom compared to PBE reference.

(2) Energy MAE

Mean absolute error of enthalpy per atom compared to PBE reference. The enthalpy is
calculated as H = E + PV, where E is the potential energy, P is the applied pressure,
and V is the volume.

(3) Convergence

Percentage of structures that successfully converged during relaxation.

Structures are relaxed using janus-core's GeomOpt with the ase `FixSymmetry` constraint
applied to preserve crystallographic symmetry analogously to DFT. Starting from P000 (0 GPa) structures, each structure is relaxed at the target pressure using the FrechetCellFilter with the
specified scalar pressure. Relaxation continues until the maximum force component is
below 0.0002 eV/Å or until 500 steps are reached. If not converged, relaxation is
repeated up from the last structure of the previous relaxation up to 3 times.


Benchmark speed
------------------

Very slow: tests are likely to take 10 hours to a day on GPU, depending on the
number of structures and pressure conditions tested.


Data availability
-----------------

Input structures:

* Alexandria database pressure benchmark dataset
* URL: https://alexandria.icams.rub.de/data/pbe/benchmarks/pressure
* 3000 structures randomly sampled from the full datasets at each pressure

Reference data:

* PBE calculations from the Alexandria database
* Loew et al 2026 J. Phys. Mater. 9 015010 https://iopscience.iop.org/article/10.1088/2515-7639/ae2ba8


Low-Dimensional Relaxation
==========================

Summary
-------

Performance in relaxing low-dimensional (2D and 1D) crystal structures.
Structures from the Alexandria database are relaxed with cell masks to constrain
relaxation to the appropriate dimensions and compared to PBE reference calculations.


Metrics
-------

**2D Structures:**

(1) Area MAE (2D)

Mean absolute error of area per atom compared to PBE reference. The area is
calculated as the magnitude of the cross product of the two in-plane lattice vectors.

(2) Energy MAE (2D)

Mean absolute error of energy per atom compared to PBE reference.

(3) Convergence (2D)

Percentage of 2D structures that successfully converged during relaxation.

**1D Structures:**

(4) Length MAE (1D)

Mean absolute error of chain length per atom compared to PBE reference. The length
is the magnitude of the third lattice vector (the chain direction).

(5) Energy MAE (1D)

Mean absolute error of energy per atom compared to PBE reference.

(6) Convergence (1D)

Percentage of 1D structures that successfully converged during relaxation.

Structures are relaxed using janus-core's GeomOpt with the ase `FixSymmetry` constraint
applied to preserve crystallographic symmetry. Cell relaxation is constrained using
cell masks:

* 2D: Only in-plane cell components (a, b, and γ) are allowed to relax
* 1D: Only the chain direction (c) is allowed to relax

Relaxation continues until the maximum force component is below 0.0002 eV/Å or until
500 steps are reached. If not converged, relaxation is repeated up to 3 times.


Benchmark speed
------------------

Very slow: tests are likely to take 10 hours to a day on GPU, depending on the
number of structures tested.


Data availability
-----------------

Input structures:

* Alexandria database 2D structures: https://alexandria.icams.rub.de/data/pbe_2d
* Alexandria database 1D structures: https://alexandria.icams.rub.de/data/pbe_1d
* 3000 structures randomly sampled from each dataset

Reference data:

* PBE calculations from the Alexandria database


Iron Properties
===============

Summary
-------

This benchmark evaluates BCC iron properties relevant to plasticity and fracture. It
adapts the validation workflow of `Zhang et al. (2024)
<https://doi.org/10.1016/j.actamat.2024.119788>`_ by scoring complete Bain,
generalised stacking-fault energy (GSFE), and traction-separation curves, and by
grouping related properties. Its score is therefore not directly comparable with the
quality factor in the original paper.

Method and scoring
------------------

The calculations and reported groups are:

* **Bulk response:** lattice parameter (25%), bulk modulus (25%), and
  :math:`C_{11}`, :math:`C_{12}`, and :math:`C_{44}` (one sixth each). The first two
  are obtained from a third-order Birch-Murnaghan fit to 30 energy-volume points.
  Elastic constants use central stress differences at strains of
  :math:`\pm10^{-5}` in a 4x4x4 BCC supercell.
* **Defect and phase energetics:** vacancy formation energy (50%) and the Bain path
  (50%). Vacancy positions are relaxed at fixed cell volume. The Bain path spans
  :math:`0.72 \leq c/a \leq 2.0`, with volume relaxation at fixed :math:`c/a` and an
  exact FCC point at :math:`c/a=\sqrt{2}`. Its score combines curve error (70%) and
  FCC-BCC endpoint error (30%).
* **Slip:** equally weighted :math:`\{110\}\langle111\rangle` and
  :math:`\{112\}\langle111\rangle` GSFE curves. Each oriented cell is displaced in
  0.04 Å increments over one Burgers vector, with relaxation restricted to the fault
  normal and an exact endpoint.
* **Cleavage:** the four (100), (110), (111), and (112) surface energies (50%) and
  unrelaxed (100) and (110) traction-separation curves (25% each). Separation is
  sampled every 0.05 Å to 5 Å; traction is the finite-difference derivative of the
  energy and its reported maximum is restricted to positive values.

A scalar relative error :math:`e` is mapped to
:math:`s=1-\mathrm{clip}(e/e_{\mathrm{bad}},0,1)`. The zero-score cutoffs are 2% for
:math:`a_0`, 50% for :math:`B_0`, 75% for the elastic constants, and 20% for vacancy
and surface energies. Scalar components with missing or non-finite predictions, or
calculation status marked invalid, receive a score of zero (maximum penalty). These
components retain their assigned weights in the group score, so failed components
penalise both the group and overall scores.

GSFE and traction curves compare their model and DFT interpolants over the common
domain. GSFE scores combine relative integrated absolute error (62.5%) and relative
peak-height error (37.5%) through a root-mean-square penalty. Traction scores combine
relative integrated absolute error (50%), relative peak-height error (30%), and
peak-location error (20%) through the same type of penalty. Integrated and
peak-height errors reach their maximum penalty at 30%; the peak-location cutoff for
traction is 0.30 Å. Missing curve coverage is penalised. The Bain curve uses the same
integrated-error cutoff, with a separate 50% cutoff for its FCC endpoint.

Component penalties are combined by weighted root mean square within each group.
The dashboard then uses ML-PEG's standard weighted mean of the four group scores for
the overall score. Selecting a group cell displays its component scores, while the
curve selector shows the model and DFT reference curves.

Benchmark speed
------------------

Medium: tests are likely to take tens of minutes to run on GPU.


Data availability
-----------------

Input structures:

* All structures are generated programmatically using ASE. BCC iron unit cells and
  supercells are constructed from the equilibrium lattice parameter obtained via EOS
  fitting.

Reference data (DFT with the PBE exchange-correlation functional):

* Zhang, L., Csányi, G., van der Giessen, E., & Maresca, F. (2024). "Efficiency,
  Accuracy, and Transferability of Machine Learning Potentials: Application to
  Dislocations and Cracks in Iron." `Acta Materialia 270, 119788
  <https://doi.org/10.1016/j.actamat.2024.119788>`_.
* Dragoni, D., Daff, T. D., Csányi, G., & Marzari, N. (2018). "Achieving DFT accuracy
  with a machine-learning interatomic potential: Thermomechanics and defects in bcc
  ferromagnetic iron." `Physical Review Materials 2, 013808
  <https://doi.org/10.1103/PhysRevMaterials.2.013808>`_.


Thermal conductivity
====================

Summary
-------

Performance in evaluating lattice thermal conductivity for 103 binary compounds in
rocksalt, zincblende, and wurtzite structures.

Metrics
-------

1. κSRE (PBE)

Mean symmetric relative error (SRE) between predicted and PBE reference lattice
thermal conductivity values.

DFT-optimised structures are relaxed with fixed symmetries to 0.0001 eV/Å forces.
Interatomic force constants are calculated using finite differences with a 0.03 Å
displacement. The Wigner transport equation is solved within the single-mode
relaxation-time approximation (RTA) to obtain lattice thermal conductivity. The
symmetric relative error in the thermal conductivity at 300 K for a single material
is calculated as:

.. math::

    \operatorname{SRE}(\kappa_i) =
    2\frac{|\kappa_i^{\mathrm{pred}} - \kappa_i^{\mathrm{ref}}|}
    {\kappa_i^{\mathrm{pred}} + \kappa_i^{\mathrm{ref}}}

where :math:`\kappa^{\mathrm{pred}}` and :math:`\kappa^{\mathrm{ref}}` are the
predicted and reference thermal conductivities for material :math:`i`. The mean SRE
is calculated across all materials in the dataset.

2. κSRME (PBE)

Mean symmetric relative mean error (SRME) between predicted and PBE reference lattice
phonon-mode contributions to thermal conductivity. Thermal conductivity is calculated
as above. The symmetric relative mean error in the phonon-mode contributions to
thermal conductivity at 300 K for a single material is calculated as:

.. math::

    \operatorname{SRME}(\kappa_i) =
    2\frac{\sum_j |\kappa_i^{\mathrm{pred}}(q)_s -
    \kappa_i^{\mathrm{ref}}(q)_s|}
    {\kappa_i^{\mathrm{pred}} + \kappa_i^{\mathrm{ref}}}

where :math:`\kappa_i^{\mathrm{pred}}(q)_s` and
:math:`\kappa_i^{\mathrm{ref}}(q)_s` are the predicted and reference thermal
conductivity contributions from phonon mode :math:`s` at wavevector :math:`q` for
material :math:`i`. The mean SRME is calculated across all materials in the dataset.

Both metrics are based on Póta, B., Ahlawat, P., Csányi, G., & Simoncelli, M. (2026).
Thermal conductivity predictions with foundation atomistic models. Nature
Communications 17, 10566. https://doi.org/10.1038/s41467-026-76391-w

Computational cost
------------------

High: tests are likely to take hours to run on both CPU and GPU. Thermal conductivity
evaluation requires a CPU.

Data availability
-----------------

Input structures:

* DFT-optimised structures from the reference dataset.

Reference data:

* DFT (PBE) data
* A. Togo, L. Chaput, and I. Tanaka, Phys. Rev. B, 91, 094306 (2015), and
  A. Seko et al., Phys. Rev. Lett., 115, 205901 (2015).
* https://github.com/atztogo/phonondb/blob/main/mdr/phono3py_103compounds_fd_PBE/README.md


Phonons
=======

Summary
-------

Phonon dispersion and vibrational thermodynamics for 9958 bulk crystals from
the Alexandria phonon benchmark database (a PBE recomputation of the PBEsol
PhononDB/MDR phonon benchmark). The database provides PBE reference
structures, displacements, and force constants. For each MLIP, the structure
is relaxed using the FIRE optimiser with the ``FixSymmetry`` constraint
(fmax = 0.005 eV/Å, up to 1000 steps).
Forces for all displaced supercells are evaluated with the MLIP, and second-
order force constants are calculated and symmetrised on a 6x6x6 q-mesh. Band
structures are computed along the same high-symmetry path as the DFT reference
(101 q-points per segment). Thermal properties are computed on a 20x20x20
q-mesh.

Here, fixing symmetry is important: without it, a structure that
relaxes to a different crystal symmetry would have an incompatible Brillouin
zone path, making metrics such as Avg BZ MAE ill-defined. It also provides a
more stringent test of each MLIP's ability to match the DFT reference.


Metrics
-------

Frequencies are reported in Kelvin-equivalent units (THz x h/k\ :sub:`B`; 1 THz ≈ 48 K).
Thermal properties are evaluated at 300 K.

1. ω\ :sub:`max` MAE (K)

Mean absolute error of the MLIP and DFT maximum phonon frequency across all materials.

2. ω\ :sub:`avg` MAE (K)

Mean absolute error of the MLIP and DFT mean phonon frequency across all materials.

3. ω\ :sub:`min` MAE (K)

Mean absolute error of the MLIP and DFT minimum phonon frequency across all materials.
Because imaginary modes appear as negative values, this metric is sensitive to
whether a model incorrectly predicts dynamical instabilities.

4. S MAE (J/mol·K)

Mean absolute error of MLIP and DFT vibrational entropy at 300 K.

5. F MAE (kJ/mol)

Mean absolute error of the MLIP and DFT vibrational Helmholtz free energy at 300 K.

6. C\ :sub:`V` MAE (J/mol·K)

Mean absolute error of the MLIP and DFT constant-volume heat capacity at 300 K.

7. Avg BZ MAE (K)

Mean MAE of the phonon dispersion across the full Brillouin zone.
The MAE of each MLIP and DFT phonon dispersion branch is computed for a single
material and then the average error over all materials is computed.

8. Stability F1

F1 score for classifying dynamical stability. A material is classified as
stable when ω\ :sub:`min` > -2.4 K (-0.05 THz). Agreement with DFT is
classified as true positive, false positive, true negative, or false negative.


Benchmark speed
------------------

Medium: the DFT reference preprocessing (``test_phonons_ref``) runs once and takes
30 minutes to 1 hour on CPU or GPU, as it only processes pre-computed force
constants from the Alexandria database to generate band structures for later
comparison.

Slow: the MLIP evaluation (``test_phonons``) requires computing forces for all
displaced supercells of 9958 structures, taking 6-10 hours on GPU. Larger
models will be slower.


Data availability
-----------------

Input structures and reference force constants:

* Alexandria phonon benchmark database (PBE)
* URL: https://alexandria.icams.rub.de/data/phonon_benchmark/pbe/
* Pre-computed phonopy YAML files containing PBE phonon reference data,
  displacement datasets, force constants, and thermal-property reference values
  for Materials Project structures

Reference data:

* DFT (PBE) force constants, thermal properties and relaxed structures from the Alexandria
  phonon benchmark database.


Elemental TM Vacancy Formation Enthalpies
=========================================

Summary
-------

Performance in predicting vacancy formation enthalpies for 42 fcc or hcp elemental transition metal structures.

Metrics
-------

1. MAE

Mean absolute error (MAE) between predicted and reference (PBE) vacancy formation enthalpy values.

For each elemental transition metal structure, the vacancy formation enthalpy is determined by evaluating the total energies of the cell containing the monovacancy and the undefected cell, and then comparing these. In order to conserve the number of atoms, the undefected cell energy is scaled by an appropriate fraction.

From the reference paper providing the structures, it is important to note that:

* Unstable element-structure combinations are not included in this test.
* For magnetic structures, only the spin-polarized reference calculations are used in this test.

Benchmark speed
---------------

Fast: tests are likely to take a couple of minutes to run on CPU.


Data availability
-----------------

Input structures:

* T. Angsten et al. Elemental vacancy diffusion database from high-throughput first-principles calculations for fcc and hcp structures. New J. Phys. 2014 16 015018

Reference data:

* Same as input data
* PBE


Convex hull (Alexandria)
========================

Summary
-------

Energy above the convex hull and formation energy of 41,048 binary crystals from the
Alexandria PBE database, using single-point energies on the PBE structures. For each
binary chemical system, the hull is built from the model energies of its binaries and
of the ground states of its two elements, and compared with the hull built from the
PBE energies.

The hull uses raw PBE energies, without the MP2020-style energy corrections stored in
Alexandria, for both the reference and the models. Chemical systems containing a
PBE+U calculation (oxides and fluorides of Co, Cr, Fe, Mn, Mo, Ni, V and W) are
excluded, so that all reference energies are plain PBE. As MLIPs are trained on raw
energies, no corrections are applied to any model.

The structures are all 7,419 binaries on the PBE hull of the 3,482 remaining systems,
the ground states of the 89 elements, and up to five unstable binaries per system,
drawn with a fixed seed so that each falls in a different range of energy above the
hull (0-25, 25-50, 50-100, 100-200 and above 200 meV/atom) where possible. Up to ten
more unstable binaries per system are drawn close to the hull, seven within
25 meV/atom and three between 25 and 50 meV/atom, as this is where a model is most
likely to place a phase on its hull wrongly. As every binary on the reference hull is
included, the reference energies above the hull are the same as for the full
database.

Metrics
-------

Systems in which any calculation failed are excluded from metrics 1, 2 and 4-6, and
counted in metric 3.

1. Energy above hull MAE

   Mean absolute error in the energy above the hull of each binary, in meV/atom.

2. Stability F1

   F1 score for classifying binaries as stable, that is, on the hull (within
   10\ :sup:`-6` eV/atom). Stable binaries make up 18% of this set, far more than
   among all Alexandria binaries, because every stable binary is kept while unstable
   ones are sampled. The F1 score is therefore higher than it would be on the full
   database, and is meant for comparing models rather than as an estimate of
   screening performance.

3. Failed systems

   Percentage of binary systems in which a calculation failed, including systems with
   elements the model does not support.

4. Formation energy MAE

   Mean absolute error in the formation energy of each binary, relative to the
   ground states of its elements, in meV/atom. Not included in the score.

5. Formation energy RMSE

   Root-mean-square error in the formation energy, in meV/atom. Not included in the
   score.

6. Formation energy R²

   Coefficient of determination of the formation energies. Not included in the score.

Clicking the MAE of a model shows the parity plot, violin plots of the signed errors of
all models (as in Figure 5 of Yu *et al.*, Mater. Genome Eng. Adv. 2, e58 (2024)), and a
periodic table of the MAE over the binaries containing each element (as in Figure 4
of Yu *et al.*, on a 0-100 meV/atom colour scale). Clicking the failed systems shows a
periodic table of the percentage of failed systems containing each element. Below the
table, the PBE and model hulls of any system can be compared side by side; the systems
of each model are listed from the largest to the smallest energy above hull MAE.
Clicking an element on one of the periodic tables of a model shows the hulls of its
system with the largest MAE containing that element, and clicking a point of the hulls
shows its structure (for an element, its ground state).

**Score thresholds**

The thresholds in ``metrics.yml`` are set against the energy scale of metastability:
the DFT median energy above the hull of known inorganic crystals is 15 meV/atom, and
the 90th percentile 67 meV/atom (Sun *et al.*). The good energy above hull MAE,
10 meV/atom, is below this median, so that typical metastable phases are placed
correctly. The bad threshold, 50 meV/atom, approaches the 90th percentile, beyond which
known metastable phases cannot be told apart from unstable ones. For the stability F1
score, 18% of the binaries are stable, so classifying every binary as stable already
gives 0.31; the bad threshold, 0.6, is set clearly above this trivial classifier. The
bad threshold for failed systems, 10%, reflects that a model that fails on one system
in ten cannot be used to screen across the periodic table. The formation-energy metrics are not scored; their
thresholds only set the colours.

Benchmark speed
---------------

Medium: 41,137 single-point calculations on cells of 1 to 184 atoms (451,303 atoms in
total), taking an estimated 15-20 minutes per model on GPU (about 10 minutes for the
first 24,815 structures). On an Apple M2 Max CPU, ``mace-mp-0a`` takes about
45 minutes and ``uma-s-1p1-omat`` about 4 hours.

Data availability
-----------------

Input structures:

* Alexandria PBE database, release 2025.07.02 (https://alexandria.icams.rub.de,
  CC BY 4.0). J. Schmidt *et al.*, Machine-Learning-Assisted Determination of the
  Global Zero-Temperature Phase Diagram of Materials, Adv. Mater. 35, 2210788 (2023);
  T. Cavignac *et al.*, AI-Driven expansion and application of the Alexandria
  database, J. Phys. Mater. 9, 025014 (2026).

Reference data:

* Same as input data, raw PBE energies
* PBE

Score thresholds:

* W. Sun *et al.*, The thermodynamic scale of inorganic crystalline metastability,
  Sci. Adv. 2, e1600225 (2016). https://doi.org/10.1126/sciadv.1600225


Elemental cohesive energy
=========================

Summary
-------

Performance in predicting the cohesive energies of 25 elemental crystals: 21 metals in
their cubic phases, and C, Si, Ge and Sn in the diamond structure.

Metrics
-------

1. MAE (PBE)

   Mean absolute error (MAE) between predicted and reference (PBE) cohesive energies.
   This metric is shown for comparison. Only the experimental MAE contributes to the
   default score.

   For each element, the bulk cell is relaxed while keeping its cubic symmetry, and a
   single atom is evaluated without a cell or periodic boundaries. The cohesive energy
   is the energy of the isolated atom minus the bulk energy per atom.

   Both are neutral. As in the reference, the crystal is treated as closed-shell (spin
   multiplicity 1), and the isolated atom is given the spin multiplicity of its ground
   state, taken from the NIST Atomic Spectra Database. The multiplicity only affects
   models that use it as an input.

2. MAE (Experimental)

   Mean absolute error (MAE) between predicted and experimental cohesive energies.

   The experimental values include zero-point energy and spin-orbit coupling, which
   the PBE values do not. The two references differ by 0.23 eV/atom on average, and by
   0.99 eV/atom for Pb.

3. Unconverged relaxations

   Number of bulk relaxations that did not reach the force threshold. These elements
   are still included in metrics 1 and 2: a crystal above its minimum underestimates
   the cohesive energy, so the error already counts against the model. Not included in
   the score.

**Score thresholds**

The thresholds in ``metrics.yml`` are set from the reference. The bad threshold of both
MAEs, 1.0 eV/atom, is the error of LDA for these 25 elements: 0.92 eV/atom from
experiment, and 0.95 eV/atom from PBE. The good MAE (PBE), 0.05 eV/atom, is close to
the 0.03 eV/atom by which all-electron codes differ in PBE cohesive energies. The good
MAE (Experimental), 0.25 eV/atom, is the error of PBE itself from experiment for these
elements (0.23 eV/atom), so that a model reproducing PBE exactly scores 1 for both.

Benchmark speed
---------------

Fast: tests are likely to take less than a minute to run on CPU.

Data availability
-----------------

Input structures:

* Generated with ASE

Reference data:

* G.-X. Zhang, A. M. Reilly, A. Tkatchenko and M. Scheffler. Performance of various
  density-functional approximations for cohesive properties of 64 bulk solids. New J.
  Phys. 2018 20 063020
* PBE (all-electron, without zero-point correction) and experiment (0 K, from C.
  Kittel, Introduction to Solid State Physics, 7th edition)


Materials discovery (WBM)
=========================

Summary
-------

Each model relaxes 10,000 hypothetical crystals from WBM and predicts which are stable against the Materials Project convex hull. The same relaxations are compared with the PBE(+U) relaxed structures, as in Matbench Discovery. ASE L-BFGS relaxes the atoms and cell together using the Fréchet cell filter. The force threshold is 0.05 eV/Å and the limit is 500 steps.

Negative curvature can send L-BFGS uphill. ``GuardedLBFGS`` gives an update zero weight when the dot product of the displacement and the change in gradient is at most ``1e-12``.

The output stores the final energy, forces and stress alongside the relaxed crystal. It also records the number of steps, whether the relaxation converged and the maximum force used to check convergence, including the cell forces. The PBE(+U) relaxed structures are copied once to ``outputs/references/pbe_relaxed.extxyz``, shared by all models, where the analysis reads them.

The sample comes from the unique prototypes in Matbench Discovery. It excludes compounds containing ytterbium because the reference calculations used a Yb\ :sup:`2+` pseudopotential, while Yb is trivalent in most compounds (see `pymatgen issue 2968 <https://github.com/materialsproject/pymatgen/issues/2968>`_).

It also excludes the 4,622 suspected DFT errors flagged in `the WBM audit <https://github.com/janosh/matbench-discovery/issues/430#issuecomment-7594430436>`_. All ten leading models predicted energies more than 0.1 eV/atom below WBM for these crystals. Quenched magnetic moments or incomplete DFT relaxation could explain the discrepancy. Filtering on model agreement may favour the models used in the audit.

The sample preserves the stable fraction of the 203,484 remaining prototypes, with 1,522 stable crystals out of 10,000. Replacing the 225 flagged crystals in the original sample raised F1 by a median of 0.010 across 81 models. The same ten models ranked highest.

**Energy offsets**

Different DFT settings can shift the zero of energy for each element. For example, the fitted offset for Cu in ``mace-omat-0`` was 0.35 eV/atom. These shifts cancel when the same model supplies all competing phases, but they bias comparisons against a fixed PBE(+U) hull.

Fit one offset per element to minimise the mean absolute error per atom against the uncorrected PBE(+U) energies. If any absolute errors exceed 5 eV/atom after subtracting the offsets, refit once without those crystals. All finite predictions still count towards the scores.

The fit requires more than ten usable structures per element on average. If too few remain for a second fit, keep the first. If even the first fit is impossible, report the failure rate and leave scores requiring offsets undefined.

Add the remaining error to each structure's reference energy above the hull. This keeps the Materials Project hull and MP2020 corrections fixed. Matbench Discovery instead recalculates the corrections for the model-relaxed structures and uses models already on the Materials Project energy scale. Elemental offsets cannot correct differences in bonding between functionals.

Across 81 models with published formation energies on Matbench Discovery, the median absolute change in F1 after fitting offsets was 0.004. The Spearman correlation between rankings was 0.998. For the 10,000 ``mace-omat-0`` relaxations, F1 rose from 0.557 to 0.837. Fitting on four fifths of the sample and predicting the held-out fifth in turn gave 0.835.

Metrics
-------

A relaxation fails if it raises an error or returns a non-finite result. For metrics 5-8, a relaxation that ends with a singular cell also fails. A finite result at the step limit still counts as a prediction.

Convergence alone does not guarantee a physical structure. Without the curvature check, ``mace-omat-0`` expanded ``wbm-4-23419`` until every atom was beyond the model's 6 Å cutoff and the forces vanished. With the check, the number of crystals that expanded to more than four times their initial volume fell from 15 to 1.

1. Stability F1

   F1 score for the stable class. A predicted energy on or below the hull counts as stable. Failed relaxations count as predicted unstable.

2. DAF

   Discovery acceleration factor, the precision for stable structures divided by their prevalence. Random selection gives 1 and a perfect classifier reaches 1 / 0.1522 ≈ 6.57. DAF is reported separately because it ranks models much like F1.

3. Energy above hull MAE

   Mean absolute error in meV/atom over all 10,000 structures. Each failure contributes 5 eV/atom, adding 0.5 meV/atom to the mean. Finite errors count at their full value.

4. Failed relaxations

   Percentage of structures whose relaxation failed.

5. RMSD AUC

   Mean of max(1 - RMSD / 0.05, 0) over all structures, where the RMSD of the atomic positions relative to the PBE(+U) structure is found with pymatgen's ``StructureMatcher`` (``stol=1``, without rescaling the cells) and normalised by (V / n)\ :sup:`1/3`. Unmatched structures and failed relaxations score 0. This is the area under the cumulative distribution of the RMSDs up to 0.05, divided by 0.05. As the positions are compared in fractional coordinates, lattice errors within the matcher's tolerances (20% in length, 5° in angle) do not raise the RMSD; the volume plot shows them.

6. Symmetry match

   Percentage of the relaxed structures with the space group of the PBE(+U) structure, found with moyopy at ``symprec`` = 0.01 Å, as in Matbench Discovery. Failed relaxations, and structures whose symmetry moyopy cannot find, count as mismatches, while Matbench Discovery leaves them out. Structures whose PBE(+U) symmetry is unknown are left out of metrics 6-8. Space-group changes that keep the number of symmetry operations are in neither metric 7 nor 8. Not included in the score.

7. Symmetry decrease

   Percentage of the relaxed structures whose space group differs from the PBE(+U) one and has fewer symmetry operations. Not included in the score.

8. Symmetry increase

   Percentage of the relaxed structures whose space group differs from the PBE(+U) one and has more symmetry operations. Not included in the score.

On this sample the estimated standard error of F1 is about 0.004 for the best models, and of RMSD AUC about 0.003. Click metrics 1-4 to compare the model's energies above the hull with PBE(+U). The plot shows the failure count and omits failed predictions. Click metrics 5-8 to compare the volumes per atom. Relaxed structures whose reduced lattice lengths differ from PBE(+U) by more than a factor of 2 cannot match within the matcher's tolerances, and blown-up, collapsed or squashed cells crash it, so they count as unmatched without running it. The plot omits them and failed relaxations, and shows how many it omits. Hover over a point for its WBM ID.

For ``mace-mpa-0``, the RMSD AUC from these L-BFGS relaxations is 0.732, against 0.733 from the FIRE relaxations submitted to Matbench Discovery for the same 10,000 crystals.

**Score thresholds**

Classifying every structure as stable gives F1 = 0.26. The lower threshold of 0.6 requires substantially better predictions. The MAE thresholds of 10 and 50 meV/atom follow the Alexandria convex hull benchmark. For comparison, known metastable inorganic crystals have a median energy above the hull of 15 meV/atom and a 90th percentile of 67 meV/atom (Sun *et al.*). The failure-rate score falls to zero at 10% because failing on one crystal in ten limits screening across the periodic table.

Without any relaxation, the unrelaxed structures score an RMSD AUC of 0.52 and a symmetry match of 84%, about as high as the best models, so the symmetry metrics only show whether a model breaks or raises the symmetry of the prototype, and only the RMSD AUC is scored. Its lower threshold of 0.6 lies just above this baseline, so a model only scores by moving the structures towards PBE(+U). Its upper threshold of 1, like that of F1, is agreement with PBE(+U) for every structure. Current models in Matbench Discovery reach 0.6 to 0.83 on all WBM structures with unique prototypes.

Benchmark speed
---------------

Slow. Relaxing 10,000 crystals with ``mace-omat-0`` took about 14 minutes on Viper using 48 single-threaded CPU workers. Each crystal took 13 L-BFGS steps on average. The benchmark runs serially by default. Interrupted runs resume from the last complete relaxation when the inputs, model settings and protocol version match.

Data availability
-----------------

The input archive contains the initial structures, relaxed PBE(+U) reference energies and corrected hull distances. A second archive contains the PBE(+U) relaxed structures. The sampling script is ``ml_peg/calcs/bulk_crystal/materials_discovery/prepare_inputs.py``.

* WBM dataset: H.-C. Wang *et al.*, Predicting stable crystalline compounds using chemical similarity, npj Comput. Mater. 7, 12 (2021).
* Hull distances and unique prototypes: J. Riebesell *et al.*, A framework to evaluate machine learning crystal stability predictions, Nat. Mach. Intell. 7, 836 (2025).
* Score thresholds: W. Sun *et al.*, The thermodynamic scale of inorganic crystalline metastability, Sci. Adv. 2, e1600225 (2016). https://doi.org/10.1126/sciadv.1600225
