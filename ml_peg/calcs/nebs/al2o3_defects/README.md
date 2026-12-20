# Al2O3 Dopant NEBs (PES Fidelity)

This benchmark evaluates Machine Learning Interatomic Potentials (MLIPs) on fixed
DFT-evaluated dopant migration NEB images in defective α-Al₂O₃, adapted from the
MACE-MP-0 paper ("Alumina defects and bulk diffusion").

## Protocol

- **Type**: Frozen-image single-point evaluation (analogous to `si_defects`).
- **Input data**: Archived CASTEP PBE-evaluated dopant NEB frames (`rmse-input.xyz`),
  downloaded from S3 (`inputs/nebs/al2o3_defects/al2o3_defects.zip`) or read locally
  from `ml_peg/calcs/nebs/al2o3_defects/data/rmse-input.xyz` if present. Geometries
  are stored in CASTEP atom ordering so predicted forces map 1-to-1 onto reference
  forces.
- **Metrics**:
  - `Force MAE` (eV/Å): component-wise force MAE across all atoms and frames.
  - `Relative Energy MAE` (eV): MAE of relative energies along each dopant NEB path
    (image 0 shifted to 0 eV, evaluated over images `i > 0`).
  - `Barrier MAE` (eV): MAE of forward barrier heights (`max(E) - E_0`) across all
    dopant paths.

The companion live model-driven dopant-hop NEB stability benchmark lives in
`ml_peg/calcs/nebs/al2o3_neb_stability/`.
