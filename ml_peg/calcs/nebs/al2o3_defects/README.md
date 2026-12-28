# Al2O3 Dopant NEBs (PES Fidelity)

This benchmark evaluates MLIPs on fixed DFT-evaluated dopant migration NEB images in
defective α-Al₂O₃. The data are taken unchanged from the MACE-MP paper (Al2O3 elemental
defects section).

## Protocol

- **Type**: Frozen-image single-point evaluation (analogous to `si_defects`).
- **Input data**: the 152 CASTEP PBE single points on 22 MACE-MP-0b3 dopant NEB paths
  reported in the MACE-MP paper (`mace_mp_0b3_paths_castep.extxyz`). They are downloaded
  from S3 (`inputs/nebs/al2o3_defects/al2o3_defects.zip`), or read from
  `data/mace_mp_0b3_paths_castep.extxyz` if that file is present. Each frame keeps the
  CASTEP atom ordering, so positions and reference forces map 1-to-1.
- **Data generation**: `data_generation/build_reference.py` documents the provenance
  (NEB protocol, CASTEP settings, source commit) and packages the zip.
- **Metrics**:
  - `Force MAE` (eV/Å): component-wise force MAE across all atoms and frames.
  - `Force RMSE` (eV/Å, unscored): reported for comparison with the paper.
  - `Relative Energy MAE` (eV): MAE of relative energies along each path (image 0
    shifted to 0 eV, evaluated over images `i > 0`).
  - `Barrier MAE` (eV): MAE of forward barrier heights (`max(E) - E_0`) across paths.

## Consistency check

`mace-mp-0b3` must reproduce the paper: Force RMSE 0.347 eV/Å over 152 frames
(verified: 0.34706).

The companion live model-driven dopant-hop NEB stability benchmark lives in
`ml_peg/calcs/nebs/al2o3_neb_stability/`.
