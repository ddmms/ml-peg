# Al2O3 Dopant NEB Stability

This benchmark evaluates the path-finding robustness of Machine Learning Interatomic
Potentials (MLIPs) on live, model-driven dopant migration NEBs in α-Al₂O₃, adapted from
the MACE-MP-0 paper ("Alumina defects and bulk diffusion").

## Protocol

- **Type**: Model-driven NEB stability sweep (one pytest case per dopant hop).
- **Structure**: 120-atom 2×2×1 α-Al₂O₃ supercell built from `data/al2o3_mp-1143.xyz`,
  doped at the sites in `STABILITY_SITES` (default: Al site `0` and O site `12`) with
  each element in `STABILITY_DOPANTS` (default: `Y`). Every in-cell neighbour within
  `DOPANT_CUTOFF = 2.0 Å` defines one vacancy-hop pair (`start` = neighbour removed;
  `end` = dopant moved into the vacated site).
- **NEB**: Each model relaxes both endpoints (fixed cell, `RELAX_STEPS = 10`) and runs
  an ASE-interpolated 5-image NEB (`NEB_STEPS = 10`) via `janus_core`.
- **Metric**: `NEB failure rate` — fraction of hops in `[0, 1]` that crash (`NaN`) or
  whose barrier above the higher endpoint, `barrier - max(dE, 0)`, exceeds `5.0 eV`.

The companion fast frozen-image PES fidelity benchmark lives in
`ml_peg/calcs/nebs/al2o3_defects/`.
