# Al2O3 Dopant NEB Stability

This benchmark evaluates the path-finding robustness of Machine Learning Interatomic
Potentials (MLIPs) on live, model-driven dopant migration NEBs in α-Al₂O₃, adapted from
the MACE-MP-0 paper ("Alumina defects and bulk diffusion").

## Protocol

- **Type**: Model-driven NEB stability sweep over all enumerated dopant hops per model.
- **Structure**: 120-atom 2×2×1 α-Al₂O₃ supercell built from `data/al2o3_mp-1143.xyz`,
  doped at the sites in `STABILITY_SITES` (default: Al site `0` and O site `12`) with
  each element in `STABILITY_DOPANTS` (default: `Y`). Every in-cell neighbour within
  `DOPANT_CUTOFF = 2.0 Å` defines one vacancy-hop pair (`start` = neighbour removed;
  `end` = dopant moved into the vacated site).
- **NEB**: Each model loads its calculator once (`precision="high"`), checks that
  unrelaxed endpoint energies/forces are finite and bounded (`MAX_INIT_FORCE = 1e4 eV/Å`),
  relaxes both endpoints (fixed cell, `RELAX_FMAX = 0.1 eV/Å`, `RELAX_STEPS = 10`,
  `maxstep = 0.2 Å`), and runs an ASE IDPP-interpolated 5-image NEB (`NEB_FMAX = 0.1 eV/Å`,
  `NEB_STEPS = 10`, `method="improvedtangent"`) via `janus_core`, recording
  `<label>-neb-results.dat`, `<label>-neb-band.extxyz`, and `<label>-status.json`
  (including `neb.converged`).
- **Metric**: `NEB failure rate` — fraction of hops in `[0, 1]` that crash (`NaN`),
  rise over `5.0 eV` above the higher endpoint (`barrier - max(dE, 0) > 5.0 eV`),
  exceed `20 eV` in `|dE|`, or exceed `10 eV/Å` in final max force.

The companion fast frozen-image PES fidelity benchmark lives in
`ml_peg/calcs/nebs/al2o3_defects/`.
