# Grey-Box Residual Neural ODE for LEO Space Debris Trajectory Propagation

**Status:** Phase 1 complete — SGP4 vs. independent RK45(two-body+J2) baseline validated.

## Phase 1 results (48h window, ISS TLE placeholder)
- 3D position RMSE (SGP4 vs RK45 J2-only): 2682 m
- RTN RMSE — R: 309 m, T: 2662 m, N: 108 m
- Integrator sanity check: energy drift 4.4e-9, H_z drift 2.2e-9 (both ~exact invariants, confirming integrator correctness)

The along-track (T) error dominates and grows secularly — the expected
signature of unmodeled atmospheric drag, i.e. exactly the residual
Phase 2's grey-box Neural ODE is meant to learn.

## Structure
- `src/physics/` — two-body+J2 dynamics (WGS72, matched to sgp4 defaults), RTN frame, conserved-quantity checks
- `src/data/` — TLE fetch/parse/propagate, chronological split
- `scripts/run_phase1_baseline.py` — reproduces the numbers above

## Next: Phase 2
Residual MLP + `torchdiffeq` Neural ODE, trained on real debris TLEs.