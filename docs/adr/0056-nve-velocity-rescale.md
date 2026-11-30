---
status: accepted (2026-11-30, 0.4.0a7)
---

# NVE: velocity rescaling during equilibration

## Context

`akitsushima md` with `ensemble: nve` accepted `velocity_rescale_steps`
and dropped it without a word.  `cmd_md` did not pass the key to
`NVESimulation`, which had no such parameter and no rescaling code.
`equil_steps` then only delayed the start of the output.

From a minimum (a perfect crystal) the Maxwell-Boltzmann draw at T
equipartitions into potential energy, so the run settles near T/2.
Found while measuring 300 K Si SED linewidths for ADR-0055: a 512-atom
Tersoff Si run with `temperature: 300`, `equil_steps` and
`velocity_rescale_steps` 5000 kept E_tot through the equilibration and
ran at 150 K.  The measurement was restarted at 600 K.

Langevin and CSVR refuse a non-zero `velocity_rescale_steps` with a
reason (ADR-0032 decision 8).  NVT (NHC) and NPT apply direct velocity
rescaling during the first steps.

## Decision

1. **NVE rescales like NVT / NPT** (the user's choice of the two options;
   the other was to refuse a non-zero value, as Langevin / CSVR do).
   - `NVESimulation(velocity_rescale_steps=...)`, default 0, which is the
     old behaviour bit for bit.
   - After each of the first `velocity_rescale_steps` steps, the
     velocities are multiplied by sqrt(T / T_inst), the same projection
     as `NVTSimulation`.  Frozen degrees of freedom stay zero.
   - `cmd_md` passes the YAML key.
2. **Checks.**
   - A negative value is refused.
   - A positive value needs `temperature` > 0, the target of the
     rescaling.  NVE otherwise allows 0 K, e.g. a start from given
     velocities.
   - A value above `equil_steps` is warned by the existing base check:
     rescaling would land on production frames.
3. **Production is plain velocity Verlet.**  The drift of E_tot is
   re-referenced at the first production step, as before.  It now also
   leaves out the energy that the rescaling changes.  The restart
   settings already carried `velocity_rescale_steps` (0 for NVE), so
   older NVE checkpoints match a run with the default.
4. **Template.**  The nve template shows `velocity_rescale_steps: 0` with
   the caveat of the measurement below.

## Measurement (Tersoff Si(C) / T3, 64 atoms, perfect crystal, 300 K, dt 1 fs)

| equilibration | production T_mean (1 ps) |
|---|---|
| 500 steps, no rescaling (old NVE) | 149.6 K |
| 500 steps rescaled, seeds 5 / 6 / 7 | 247.2 / 291.8 / 265.5 K |
| 2000 steps rescaled, seed 5 | 321.3 K |

The scatter is not from the rescaling.  The start from the minimum puts
every mode in phase, and E_pot oscillates coherently.  Its standard
deviation under rescaling was 1.58 eV in the first 250 fs, 1.08 eV at
0.5-1 ps and 0.46 eV at 3-4 ps.  The canonical value is sqrt(3N/2) kT =
0.25 eV, so a small, weakly anharmonic cell keeps the oscillation for
picoseconds.  After the release E_tot = 3/2 N kT + E_pot(release), so
the production T follows E_pot at that moment.  NVT and NPT, whose
rescaling ends the same way, share this.  The mean over E_pot in the
rescaled phase does approach 3/2 N kT: 2.49 eV against 2.48 eV at 3-4 ps.

## Consequences

- An NVE production can start from a minimum at the target temperature
  without guessing a starting T.
- For small or nearly harmonic cells, equilibrate for a few ps, or
  check `T_mean` (the template says so).  Damping the in-phase start
  (e.g. random initial displacements) is a separate question, not
  addressed here.
- Tests: `tests/test_nve_rescale.py` (plain run below 200 K, rescaled
  mean of three seeds within 15 % of 300 K, argument checks) and a
  `cmd_md` regression in `tests/test_cli_smoke.py` (the thermo row after
  the last rescaled step reads the target exactly).
