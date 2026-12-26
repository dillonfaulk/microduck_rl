# Reset fix + regression check — plan (committed before any regression battery ran)

Order: Dillon via n3z-jr, H1V3-MSG-36 (2026-12-26): "apply the fix, with a regression check". Report what changed,
regression denominators and results, and whether any previously reported numbers need a footnote. Do not rerun the
witcheer baseline unless the regression says otherwise.

## What leaked (found 2026-12-26)

Back-to-back episodes on one cached simulator were not independent. The same seed rerun on a warm sim gave peak ball
speed 1.023 / 1.072 / 1.069 / 0.997 m/s (witcheer, cell A seed 1000). A state diff after reset (fresh sim vs warm sim)
found five carry-overs:

1. `model.dof_frictionloss` / `model.dof_damping`: bam's `MujocoController.update()` writes them INTO THE MODEL every
   physics step; reset never restored them, so the reset's `mj_forward` (whose forces the first BAM update reads) ran
   on the last episode's friction.
2. `data.ctrl`: the last episode's motor torques, read by the reset's `mj_forward`.
3. `data.qacc_warmstart`: solver warm-start.
4. `policy.buffer_index` (delay buffer; the buffer itself was already zeroed).
5. `bam.last_ts`: bam's `reset()` leaves it at the old episode's end time, so the first update ran with dt < 0.

My 2026-12-24 note called this "one line" (a full `mj_resetData`); that was wrong. `mj_resetData` alone fixed 3 and
part of 2 and left ~1 mm residue. Fixing all five gives bit-identical episodes (12/12 pre-check, both kicks, cells A
and D).

## The fix (shared code)

- `scripts/goto_point.py` `DuckSim`: snapshot `dof_frictionloss`/`dof_damping` at load; `reset()` restores them, zeroes
  `ctrl` and `qacc_warmstart`, sets `buffer_index = 0`, and sets `bam.last_ts = data.time` after the clock reset.
  `KickSim` and `StepSim` inherit it.
- `scripts/duo_world.py`: `DuoWorld` snapshots the same at build; `DuckBody.reset()` restores its own DOFs, zeroes its
  own actuators' ctrl, `buffer_index = 0`, `bam.last_ts = data.time`; `DuoWorld.reset_clock()` zeroes the shared
  `qacc_warmstart` and sets every body's `bam.last_ts = 0`.

Nothing else changes: no physics parameter, no policy, no supervisor.

## Regression (seeds are the ORIGINAL scored seeds on purpose: this reproduces, it claims nothing new)

R1 order-independence (the property the fix promises). `regress.py`: each episode run (a) back-to-back on one warm sim,
in two different orders, and (b) alone on a freshly built sim. Pass = every result dict identical (JSON-equal).
- KickSim (witcheer battery): witcheer and v3 right x {A 1000-1003, B (+15,-15) 1100, C +10 1400, D 1500} = 14
- Stage 3a triple goal: (0.8 left 3000), (0.8 centre 3001), (1.2 right 3002), (0.8 right 3003) = 4
- Stage 2 Loose (Stage 2 switches: walk cap 0.20, no avoidance, no freeze): eps 100, 101, 102 = 3
- Stage 1 chain 1.0 m: eps 100, 101 = 2

R2 reproduction of reported batteries with the fix (same seeds, same commands, new output dirs here):
- Stage 1 chain 1.0 m seeds 100-109 (10 episodes on 10 workers: every episode ran on a fresh sim originally).
  Pass = bit-identical to `logs/evals/rung8_2026-12-12/stage2_regression_stage1_1.0m/chain.json`.
- Stage 2 scored seeds 100-119, Stage 2 switches (`--walk-cap 0.20 --no-avoid-fallen --no-freeze-spot`).
  Pass = same bar verdicts as reported 2026-12-17 (all MET except spacing, accepted); report per-episode identical /
  changed counts and every aggregate delta.
- Stage 3a seeds 3000-3299 (300 shots). Pass = both locked bars keep their verdict (>= 90 % chosen zone at 0.8 m;
  0 ghost-post contacts); report per-shot identical / changed counts and aggregate deltas.

R3 unit suite (449 passed, 1 skipped before the fix) plus a new test pinning order-independence for DuckSim/KickSim and
DuoWorld (short episodes).

## Footnote rule

- A locked bar verdict flips in R2 -> STOP, flag to Dillon, no footnotes written until he calls it.
- Verdicts hold -> footnote the affected reports: per-seed values before 2026-12-26 depended on the order episodes ran
  in a worker; totals and verdicts stand (with the R2 deltas quoted).
- witcheer baseline: rerun only if R1 fails for KickSim or R2 shows a verdict flip; otherwise footnote only.
