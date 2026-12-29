# Stage 3b step A: v3 +30 mm stance accuracy check, plan (committed BEFORE the run, 2026-12-29)

Order: Dillon via n3z-jr, H1V3-MSG-58 (2026-12-29): "Step A runs: v3 +30 mm stance accuracy check (aim vs scatter
behind the 22.5% dev-seed scoring), measurement seeds only, scored 3400-3699 untouched, no scored battery until Dillon
calls it."

## Question

Does v3 at the +30 mm stance (`KICK_STANCE_SHIFT=0.030`, ball 30 mm nearer the toe, peak about 0.52 m/s) still put
the ball where it's aimed? Or did the harder kick buy speed with scatter, so that some of 3b's saves and misses are
really aim errors?

## Method: Stage 3a's battery, exactly, with one change

- `logs/evals/rung8_2026-12-23/stage3a/triple_goal_battery.py`, unchanged; the stance shift comes in through the
  existing `KICK_STANCE_SHIFT` override (`km.apply_calibration` lets the environment win). No goalie.
- Same stack, goal, cells and counting as 3a: GoalKick ground-truth mission, BallKick v3 right `--calib v3`
  (aim offset -4.3 deg unchanged), PrecisionStep v2, triple goal, 0.8 and 1.2 m x left / centre / right x 50 = 300 shots.
- **Seeds: 4000-4299** (fresh, never used), in 3a's cell order. Not the reserved 3b seeds 3400-3699, and not the 3b
  development seeds 3900-3939.
- Reference: Stage 3a at stance 0 (seeds 3000-3299): 147/150 in the chosen zone at 0.8 m, 144/150 at 1.2 m, crossing
  offset medians within +-9 mm of the aim point.

## Reported (a check, not a bar; nothing locks or changes on it)

- In the chosen zone per cell, and against 3a's bar for reference (>= 90% at 0.8 m).
- Crossing offset from the aim point (median, p10, p90) per cell, against 3a's.
- Peak ball speed, time to the line, posts / misses / short / aborts / falls / duck-post / ghost contacts.
- Plus, from the existing 3b +30 mm development run (seeds 3900-3939, no new seeds): where each on-target shot was
  heading before the goalie touched it, against its aim point.

The +30 mm stance changes nothing in any config. Whether it goes into a scored 3b battery is Dillon's call after this.
