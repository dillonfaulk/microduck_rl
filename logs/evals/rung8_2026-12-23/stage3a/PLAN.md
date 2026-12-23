# Rung 8 Stage 3a: triple goal, scored battery plan (written and committed BEFORE the scored run, 2026-12-23)

- **Locked bars (Dillon, 2026-12-22/23):**
  - 0 ball contacts with ghost posts (phasing verified);
  - at 0.8 m, ≥ 90% of shots score in the chosen zone;
  - per-zone and per-distance tables reported (0.8 / 1.2 m), 50 shots per cell.
- **Goal:** `goal_triple.xml`. Solid outer posts at ±0.345 m, ghost posts at ±0.115 m (the ball passes through). The mouth is 670 mm between the outer posts' inner faces; zones split at the ghost-post centres (left / centre / right).
- **Stack:** GoalKick's ground-truth mission: VelStand 4250 + neck clip, PrecisionStep v2, BallKick v3 right `--calib v3`. Soft kick only; the witcheer hard kick waits for Dillon's call. Kick aimed at the chosen zone's centre (lateral 0 / ±230 mm on the goal line). Approach angles cycle 0 / ±45 / ±90° as in GoalKick.
- **Cells:** goal 0.8 m and 1.2 m past the ball × zones left / centre / right × 50 shots = 300 shots.
- **Seeds (fresh, never used):** 3000–3299 in cell order (0.8 m left, centre, right, then 1.2 m left, centre, right; 50 each). Dev seeds 0–29 were used only to check the harness. No tuning on 3000+.
- **Phasing:** checked by the unit test `test_ball_phases_through_ghost_posts_but_not_outer_posts` (a ball rolled through each ghost post passes untouched, and each solid post is hit), plus a per-shot ghost-contact count.
- **Also reported:** posts, misses, shots that fell short, aborts, falls, duck-post contacts, and where the ball crossed relative to the aim point.
