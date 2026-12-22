# Support-spot freeze: measurement plan (written and committed BEFORE the scored run, 2026-12-21)

- **Arms:** `freeze_spot` off vs on. Everything else at the standing defaults: chaser 0.40 m/s, supporter 0.20, fallen-duck avoidance on, sprint off.
- **Config:** the two-duck Stage 2 world, measured now, before Stage 3 changes the denominators (more ducks, roles and goals).
- **Rule:** freeze the support spot (so the chaser's line-up) once the chaser is within 0.60 m of its line-up point. Release on a chaser change, the ball moving > 5 cm, the chaser > 0.90 m from the line-up, or the held spot coming within 0.50 m of the chaser.
- **Seeds (fresh, never used):** 600–759 for pushed cells (Stage 2 push pattern), 600–639 for no-push cells; spawns stage2 (short) and long. Paired across arms. 800 episodes in total.
- **Dev seeds 0–39** were used to confirm the rule runs. Nothing is tuned on 600+.
- **Primary tail metric:** episodes where possession is more than 5 s later than in the other arm, both directions, with the worst case. Also per arm: p90 / p95 / max time to possession, episodes over 20 s, and line-up flips before possession (the line-up point jumping > 0.15 m in one tick).
- **Also per arm:** median time to possession with the paired CI, possession rate, induced and non-induced falls, ball out, duck-duck contact, support spacing.
- **Diagnostic only, not a scored claim:** the four known tail seeds from 2026-12-20 (552, 412, 490, 409, short, pushed; spent).
