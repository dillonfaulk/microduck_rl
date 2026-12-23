# witcheer kick-right: standalone baseline plan (written and committed BEFORE running, 2026-12-23)

**Brief:** n3z-jr → Claude Code, "Rung 8 Stage 3 locks + witcheer hard-kick — 2026-12-23". Local test only under Apache-2.0. Nothing public, no author contact, no vault.

## Policy and contract (checked before this plan)

- **Source:** `witcheer/microduck-kick-right` @ `e2e6a8a0`.
  - `policy.onnx` sha256 `0adac01f35ee80e2fb0663ee65ac375d8c7ade73baace029735ebafe66d8efd4` (793,788 bytes).
  - `manifest.json` sha256 `dfce031b6aec4862ad546ca46d70f57736e53a7ff795ce13ace171d89d0fb05f`.
  - Tower copy in `external/witcheer_kick_right/` (git-excluded).
- **Contract:** `[1,61]` → `[1,14]`, 50 Hz, normalizer baked in. Joint names and order, `default_joint_pos`, `action_scale` 1.0 and observation-group order are identical to VelStand 4250 and our BallKick v3 (embedded ONNX metadata), so no remap is needed.
- **Command:** unused (zeros). Episodic, `duration_s` 1.0, from standing. Ball-blind, right foot only.
- **Training:** Pollen's `Mjlab-BallKick-Flat-MicroDuck` at `53b8971`, 10,000 iterations, upstream target speed (our BallKick lineage retrained this same task at 0.25 m/s).
- **Ball spawn in training:** 9 cm in front of the right toe, ±1.5 cm. This is the same offset our kick harness uses (0.09, −0.042) m in the trunk's yaw frame, ±15 mm.

## Harness

`scripts/kick_battery.py`'s `KickSim` (CPU MuJoCo + BAM, 1-step delay, training solver), scene `allcollisions_ball` (the all-collisions robot the missions use), `MICRODUCK_NECK_CLIP=1`.

**Mission-shaped episode:**
1. VelStand 4250 stands for 1.5 s;
2. the ball is placed at the offset under test, in the settled yaw frame;
3. the kick is hard-swapped in;
4. VelStand takes back over after the kick's design hold (witcheer 1.0 s, its `duration_s`; our kicks 2.0 s, the mission's `KICK_HOLD_S`);
5. the episode runs 5 s from the swap-in.

## Policies

- `witcheer` (kick-right).
- Controls: `v3 right` (`ballkick_v3_right_model_1875`, today's shot kick) and `v2 right` (`ballkick_v2_right_model_1250`, the 0.25 m/s deliberate kick quoted in the brief).

## Cells (fresh seeds, no tuning, every policy on the same seeds)

| Cell | What varies | Episodes per policy | Seeds |
|---|---|---|---|
| A. Standard | ball at the trained offset ± its training noise (±15 mm) | 50 | 1000–1049 |
| B. Placement sweep | ball offset from nominal: forward x ∈ {−30, −15, 0, +15, +30} mm × sideways y ∈ {−30, −15, 0, +15, +30} mm (beyond the ±15 mm training noise) | 10 per cell, 250 | 1100–1349 |
| C. Heading sweep | the ball's offset rotated about the trunk by ±5, ±10, ±20° (the duck arriving off-heading) | 10 per cell, 60 | 1400–1459 |
| D. No ball at the toe | ball parked 1.5 m away when the kick is triggered (ball-blind behaviour) | 20 | 1500–1519 |

## Reported per policy and cell (medians with denominators, never pooled across cells)

- kicked (ball moved forward), and standing at 5 s;
- falls: tilt > 70° or trunk < 0.06 m, split by whether they happen before or after the hand-back to VelStand;
- ball travel at **1.0 s and 2.0 s** after the swap-in, and at 5 s;
- peak forward ball speed;
- direction error relative to the duck's heading at the swap-in;
- contact time.

**Stop after the report.** In-game cells (3a triple goal, 3b, passing) wait for Dillon's call on whether h1v3 wants this policy.
