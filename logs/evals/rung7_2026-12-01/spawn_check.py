"""Rung 7 smoke, spawn check (2026-12-02): does every reset put the robot ABOVE the terrain?

Builds Mjlab-VelStand-Rough-MicroDuck with MICRODUCK_RUNG7=1 (+HEADJAM=1) on GPU0, sets the step counter
past every spawn curriculum (prone / face-down / side / crouch / head-under spawns all live, as in the
resumed run), randomizes terrain levels over ALL rows, resets every env ROUNDS times, and for each env copies
the post-reset state into the CPU model to measure the deepest robot-terrain penetration (contact dist < 0)
and the trunk height above the terrain directly under it. Also reports the bc_info off-flat flag vs the
env's terrain column (the anchor mask's input).

usage: CUDA_VISIBLE_DEVICES=0 MICRODUCK_RUNG7=1 MICRODUCK_HEADJAM=1 env -u PYTHONPATH uv run python \
         logs/evals/rung7_2026-12-01/spawn_check.py [--envs 1024] [--rounds 4]
"""
import argparse
import os

import mujoco
import numpy as np
import torch

PEN_FAIL = 0.005          # > 5 mm into the terrain = spawned inside it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--flat", action="store_true", help="baseline: the FLAT VelStand task (what 4250 trained on)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    a.out = a.out or os.path.join(here, "SPAWN_CHECK_flat_baseline.txt" if a.flat else "SPAWN_CHECK.txt")
    assert a.flat or os.environ.get("MICRODUCK_RUNG7") == "1"

    import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-VelStand-Flat-MicroDuck" if a.flat else "Mjlab-VelStand-Rough-MicroDuck")
    cfg.scene.num_envs = a.envs
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    terrain = env.scene.terrain
    names = ["plane"] if a.flat else list(cfg.scene.terrain.terrain_generator.sub_terrains)
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    tbody = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    tgeoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == tbody or m.geom_bodyid[g] == 0}
    trunk = int(m.jnt_bodyid[[j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]])
    robot_geoms = [g for g in range(m.ngeom) if g not in tgeoms]
    groups = np.array([1, 1, 1, 1, 1, 1], np.uint8)

    def ground_under(x, y):
        gid = np.zeros(1, np.int32)
        z0 = 1.0
        for _ in range(12):        # step through robot geoms until a terrain geom is hit
            dist = mujoco.mj_ray(m, d, np.array([x, y, z0]), np.array([0, 0, -1.0]), groups, 1, -1, gid)
            if gid[0] < 0:
                return None
            if gid[0] in tgeoms:
                return z0 - dist
            z0 = z0 - dist - 1e-4
        return None

    rows, flags_ok = [], 0
    env.common_step_counter = 10_000 * 24              # every spawn stage at its final value
    for r in range(a.rounds):
        ids = torch.arange(a.envs, device=env.device)
        if not a.flat:
            terrain.terrain_levels[ids] = torch.randint(0, terrain.terrain_origins.shape[0], (a.envs,), device=env.device)
            terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]
        obs, _ = env.reset()
        qpos = env.sim.data.qpos.cpu().numpy()
        if a.flat:
            types, levels = np.zeros(a.envs, int), np.zeros(a.envs, int)
        else:
            types = terrain.terrain_types.cpu().numpy()
            levels = terrain.terrain_levels.cpu().numpy()
            flag = obs["bc_info"][:, 0].cpu().numpy()
            flags_ok += int(np.sum((flag > 0.5) == (types != 0)))
        for i in range(a.envs):
            d.qpos[:] = qpos[i]
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            pen = 0.0
            for c in range(d.ncon):
                con = d.contact[c]
                if (con.geom1 in tgeoms) != (con.geom2 in tgeoms):
                    pen = max(pen, -con.dist)
            x, y, z = d.xpos[trunk]
            g = ground_under(x, y)
            R = d.xmat[trunk].reshape(3, 3)
            tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
            rows.append((r, i, names[types[i]], int(levels[i]), pen, None if g is None else z - g, tilt))
    env.close()

    L = [f"Rung 7 spawn check: {a.envs} envs x {a.rounds} resets, all terrain rows, every spawn stage live "
         f"(step counter {10_000 * 24}); penetration bar {PEN_FAIL * 1000:.0f} mm", ""]
    L.append("upright = trunk tilt < 30 deg at the reset (standing spawns); fallen = prone / face-down / side / crouch / head-under spawns")
    L.append(f"{'terrain':14s} {'spawn':8s} {'n':>5s} {'pen max mm':>10s} {'pen med mm':>10s} {'pen>5mm':>8s} {'trunk-ground min/med mm':>24s}")
    bad = 0
    for n in names:
        for kind, sel in (("upright", lambda t: t[6] < 30), ("fallen", lambda t: t[6] >= 30)):
            x = [t for t in rows if t[2] == n and sel(t)]
            if not x:
                continue
            pens = [t[4] for t in x]
            h = [t[5] for t in x if t[5] is not None]
            nb = sum(p > PEN_FAIL for p in pens)
            if kind == "upright":
                bad += nb
            L.append(f"{n:14s} {kind:8s} {len(x):>5d} {1000 * max(pens):>10.1f} {1000 * np.median(pens):>10.1f} {nb:>8d} "
                     f"{1000 * min(h) if h else float('nan'):>11.1f}/{1000 * np.median(h) if h else float('nan'):<11.1f}")
    worst = sorted(rows, key=lambda t: -t[4])[:5]
    L.append("")
    L.append("deepest 5: " + "; ".join(f"{t[2]} row {t[3]} tilt {t[6]:.0f} pen {1000 * t[4]:.1f} mm" for t in worst))
    if not a.flat:
        L.append(f"bc_info off-flat flag matches terrain column: {flags_ok}/{a.envs * a.rounds}")
    L.append(f"UPRIGHT SPAWNS ABOVE TERRAIN (> {PEN_FAIL * 1000:.0f} mm in = fail): {'PASS' if bad == 0 else f'FAIL ({bad})'}; "
             f"fallen spawns: compare penetration with the flat baseline (SPAWN_CHECK_flat_baseline.txt)")
    print("\n".join(L))
    open(a.out, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
