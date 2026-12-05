"""Rung 7 heading probe (2026-12-04): straight-walk yaw rate with DECORRELATED starts, CPU MuJoCo + BAM.

Why: terrain_battery's flat rows vary only the start yaw (+-5 deg) and x (<=5 cm) in a deterministic sim, so
its 20 episodes per condition are close to ONE rollout repeated (20/20 same sign can be one sample), and the
warp tool counted only 3-12 of 20 envs. Here every episode also gets: joint start noise (N(0, 0.03) rad on
every joint), a random stand time 1.0-3.0 s before walking (different gait phase at the walk command), and
a gyro bias (+-0.03 rad/s). Yaw rate = mean body wz over walk seconds 2-8 (rad/s).

usage: env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python logs/evals/rung7_2026-12-01/heading_probe.py \
          name=onnx [name=onnx ...] [--n 40]
"""
import argparse
import contextlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
_C = {}


def run(job):
    onnx, vx, ep = job
    if _C.get("onnx") != onnx:
        with contextlib.redirect_stdout(io.StringIO()):
            import goto_point as gp
            sim = gp.DuckSim(onnx)
        _C.update(onnx=onnx, sim=sim, raw=sim.policy.get_base_ang_vel)
    sim, raw = _C["sim"], _C["raw"]
    import mujoco
    rng = np.random.default_rng(100_003 * ep + int(vx * 1000))
    bias = rng.uniform(-0.03, 0.03, 3).astype(np.float32)
    sim.policy.get_base_ang_vel = lambda: raw() + bias
    sim.reset(0.0, 0.0, rng.uniform(-np.pi, np.pi))
    for q in sim.policy.joint_qpos_indices:
        sim.data.qpos[q] += rng.normal(0, 0.03)
    mujoco.mj_forward(sim.model, sim.data)
    stand = rng.uniform(1.0, 3.0)
    sim.set_twist((0.0, 0.0, 0.0))
    while sim.t < stand:
        sim.step()
    sim.set_twist((vx, 0.0, 0.0))
    t0, w, fell = sim.t, [], False
    while sim.t - t0 < 8.0:
        sim.step()
        _, tilt, _ = sim.pose()
        if tilt > 45:
            fell = True
            break
        if sim.t - t0 >= 2.0:
            w.append(float(sim.data.qvel[sim.va + 5]))
    return {"vx": vx, "ep": ep, "fell": fell, "wz": float(np.mean(w)) if w and not fell else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pols", nargs="+")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "HEADING_PROBE.txt"))
    ap.add_argument("--json", default=None, help="also write {name: {vx: median wz}} here")
    a = ap.parse_args()
    L = [f"Straight-walk yaw rate (rad/s, mean over walk 2-8 s), {a.n} decorrelated episodes per row "
         f"(joint noise 0.03 rad, stand 1-3 s, random start yaw, gyro bias +-0.03); deg/6s = 6 s of that rate", ""]
    L.append(f"{'policy':14s} {'vx':>4s} {'median':>8s} {'IQR':>17s} {'left/right':>10s} {'|med| deg/6s':>12s} {'falls':>5s}")
    med = {}
    for spec in a.pols:
        name, onnx = spec.split("=", 1)
        onnx = os.path.abspath(onnx)
        jobs = [(onnx, vx, ep) for vx in (0.2, 0.3) for ep in range(a.n)]
        with ProcessPoolExecutor(12, mp_context=mp.get_context("spawn")) as ex:
            rows = list(ex.map(run, jobs, chunksize=4))
        for vx in (0.2, 0.3):
            w = np.array([r["wz"] for r in rows if r["vx"] == vx and r["wz"] is not None])
            q1, q3 = np.percentile(w, [25, 75])
            med.setdefault(name, {})[str(vx)] = float(np.median(w))
            L.append(f"{name:14s} {vx:>4.1f} {np.median(w):>+8.3f}   [{q1:+.3f}, {q3:+.3f}] {int((w > 0).sum()):>4d}/{int((w < 0).sum()):<5d} "
                     f"{abs(np.degrees(np.median(w)) * 6):>12.1f} {sum(r['fell'] for r in rows if r['vx'] == vx):>5d}")
        print(L[-2]); print(L[-1], flush=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    if a.json:
        import json
        json.dump(med, open(a.json, "w"))
    print("\n".join(L))
