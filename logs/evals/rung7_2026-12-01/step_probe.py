"""Rung 7 pre-flight probe (2026-12-01): can flat VelStand 4250 walk up / down a single step today?

CPU MuJoCo + BAM, 1-step delay, training solver (goto_point.DuckSim). No training.
  flat      : swing-foot apex (foot-site rise above its standing height) while walking at vx.
  up   h mm : a full-width step face at x = STEP_X; duck starts at x=0 and walks forward 6 s.
  down h mm : duck starts on a platform of height h that ends at x = STEP_X, walks off.
Per episode: success (trunk past STEP_X + 0.25 with both feet on the far level, upright), fall
(tilt > 45 or trunk < 0.06 above the local floor), stall (trunk never passes STEP_X + 0.05),
toe stubs (foot geom touching the step's vertical face), peak spin, heading change.

usage (repo root): env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python logs/evals/rung7_2026-12-01/step_probe.py [--n 10]
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
ROBOT_DIR = os.path.join(REPO, "src/mjlab_microduck/robot/microduck")
VELSTAND = os.path.join(REPO, "logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx")
STEP_X = 0.20
FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")


def scene(kind, h):
    """Write a probe scene next to the robot XML (include paths are relative); returns its path."""
    src = open(os.path.join(ROBOT_DIR, "scene_allcollisions.xml")).read()
    if kind == "up":
        box = f'<geom name="step" type="box" size="1.0 2.0 {h / 2}" pos="{STEP_X + 1.0} 0 {h / 2}" rgba="0.8 0.6 0.3 1"/>'
    elif kind == "down":
        box = f'<geom name="step" type="box" size="1.0 2.0 {h / 2}" pos="{STEP_X - 1.0} 0 {h / 2}" rgba="0.8 0.6 0.3 1"/>'
    else:
        box = ""
    path = os.path.join(ROBOT_DIR, f"_probe_{kind}_{int(round(h * 1000))}.xml")
    open(path, "w").write(src.replace('type="plane" material="groundplane" />',
                                      'type="plane" material="groundplane" />' + box))
    return path


_G = {}


def _sim(path):
    if _G.get("path") != path:
        import contextlib, io
        import mujoco
        with contextlib.redirect_stdout(io.StringIO()):
            import goto_point as gp
            sim = gp.DuckSim(VELSTAND, scene=path)
        m = sim.model
        _G.update(path=path, sim=sim, mj=mujoco,
                  sites=[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("left_foot", "right_foot")],
                  feet={mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in FOOT_GEOMS},
                  step=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "step"))
    return _G


def run(job):
    kind, h, ep, vx = job
    rng = np.random.default_rng(1000 * ep + int(h * 1000) + (0 if kind == "up" else 500))
    G = _sim(scene(kind, h))
    sim, mj = G["sim"], G["mj"]
    x0 = rng.uniform(-0.05, 0.0)
    yaw0 = math.radians(rng.uniform(-5, 5))
    sim.reset(x0, 0.0, yaw0)
    if kind == "down":
        sim.data.qpos[sim.qa + 2] += h
        mj.mj_forward(sim.model, sim.data)
    sim.set_twist((0.0, 0.0, 0.0))
    while sim.t < 1.5 - 1e-9:                                   # stand first, as the soccer stack does
        sim.step()
    base = [float(sim.data.site_xpos[s][2]) for s in G["sites"]]
    sim.set_twist((vx, 0.0, 0.0))
    t_walk, secs = sim.t, 6.0
    apex, cur, stubs, spin, fell, passed = [], [0.0, 0.0], 0, 0.0, None, False
    while sim.t - t_walk < secs - 1e-9:
        sim.step()
        d = sim.data
        for i, s in enumerate(G["sites"]):
            z = float(d.site_xpos[s][2])
            fx = float(d.site_xpos[s][0])
            floor = h if ((kind == "up" and fx > STEP_X) or (kind == "down" and fx < STEP_X)) else 0.0
            rise = z - (base[i] - (h if kind == "down" else 0.0)) - floor
            if rise > 0.002:
                cur[i] = max(cur[i], rise)
            elif cur[i] > 0:
                apex.append(cur[i])
                cur[i] = 0.0
        if G["step"] >= 0:
            for c in range(d.ncon):
                con = d.contact[c]
                pair = {con.geom1, con.geom2}
                if G["step"] in pair and pair & G["feet"] and abs(con.frame[0]) > 0.7:   # normal along x = the face
                    stubs += 1
        spin = max(spin, float(np.linalg.norm(d.qvel[sim.va + 3:sim.va + 6])))
        (x, _, _), tilt, z = sim.pose()
        local = h if ((kind == "up" and x > STEP_X) or (kind == "down" and x < STEP_X)) else 0.0
        passed = passed or x > STEP_X + 0.05
        if tilt > 45 or z - local < 0.06:
            fell = round(sim.t - t_walk, 2)
            break
    (x, _, yaw), tilt, _ = sim.pose()
    fz = [float(sim.data.site_xpos[s][2]) for s in G["sites"]]
    fxs = [float(sim.data.site_xpos[s][0]) for s in G["sites"]]
    far = all(fx > STEP_X + 0.02 for fx in fxs)
    ok = fell is None and x > STEP_X + 0.25 and far and tilt < 25
    dyaw = math.degrees((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
    return {"kind": kind, "h_mm": round(h * 1000), "ep": ep, "vx": vx, "success": ok, "fell_t": fell,
            "stalled": not passed and fell is None, "stub_ticks": stubs, "spin_peak": round(spin, 2),
            "dyaw_deg": round(dyaw, 1), "x_end": round(x, 3),
            "apex_mm": round(1000 * float(np.median(apex)), 1) if apex else None,
            "apex_p90_mm": round(1000 * float(np.percentile(apex, 90)), 1) if apex else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    H = (0.005, 0.010, 0.015, 0.020, 0.030)
    jobs = [("flat", 0.0, ep, vx) for vx in (0.15, 0.2, 0.3) for ep in range(a.n)]
    jobs += [(k, h, ep, 0.2) for k in ("up", "down") for h in H for ep in range(a.n)]
    with Pool(a.workers) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    for f in os.listdir(ROBOT_DIR):
        if f.startswith("_probe_"):
            os.remove(os.path.join(ROBOT_DIR, f))
    out = os.path.dirname(os.path.abspath(__file__))
    L = ["VelStand 4250 (flat-trained) step probe: stand 1.5 s, then walk 6 s; CPU MuJoCo + BAM", ""]
    for vx in (0.15, 0.2, 0.3):
        r = [x for x in rows if x["kind"] == "flat" and x["vx"] == vx]
        ap_ = [x['apex_mm'] for x in r if x['apex_mm'] is not None]
        p9_ = [x['apex_p90_mm'] for x in r if x['apex_p90_mm'] is not None]
        L.append(f"flat vx {vx}: swing apex median {np.median(ap_):.1f} mm, p90 {np.median(p9_):.1f} mm "
                 f"(n {len(ap_)}/{len(r)}), falls {sum(x['fell_t'] is not None for x in r)}/{len(r)}")
    L.append("")
    L.append(f"{'row':10s} {'success':>8s} {'falls':>6s} {'stalled':>8s} {'stubs med':>10s} {'spin max':>9s} {'|dyaw| med':>10s} {'apex med':>9s}")
    for k in ("up", "down"):
        for h in H:
            r = [x for x in rows if x["kind"] == k and x["h_mm"] == round(h * 1000)]
            L.append(f"{k + ' ' + str(round(h * 1000)) + ' mm':10s} {sum(x['success'] for x in r):>4d}/{len(r):<3d} "
                     f"{sum(x['fell_t'] is not None for x in r):>6d} {sum(x['stalled'] for x in r):>8d} "
                     f"{np.median([x['stub_ticks'] for x in r]):>10.0f} {max(x['spin_peak'] for x in r):>9.1f} "
                     f"{np.median([abs(x['dyaw_deg']) for x in r]):>10.1f} {np.median([x['apex_mm'] or 0 for x in r]):>9.1f}")
    print("\n".join(L))
    open(os.path.join(out, "STEP_PROBE.txt"), "w").write("\n".join(L) + "\n")
    import json
    json.dump(rows, open(os.path.join(out, "step_probe.json"), "w"), indent=1)
