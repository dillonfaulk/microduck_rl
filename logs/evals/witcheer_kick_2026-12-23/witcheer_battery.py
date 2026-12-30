"""witcheer kick-right standalone baseline (2026-12-23). Plan: PLAN.md (committed before this ran).

Harness: scripts/kick_battery.py's KickSim, scene allcollisions_ball, MICRODUCK_NECK_CLIP=1. Mission-shaped episode:
VelStand 4250 stands 1.5 s, ball placed at the offset under test (settled yaw frame), kick hard-swapped in, VelStand
takes back over after the kick's design hold (witcheer 1.0 s, ours 2.0 s), 5 s from the swap-in.

  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 uv run python logs/evals/witcheer_kick_2026-12-23/witcheer_battery.py

Viewer (added 2026-12-24; watch only, scores nothing; no PRIME prefix). Plays --reps episodes back to back from --seed:
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python logs/evals/witcheer_kick_2026-12-23/witcheer_battery.py --viewer --pol witcheer --seed 1000
  --pol witcheer | v3 | v2    --cell A (standard spot, default) | B --dx MM --dy MM | C --heading DEG | D (no ball)
"""
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
POL = {
    "witcheer": ("external/witcheer_kick_right/policy.onnx", 1.0),
    "v3 right": ("logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/v3_right_ft_model_1875.onnx", 2.0),
    "v2 right": ("logs/rsl_rl/ball_kick_v2_right/2026-11-13_18-51-32_v2_right_chunk1/2026-11-13_18-51-32_v2_right_chunk1_model_1250.onnx", 2.0),
}
VELSTAND = "logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx"
PRESTAND_S, EPISODE_S = 1.5, 5.0
_C = {}


def sim_for(name):
    if _C.get("name") != name:
        import contextlib, io
        import onnxruntime as ort
        import kick_battery as kb
        with contextlib.redirect_stdout(io.StringIO()):
            sim = kb.KickSim(os.path.join(REPO, POL[name][0]), os.path.join(REPO, kb.SCENES["allcollisions_ball"]))
        _C.update(name=name, sim=sim, vel=ort.InferenceSession(os.path.join(REPO, VELSTAND)), kb=kb)
    return _C["sim"], _C["vel"], _C["kb"]


def episode(job, step_hook=None):
    name, cell, param, seed = job
    sim, vel, kb = sim_for(name)
    hold = POL[name][1]
    rng = np.random.default_rng(seed)
    sim.reset_episode(rng, foot="right")
    sim.policy.ort_session = vel
    while sim.t < PRESTAND_S - 1e-9:
        sim.step()
        if step_hook is not None:
            step_hook(sim, "pre-stand (VelStand)")
    (_, _, yaw), _, _ = sim.pose()
    ox, oy = kb.BALL_OFFSET_X, -kb.BALL_OFFSET_ABS_Y
    if cell == "A":
        off = (ox + rng.uniform(-kb.BALL_NOISE, kb.BALL_NOISE), oy + rng.uniform(-kb.BALL_NOISE, kb.BALL_NOISE))
    elif cell == "B":
        off = (ox + param[0], oy + param[1])
    elif cell == "C":
        a = math.radians(param)
        off = (math.cos(a) * ox - math.sin(a) * oy, math.sin(a) * ox + math.cos(a) * oy)
    else:                                   # D: no ball at the toe
        off = (1.5, 0.0)
    sim.place_ball(off, yaw)
    sim.policy.ort_session = sim.kick_session
    sim.t = 0.0
    b0, _ = sim.ball()
    kdir = np.array([math.cos(yaw), math.sin(yaw)])
    peak, contact, fell_t, swapped, at = 0.0, None, None, False, {}
    while sim.t < EPISODE_S - 1e-9:
        if not swapped and sim.t >= hold - 1e-9:
            sim.policy.ort_session = vel
            sim.set_twist((0.0, 0.0, 0.0))
            swapped = True
        sim.step()
        bxy, bv = sim.ball()
        peak = max(peak, float(bv @ kdir))
        if step_hook is not None:
            step_hook(sim, f"{'VelStand (hand-back)' if swapped else name + ' kick'}  ball {np.linalg.norm(bv):.2f} m/s  peak {peak:.2f}")
        if contact is None and np.linalg.norm(bv) > kb.MOVED:
            contact = sim.t
        for T in (1.0, 2.0):
            if T not in at and sim.t >= T - 1e-9:
                at[T] = float((bxy - b0) @ kdir)
        _, tilt, z = sim.pose()
        if fell_t is None and (tilt > kb.FALL_TILT_DEG or z < kb.FALL_Z):
            fell_t = sim.t
    b1, _ = sim.ball()
    d = b1 - b0
    fwd, lat = float(d @ kdir), float(d @ np.array([-kdir[1], kdir[0]]))
    _, tilt, z = sim.pose()
    kicked = contact is not None and peak > 0.05 and cell != "D"
    return {"pol": name, "cell": cell, "param": param, "seed": seed, "kicked": kicked, "contact_t": contact,
            "peak": round(peak, 3), "travel_1s": round(at.get(1.0, 0), 3), "travel_2s": round(at.get(2.0, 0), 3),
            "travel_5s": round(fwd, 3), "dir_err_deg": round(math.degrees(math.atan2(lat, fwd)), 1) if math.hypot(fwd, lat) > 0.02 else None,
            "fell_t": fell_t, "fell_phase": None if fell_t is None else ("kick" if fell_t < hold else "velstand"),
            "standing_end": tilt < kb.UP_TILT_DEG and z > kb.UP_Z, "end_tilt": round(tilt, 1)}


def jobs():
    J = []
    for name in POL:
        J += [(name, "A", None, 1000 + k) for k in range(50)]
        s = 1100
        for x in (-0.030, -0.015, 0.0, 0.015, 0.030):
            for y in (-0.030, -0.015, 0.0, 0.015, 0.030):
                J += [(name, "B", (x, y), s + k) for k in range(10)]
                s += 10
        s = 1400
        for a in (-20, -10, -5, 5, 10, 20):
            J += [(name, "C", a, s + k) for k in range(10)]
            s += 10
        J += [(name, "D", None, 1500 + k) for k in range(20)]
    return J


def med(v):
    return f"{np.median(v):.2f}" if len(v) else "-"


def line(q):
    k = [r for r in q if r["kicked"]]
    de = [abs(r["dir_err_deg"]) for r in k if r["dir_err_deg"] is not None]
    ds = [r["dir_err_deg"] for r in k if r["dir_err_deg"] is not None]
    fk = sum(r["fell_phase"] == "kick" for r in q)
    fv = sum(r["fell_phase"] == "velstand" for r in q)
    return (f"kicked {len(k)}/{len(q)}; standing at 5 s {sum(r['standing_end'] for r in q)}/{len(q)}; falls {fk} in the kick + {fv} after hand-back; "
            f"travel 1 s {med([r['travel_1s'] for r in k])} / 2 s {med([r['travel_2s'] for r in k])} / 5 s {med([r['travel_5s'] for r in k])} m; "
            f"peak {med([r['peak'] for r in k])} m/s; dir err signed {med(ds)} deg, |dir| median {med(de)} p90 "
            f"{(f'{np.percentile(de, 90):.1f}' if de else '-')}; contact {med([r['contact_t'] for r in k if r['contact_t'] is not None])} s")


def viewer(a):
    import time
    import mujoco
    import mujoco.viewer
    name = {"witcheer": "witcheer", "v3": "v3 right", "v2": "v2 right"}[a.pol]
    param = {"A": None, "B": (a.dx / 1000, a.dy / 1000), "C": a.heading, "D": None}[a.cell]
    sim, _, _ = sim_for(name)
    with mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.0, -30, 135
        st = {"last": time.time()}
        for k in range(a.reps):
            seed = a.seed + k

            def hook(s, phase):
                if not v.is_running():
                    raise SystemExit
                bxy, _ = s.ball()
                v.cam.lookat[:] = [bxy[0], bxy[1], 0.05] if "pre-stand" not in phase else [s.data.qpos[s.qa], s.data.qpos[s.qa + 1], 0.1]
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             f"{name}  cell {a.cell}  seed {seed}  t {s.t:4.1f}s", phase))
                v.sync()
                dt = 0.02 / a.speed - (time.time() - st["last"])
                if dt > 0:
                    time.sleep(dt)
                st["last"] = time.time()

            r = episode((name, a.cell, param, seed), step_hook=hook)
            print(f"seed {seed}: kicked {r['kicked']}  peak {r['peak']} m/s  travel 1/2/5 s {r['travel_1s']}/{r['travel_2s']}/{r['travel_5s']} m  "
                  f"dir {r['dir_err_deg']} deg  fell {r['fell_t']}  standing at end {r['standing_end']}")
            time.sleep(1.0)
    from viewer_close import wait_viewer_closed   # join the viewer thread: no GLFW warning at exit
    wait_viewer_closed(v)


if __name__ == "__main__":
    if "--viewer" in sys.argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--viewer", action="store_true")
        ap.add_argument("--pol", default="witcheer", choices=["witcheer", "v3", "v2"])
        ap.add_argument("--cell", default="A", choices=["A", "B", "C", "D"])
        ap.add_argument("--dx", type=float, default=0.0, help="cell B forward offset, mm")
        ap.add_argument("--dy", type=float, default=0.0, help="cell B sideways offset, mm (+ = toward the left foot)")
        ap.add_argument("--heading", type=float, default=0.0, help="cell C heading offset, deg")
        ap.add_argument("--seed", type=int, default=1000)
        ap.add_argument("--reps", type=int, default=3)
        ap.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = half speed)")
        viewer(ap.parse_args())
        sys.exit(0)
    J = jobs()
    order = sorted(range(len(J)), key=lambda i: J[i][0])            # group by policy so each worker loads few models
    with ProcessPoolExecutor(15, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(episode, [J[i] for i in order], chunksize=8))
    R = [None] * len(J)
    for i, r in zip(order, res):
        R[i] = r
    L = ["witcheer kick-right standalone baseline vs our right kicks (KickSim, allcollisions_ball, VelStand 1.5 s pre-stand, "
         "hand-back at the kick's design hold: witcheer 1.0 s, ours 2.0 s; 5 s from the swap-in; neck clip on)"]
    for name in POL:
        L += ["", f"== {name} ({POL[name][0].split('/')[-1]})"]
        L.append(f"  A standard (50): " + line([r for r in R if r["pol"] == name and r["cell"] == "A"]))
        b = [r for r in R if r["pol"] == name and r["cell"] == "B"]
        L.append(f"  B placement sweep, all 250: " + line(b))
        L.append("    kicked-and-standing per cell (rows: forward x -30..+30 mm, columns: sideways y -30..+30 mm, toward the left foot = +):")
        for x in (-0.030, -0.015, 0.0, 0.015, 0.030):
            row = []
            for y in (-0.030, -0.015, 0.0, 0.015, 0.030):
                q = [r for r in b if r["param"] == (x, y) or tuple(r["param"]) == (x, y)]
                row.append(f"{sum(r['kicked'] and r['standing_end'] for r in q):2d}/{len(q)} "
                           f"{med([r['travel_2s'] for r in q if r['kicked']]):>4s}m {med([r['dir_err_deg'] for r in q if r['kicked'] and r['dir_err_deg'] is not None]):>5s}d")
            L.append(f"    x {x * 1000:+4.0f}: " + " | ".join(row))
        for a in (-20, -10, -5, 5, 10, 20):
            L.append(f"  C heading {a:+3d} deg (10): " + line([r for r in R if r["pol"] == name and r["cell"] == "C" and r["param"] == a]))
        L.append(f"  D no ball at the toe (20): falls {sum(r['fell_t'] is not None for r in R if r['pol'] == name and r['cell'] == 'D')}, "
                 f"standing at 5 s {sum(r['standing_end'] for r in R if r['pol'] == name and r['cell'] == 'D')}/20")
    print("\n".join(L))
    open(os.path.join(HERE, "BASELINE.txt"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.join(HERE, "baseline.json"), "w"), default=str)
