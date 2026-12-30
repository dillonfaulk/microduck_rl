"""Rung 8 Stage 3a: triple goal, no defenders (2026-12-23). Plan: PLAN.md (committed before the scored run).

GoalKick's ground-truth mission (kick_mission.Mission: navigate, PrecisionStep v2, BallKick v3 right --calib v3, VelStand
4250 + neck clip) shooting at the triple goal (goal_triple.xml). Per run: duck at the origin (random yaw), ball 1.0-1.8 m
away (random bearing), the goal placed goal_dist past the ball on the ball->goal-centre line at one of GoalKick's
approach angles (0, +-45, +-90 deg, cycled), the kick aimed at the CHOSEN zone's centre (triple_goal.aim_point). Scored by
soccer_referee.GoalReferee on the outer posts (670 mm mouth); zone from the crossing lateral.

  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 uv run python logs/evals/rung8_2026-12-23/stage3a/triple_goal_battery.py \
      [--seed-base 3000] [--n 50] [--dists 0.8,1.2] [--zones left,centre,right]
  ... --viewer --dist 0.8 --zone left --seed 0          (watch one run; no PRIME prefix)
"""
import argparse
import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
KICK = os.environ.get("STAGE3A_KICK", "logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/v3_right_ft_model_1875.onnx")   # override: arm B eval (2026-12-29)
PRECISION = "logs/rsl_rl/precision_step_v2/2026-11-13_16-23-21_v2_chunk1/2026-11-13_16-23-21_v2_chunk1_model_2500.onnx"
TIMEOUT_S = 90.0
_C = {}


def setup():
    if "sim" not in _C:
        import onnxruntime as ort
        import kick_mission as km
        import triple_goal as tg
        with contextlib.redirect_stdout(io.StringIO()):
            sim = km.KickSim(km.DEFAULT_VELSTAND, os.path.join(REPO, km.SCENES["allcollisions_ball_goal3"]))
        sim.reset(0, 0, 0)
        km.set_feet(sim, "right")
        km.setup_goal(sim, name="goal_t")
        km.apply_calibration("v3")
        m = sim.model
        ghosts = {m.geom("goal_t_ghost_left").id, m.geom("goal_t_ghost_right").id}
        _C.update(sim=sim, km=km, tg=tg, ghosts=ghosts, kick=ort.InferenceSession(os.path.join(REPO, KICK)),
                  prec=ort.InferenceSession(os.path.join(REPO, PRECISION)))
    return _C


def run(job, step_hook=None):
    dist, zone, seed = job
    C = setup()
    sim, km, tg = C["sim"], C["km"], C["tg"]
    from goto_point import RunLog
    rng = np.random.default_rng(seed)
    sim.reset(0.0, 0.0, rng.uniform(-math.pi, math.pi))
    sim.policy.ort_session = sim.policy.walking_session
    bd, bb = rng.uniform(1.0, 1.8), rng.uniform(-math.pi, math.pi)
    approach = km.GOAL_APPROACH_DEG[seed % len(km.GOAL_APPROACH_DEG)]
    ball = (bd * math.cos(bb), bd * math.sin(bb))
    kc = km.wrap_angle(bb + math.radians(approach))                 # ball -> goal-centre line
    goal = km.place_goal(sim, (ball[0] + dist * math.cos(kc), ball[1] + dist * math.sin(kc)), kc)
    ax, ay = tg.aim_point(goal, zone)
    kh = math.atan2(ay - ball[1], ax - ball[0])                     # aimed at the chosen zone's centre
    sim.data.qpos[sim.bqa:sim.bqa + 7] = [*ball, 0.035, 1, 0, 0, 0]
    sim.data.qvel[sim.bva:sim.bva + 6] = 0
    import mujoco
    mujoco.mj_forward(sim.model, sim.data)
    m = km.Mission(sim, C["kick"], kh, RunLog(echo=False), foot="right", precision_session=C["prec"], goal=goal)
    ghost_contacts, ghost_pass = 0, False
    gpos = [sim.data.geom_xpos[g][:2].copy() for g in C["ghosts"]]
    while m.state not in ("DONE", "OVER") and sim.t < TIMEOUT_S:
        sim.set_twist(m.tick())
        sim.step()
        for c in range(sim.data.ncon):
            g = {int(sim.data.contact[c].geom1), int(sim.data.contact[c].geom2)}
            ghost_contacts += bool(g & C["ghosts"])
        bxy, _ = sim.ball()
        ghost_pass = ghost_pass or any(np.linalg.norm(bxy - p) < 0.045 for p in gpos)   # ball overlapped a ghost post
        if step_hook is not None:
            step_hook(sim, m, goal, (ax, ay))
    if m.state != "DONE":
        sim.policy.ort_session = m.walk_session
        m.result["timeout_in"] = m.state
    r = m.result
    lat = r.get("goal_lateral_mm")
    scored_zone = tg.zone_of(lat / 1000) if (r.get("goal_outcome") == "goal" and lat is not None) else None
    return {"dist": dist, "zone": zone, "seed": seed, "approach_deg": approach, "ball_dist_m": round(bd, 2),
            "outcome": r.get("goal_outcome"), "lateral_mm": lat, "scored_zone": scored_zone,
            "in_chosen_zone": scored_zone == zone, "kicked": (r.get("peak_ball_fwd") or 0) > 0.05,
            "aborted": r.get("aborted") or r.get("timeout_in"), "falls": r.get("falls", 0), "post_hit": r.get("goal_post_hit"),
            "duck_post": bool(r.get("duck_post_contact")), "t_line": r.get("goal_t_line_s"), "peak": r.get("peak_ball_fwd"),
            "ghost_contacts": ghost_contacts, "ball_through_ghost": ghost_pass,
            "aim_lat_mm": round(tg.ZONE_AIM[zone] * 1000)}


def summarize(R, dists, zones):
    L = []
    for d in dists:
        q = [r for r in R if r["dist"] == d]
        ok = sum(r["in_chosen_zone"] for r in q)
        L += ["", f"== goal {d} m past the ball: {len(q)} shots" + (f"  -> BAR (locked): >= 90% in the chosen zone: {ok}/{len(q)} = "
              f"{100 * ok / len(q):.1f}% {'MET' if ok >= 0.9 * len(q) else 'NOT MET'}" if d == 0.8 else f"  (reported, no bar): {ok}/{len(q)} in the chosen zone")]
        for z in zones:
            s = [r for r in q if r["zone"] == z]
            if not s:
                continue
            oc = {o: sum(r["outcome"] == o for r in s) for o in ("goal", "post", "miss", "no_cross", None)}
            wz = {w: sum(r["scored_zone"] == w for r in s) for w in zones}
            off = [r["lateral_mm"] - r["aim_lat_mm"] for r in s if r["lateral_mm"] is not None]
            L.append(f"  aim {z:6s}: in chosen zone {sum(r['in_chosen_zone'] for r in s)}/{len(s)}; goals {oc['goal']} (zones L/C/R "
                     f"{wz['left']}/{wz['centre']}/{wz['right']}), posts {oc['post']}, misses {oc['miss']}, short {oc['no_cross']}, "
                     f"no result {oc[None]}; crossing offset from the aim point median {np.median(off) if off else float('nan'):+.0f} mm "
                     f"[p10 {np.percentile(off, 10) if off else float('nan'):+.0f}, p90 {np.percentile(off, 90) if off else float('nan'):+.0f}]; "
                     f"aborted {sum(bool(r['aborted']) for r in s)}, falls {sum(r['falls'] for r in s)}, duck hit a post {sum(r['duck_post'] for r in s)}")
    a = [r for r in R]
    L += ["", f"GHOST POSTS (BAR, locked: 0 ball contacts): contacts with a ghost post {sum(r['ghost_contacts'] for r in a)} over {len(a)} shots; "
          f"shots whose ball passed through a ghost post's footprint {sum(r['ball_through_ghost'] for r in a)} (phasing exercised)"]
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=3000)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--dists", default="0.8,1.2")
    ap.add_argument("--zones", default="left,centre,right")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--dist", type=float, default=0.8)
    ap.add_argument("--zone", default="left")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.viewer:
        import time
        import mujoco
        import mujoco.viewer
        C = setup()
        sim = C["sim"]
        with mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False) as v:
            v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.2, -40, 90
            v.opt.geomgroup[1] = 1
            st = {"last": time.time()}

            def hook(s, m, goal, aim):
                if not v.is_running():
                    raise SystemExit
                bxy, _ = s.ball()
                v.cam.lookat[:] = [(bxy[0] + goal.cx) / 2, (bxy[1] + goal.cy) / 2, 0.05]
                v.user_scn.ngeom = 0
                mujoco.mjv_initGeom(v.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.03, 0.03, 0.0008]),
                                    np.array([aim[0], aim[1], 0.001]), np.eye(3).flatten(), np.array([0.1, 0.9, 0.2, 0.7], np.float32))
                v.user_scn.ngeom = 1
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             f"t {s.t:5.1f}s  aim {a.zone}  {m.state}", ""))
                v.sync()
                dt = 0.02 - (time.time() - st["last"])
                if dt > 0:
                    time.sleep(dt)
                st["last"] = time.time()
            print(json.dumps(run((a.dist, a.zone, a.seed), step_hook=hook)))
        from viewer_close import wait_viewer_closed   # join the viewer thread: no GLFW warning at exit
        wait_viewer_closed(v)
        sys.exit(0)
    dists = [float(x) for x in a.dists.split(",")]
    zones = a.zones.split(",")
    jobs, s = [], a.seed_base
    for d in dists:
        for z in zones:
            jobs += [(d, z, s + k) for k in range(a.n)]
            s += a.n
    with ProcessPoolExecutor(15, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(run, jobs, chunksize=2))
    L = [f"Rung 8 Stage 3a triple goal (670 mm mouth, ghost inner posts), no defenders: BallKick v3 right --calib v3, PrecisionStep v2, "
         f"VelStand 4250 + neck clip, ground truth; seeds {a.seed_base}..{s - 1}; approach angles cycled 0/+-45/+-90"] + summarize(R, dists, zones)
    print("\n".join(L))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "TRIPLE_GOAL.txt"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.join(a.out, "triple_goal.json"), "w"), default=str)
