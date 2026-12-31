"""DiveSave measure-first (H1V3-MSG-71 item 3): replay the Stage 3b SCORED episodes (seeds 3400-3699, deterministic;
outcomes must equal the stored battery) and record, at the tick the ball crosses the goalie's line (GK_DEPTH in front of
the goal line, heading in): ball lateral, goalie trunk lateral, the gap, time since the kick, ball speed.
Descriptive analysis of the same episodes; no new claim, no tuning.

  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 uv run python logs/evals/rung8_2026-12-31/divesave_measure/reach_replay.py
"""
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
sys.path.insert(0, os.path.join(REPO, "logs/evals/rung8_2026-12-27/stage3b"))
os.chdir(REPO)
SCORED = os.path.join(REPO, "logs/evals/rung8_2026-12-30/stage3b_scored/goalie_1v1.json")


def job(j):
    os.environ["STAGE3B_KICK"] = "logs/evals/ballkick/armB_t050_eval_2026-12-29/onnx/armB_model_2624.onnx"
    os.environ["KICK_STANCE_SHIFT"], os.environ["KICK_AIM_OFFSET_DEG"] = "0", "-2.3"
    import goalie_1v1 as g
    st = {"prev": None, "cross": None, "kick_t": None}

    def hook(w, m, goal, zone):
        sh, gk = w.bodies
        bxy, bv = w.ball()
        if st["kick_t"] is None and m is not None and np.linalg.norm(bv) > g.BALL_STILL:
            st["kick_t"] = w.t
        a, lat = goal.to_frame(*bxy)
        line = -g.GK_DEPTH
        if st["cross"] is None and st["prev"] is not None and st["prev"][0] < line <= a:
            pa, pl = st["prev"]
            f = (line - pa) / (a - pa) if a != pa else 1.0
            blat = pl + f * (lat - pl)
            _, glat = goal.to_frame(*gk.pose()[0][:2])
            st["cross"] = {"t": round(w.t, 3), "ball_lat_mm": round(blat * 1000, 1), "goalie_lat_mm": round(glat * 1000, 1),
                           "gap_mm": round(abs(blat - glat) * 1000, 1), "ball_speed": round(float(np.linalg.norm(bv)), 3),
                           "since_kick_s": None if st["kick_t"] is None else round(w.t - st["kick_t"], 3)}
        st["prev"] = (a, lat)

    r = g.run(j, step_hook=hook)
    r.pop("pos_err_mm")
    return r, st["cross"]


if __name__ == "__main__":
    S = {(r["dist"], r["seed"]): r for r in json.load(open(SCORED))}
    jobs = [(0.8, s) for s in range(3400, 3550)] + [(1.2, s) for s in range(3550, 3700)]
    with ProcessPoolExecutor(15, mp_context=mp.get_context("spawn")) as ex:
        out = list(ex.map(job, jobs, chunksize=2))
    keys = [k for k in S[(0.8, 3400)] if k not in ("pos_err_mm", "kick_policy")]
    same = sum(all(json.dumps(S[(r["dist"], r["seed"])][k], default=str) == json.dumps(r[k], default=str) for k in keys) for r, _ in out)
    rows = [{**{k: r[k] for k in ("dist", "seed", "zone", "went_in", "save", "goalie_touch", "outcome", "lateral_mm")}, "cross": c}
            for r, c in out]
    json.dump(rows, open(os.path.join(HERE, "reach_replay.json"), "w"), indent=1)
    L = [f"Replay of the Stage 3b scored battery (arm B 2624, seeds 3400-3699): {same}/300 episodes identical to the stored battery",
         "At the goalie's line (0.10 m in front of the goal line): gap = |ball lateral - goalie trunk lateral|; a facing goalie "
         "blocks ball centres within +-95 mm (2026-12-21 blocking probe), so reach needed = gap - 95 mm", ""]
    for d in (0.8, 1.2):
        q = [x for x in rows if x["dist"] == d and x["cross"] is not None]
        goals = [x for x in q if x["went_in"]]
        need = np.array([x["cross"]["gap_mm"] - 95 for x in goals])
        t = np.array([x["cross"]["since_kick_s"] for x in goals if x["cross"]["since_kick_s"] is not None])
        sp = np.array([x["cross"]["ball_speed"] for x in goals])
        L.append(f"== {d} m: {len(goals)} goals crossing the goalie line (of {sum(x['went_in'] for x in rows if x['dist'] == d)} goals)")
        L.append(f"  reach needed beyond the standing block (mm): median {np.median(need):.0f}, p10 {np.percentile(need, 10):.0f}, "
                 f"p90 {np.percentile(need, 90):.0f}, max {need.max():.0f}")
        for R in (50, 100, 150, 200, 250, 300):
            L.append(f"    goals within +{R} mm of extra reach: {(need <= R).sum()}/{len(goals)}")
        L.append(f"  time from kick to the goalie line (s): median {np.median(t):.2f}, p10 {np.percentile(t, 10):.2f}, p90 {np.percentile(t, 90):.2f}")
        L.append(f"  ball speed at the goalie line (m/s): median {np.median(sp):.2f}, p10 {np.percentile(sp, 10):.2f}, p90 {np.percentile(sp, 90):.2f}")
        for z in ("left", "right"):
            gz = [x["cross"]["gap_mm"] - 95 for x in goals if x["zone"] == z]
            L.append(f"  {z}-zone goals: {len(gz)}, reach needed median {np.median(gz):.0f} mm")
    print("\n".join(L))
    open(os.path.join(HERE, "REACH.txt"), "w").write("\n".join(L) + "\n")
