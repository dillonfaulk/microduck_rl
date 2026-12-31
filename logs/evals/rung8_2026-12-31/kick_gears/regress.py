"""Kick gears wiring (H1V3-MSG-71) regression. Plan in PLAN.md (committed with the code, before this ran).

  R1 Stage 1 chain 1.0 m seeds 100-109 (pass path)       vs logs/evals/rung8_2026-12-12/stage2_regression_stage1_1.0m/chain.json
  R2 Stage 2 scored seeds 100-119, Stage 2 switches        vs logs/evals/rung8_2026-12-12/stage2_scored_seeds100-119/loose.json
  R3 hard gear: 3b scored seeds 3400-3409 + 3550-3559 with the gear registry's ONNX and Mission(calib="armB"),
     NO env calibration                                     vs logs/evals/rung8_2026-12-30/stage3b_scored/goalie_1v1.json

  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 uv run python logs/evals/rung8_2026-12-31/kick_gears/regress.py
"""
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.chdir(REPO)
EV = os.path.join(REPO, "logs/evals")


def r1(ep):
    import rung8_chain as rc
    return rc.run((1.0, ep))


def r2(ep):
    import rung8_loose as rl
    return rl.run((ep, {"walk_cap": 0.20, "avoid_fallen": False, "freeze_spot": False}))


def r3(job):
    for k in ("KICK_AIM_OFFSET_DEG", "KICK_STANCE_SHIFT", "KICK_LATERAL_SHIFT"):
        assert k not in os.environ, k
    import kick_mission as km
    os.environ["STAGE3B_KICK"] = km.KICK_GEARS["hard"]["onnx"]
    sys.path.insert(0, os.path.join(REPO, "logs/evals/rung8_2026-12-27/stage3b"))
    import goalie_1v1 as g
    if not getattr(km.Mission, "_gear_patched", False):           # the harness builds Mission without calib: give it the shot gear's
        orig = km.Mission.__init__

        def init(self, *a, **k):
            k.setdefault("calib", km.KICK_GEARS[km.gear_for("shot")]["calib"])
            orig(self, *a, **k)
        km.Mission.__init__, km.Mission._gear_patched = init, True
    r = g.run(job)
    r.pop("pos_err_mm")
    return r


def same(a, b, keys):
    return all(json.dumps(a[k], sort_keys=True, default=str) == json.dumps(b[k], sort_keys=True, default=str) for k in keys)


if __name__ == "__main__":
    L = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(10, mp_context=ctx) as ex:
        n1 = list(ex.map(r1, range(100, 110)))
    o1 = {r["ep"]: r for r in json.load(open(os.path.join(EV, "rung8_2026-12-12/stage2_regression_stage1_1.0m/chain.json")))}
    s1 = sum(same(o1[r["ep"]], r, o1[r["ep"]].keys()) for r in n1)
    L.append(f"R1 Stage 1 chain 1.0 m seeds 100-109: {s1}/10 identical to the reported run on every recorded field")
    with ProcessPoolExecutor(10, mp_context=ctx) as ex:
        n2 = list(ex.map(r2, range(100, 120)))
    o2 = {r["ep"]: r for r in json.load(open(os.path.join(EV, "rung8_2026-12-12/stage2_scored_seeds100-119/loose.json")))}
    s2 = sum(same(o2[r["ep"]], r, o2[r["ep"]].keys()) for r in n2)
    L.append(f"R2 Stage 2 scored seeds 100-119: {s2}/20 identical to the reported run on every recorded field")
    jobs = [(0.8, s) for s in range(3400, 3410)] + [(1.2, s) for s in range(3550, 3560)]
    with ProcessPoolExecutor(10, mp_context=ctx) as ex:
        n3 = list(ex.map(r3, jobs))
    o3 = {(r["dist"], r["seed"]): r for r in json.load(open(os.path.join(EV, "rung8_2026-12-30/stage3b_scored/goalie_1v1.json")))}
    keys = [k for k in o3[(0.8, 3400)] if k not in ("pos_err_mm", "kick_policy")]
    s3 = sum(same(o3[(r["dist"], r["seed"])], r, keys) for r in n3)
    L.append(f"R3 hard gear (registry ONNX + Mission(calib='armB'), no env calibration) on 3b scored seeds 3400-3409 + "
             f"3550-3559: {s3}/20 identical to the scored battery on every field (kick_policy name excepted)")
    print("\n".join(L))
    open(os.path.join(HERE, "REGRESSION.txt"), "w").write("\n".join(L) + "\n")
