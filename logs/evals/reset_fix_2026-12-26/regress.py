"""Reset fix R1: order-independence. Each episode run back-to-back on one warm sim (two orders) and alone on a fresh
sim; every result dict must be identical. Plan: PLAN.md (committed first).

  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 uv run python logs/evals/reset_fix_2026-12-26/regress.py [kick|goal3|loose|chain]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "logs/evals/witcheer_kick_2026-12-23"))
sys.path.insert(0, os.path.join(REPO, "logs/evals/rung8_2026-12-23/stage3a"))
os.chdir(REPO)


def harness(name):
    if name == "kick":
        import witcheer_battery as wb
        jobs = [(p, c, prm, s) for p in ("witcheer", "v3 right")
                for c, prm, s in [("A", None, 1000), ("A", None, 1001), ("A", None, 1002), ("A", None, 1003),
                                  ("B", (0.015, -0.015), 1100), ("C", 10, 1400), ("D", None, 1500)]]
        return jobs, wb.episode, wb._C.clear
    if name == "goal3":
        import triple_goal_battery as tgb
        return [(0.8, "left", 3000), (0.8, "centre", 3001), (1.2, "right", 3002), (0.8, "right", 3003)], tgb.run, tgb._C.clear
    if name == "loose":
        import rung8_chain as rc
        import rung8_loose as rl
        kw = {"walk_cap": 0.20, "avoid_fallen": False, "freeze_spot": False}
        return [(ep, kw) for ep in (100, 101, 102)], rl.run, rc._W.clear
    if name == "chain":
        import rung8_chain as rc
        return [(1.0, 100), (1.0, 101)], rc.run, rc._W.clear
    raise SystemExit(name)


def key(job):
    return json.dumps(job, default=str)


def norm(r):
    return json.dumps(r, sort_keys=True, default=str)


if __name__ == "__main__":
    name = sys.argv[1]
    jobs, fn, clear = harness(name)
    if name == "kick":            # the kick harness caches one sim per policy: warm runs go policy by policy
        orders = [jobs, [j for p in ("witcheer", "v3 right") for j in reversed([j for j in jobs if j[0] == p])]]
    else:
        orders = [jobs, list(reversed(jobs))]
    fresh = {}
    for j in jobs:
        clear()
        fresh[key(j)] = norm(fn(j))
    warm = []
    for o in orders:
        clear()
        warm.append({key(j): norm(fn(j)) for j in o})
    lines = [f"R1 order-independence, {name}: {len(jobs)} episodes; fresh sim vs warm sim (two orders)"]
    bad = 0
    for j in jobs:
        k = key(j)
        ok = [warm[i][k] == fresh[k] for i in range(len(orders))]
        bad += not all(ok)
        lines.append(f"  {k}: order1 {'==' if ok[0] else '!='} fresh, order2 {'==' if ok[1] else '!='} fresh")
    lines.append(f"  RESULT: {len(jobs) - bad}/{len(jobs)} identical in both orders -> {'PASS' if bad == 0 else 'FAIL'}")
    print("\n".join(lines))
    open(os.path.join(HERE, f"R1_{name}.txt"), "w").write("\n".join(lines) + "\n")
