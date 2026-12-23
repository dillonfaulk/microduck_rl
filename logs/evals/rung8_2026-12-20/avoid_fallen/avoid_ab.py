"""Fallen-duck avoidance for the chaser, paired on/off battery (2026-12-20). Brief: n3z-jr -> Claude Code mail
"Rung 8 supervisor - chaser 0.40, sprint hot option, fallen-duck avoidance - 2026-12-20", item 3.

Both arms: chaser walk cap 0.40 (the new default), supporter 0.20, sprint off, frozen policies, GT, neck clip on.
Arm "off": no chaser avoidance. Arm "on": --avoid-fallen (AVOID_R 0.35 m keep-out, detour / step out / wait).
FRESH seeds, never used before: 400-439 for the no-push cells (cost check: the rule cannot trigger without a fall)
and 400-559 for the pushed cells (Stage 2 push pattern, chaser pushed over in 3 of 4 episodes). No tuning on them.
Dev seeds (0-39) were used only to check the rule triggers and runs.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../../scripts")))
import rung8_loose as rl  # noqa: E402
from rung8_chase_ab import ci  # noqa: E402


def go(job):
    arm, spawn, push, ep = job
    r = rl.run((ep, {"walk_cap": 0.40, "avoid_fallen": arm == "on", "freeze_spot": False, "spawn": spawn, **({} if push else {"induce": False})}))
    r.update(arm=arm, push_cell=push)
    r.pop("decisions")
    r["close_n"] = len(r.pop("close_to_chaser"))
    return r


def table(R, eps_of):
    K = {(r["arm"], r["spawn_kind"], r["push_cell"], r["ep"]): r for r in R}
    L = []
    for s in ("long", "stage2"):
        for p in (True, False):
            eps = eps_of(p)
            L += ["", f"== {'long (1.5-2.6 m)' if s == 'long' else 'short (Stage 2, 0.4-1.7 m)'}, {'pushes' if p else 'no pushes'}: {len(eps)} paired seeds"]
            for a in ("off", "on"):
                q = [K[a, s, p, e] for e in eps]
                t = [r["possession_t"] for r in q if r["possession_t"] is not None]
                ind = sum(sum(x["ev"] == "FALL" and bool(x.get("induced")) for x in r["events"]) for r in q)
                f = sum(sum(r["falls"].values()) for r in q)
                st = sum(r["role_ticks"]["support"] for r in q)
                si = sum(r["role_ticks"]["support_in_tol"] for r in q)
                av = [r["avoid"] for r in q]
                L.append(f"  avoid {a:3s}: possession {len(t)}/{len(q)} median {np.median(t):5.2f} s; strike {sum(r['strike_t'] is not None for r in q)}/{len(q)}; "
                         f"falls {ind} induced + {f - ind} NOT induced; ball out {sum(r['end'] == 'ball_out' for r in q)}; both down {sum(r['end'] == 'both_down' for r in q)}; "
                         f"timeouts {sum(r['end'] == 'timeout' for r in q)}; duck-duck contact eps {sum(r['dd_contact_ticks'] > 0 for r in q)} "
                         f"(ticks {sum(r['dd_contact_ticks'] for r in q)}); support spacing {100 * si / max(st, 1):.1f}% ({si * 0.02:.0f}/{st * 0.02:.0f} s); "
                         f"rule active in {sum(x['episodes'] for x in av)} eps: detour {sum(x['ticks_detour'] for x in av) * 0.02:.1f} s, "
                         f"step-out {sum(x['ticks_step_out'] for x in av) * 0.02:.1f} s, wait {sum(x['ticks_wait'] for x in av) * 0.02:.1f} s")
            d = np.array([K["on", s, p, e]["possession_t"] - K["off", s, p, e]["possession_t"] for e in eps
                          if K["on", s, p, e]["possession_t"] is not None and K["off", s, p, e]["possession_t"] is not None])
            lo, hi = ci(d)
            L.append(f"  PAIRED possession (on - off), n={len(d)}: median {np.median(d):+.2f} s [95% CI {lo:+.2f}, {hi:+.2f}], mean {d.mean():+.2f}; "
                     f"faster {(d < -0.05).sum()}, same {(abs(d) <= 0.05).sum()}, slower {(d > 0.05).sum()} (worst {d.max():+.2f}, best {d.min():+.2f})")
            act = [e for e in eps if K["on", s, p, e]["avoid"]["episodes"]]
            if act:
                da = np.array([K["on", s, p, e]["possession_t"] - K["off", s, p, e]["possession_t"] for e in act
                               if K["on", s, p, e]["possession_t"] is not None and K["off", s, p, e]["possession_t"] is not None])
                L.append(f"  where the rule was active ({len(act)} eps): paired median {np.median(da):+.2f} s, mean {da.mean():+.2f}")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-seeds", default="400,560")
    ap.add_argument("--clean-seeds", default="400,440")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    P, Q = [range(*map(int, x.split(","))) for x in (a.push_seeds, a.clean_seeds)]
    jobs = [(arm, s, p, e) for arm in ("off", "on") for s in ("long", "stage2") for p in (True, False) for e in (P if p else Q)]
    with ProcessPoolExecutor(16, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(go, jobs, chunksize=3))
    L = [f"Fallen-duck avoidance A/B (chaser 0.40, supporter 0.20, sprint off): pushed seeds {P.start}-{P.stop - 1}, "
         f"no-push seeds {Q.start}-{Q.stop - 1}; keep-out {rl.AVOID_R} m, kick blocked if the fallen duck is within {rl.AVOID_R} m "
         f"of the line-up or {rl.AVOID_BALL} m of the ball (chaser waits)"] + table(R, lambda p: list(P if p else Q))
    print("\n".join(L))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "AVOID_AB.txt"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.join(a.out, "avoid_ab.json"), "w"), default=str)
