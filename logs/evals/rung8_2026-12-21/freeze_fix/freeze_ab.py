"""Support-spot freeze, paired off/on battery (2026-12-21). Plan: PLAN.md (committed before this ran)."""
import argparse, json, multiprocessing as mp, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../../scripts")))
import rung8_loose as rl  # noqa: E402
from rung8_chase_ab import ci  # noqa: E402


def go(job):
    arm, spawn, push, ep = job
    r = rl.run((ep, {"freeze_spot": arm == "on", "spawn": spawn, **({} if push else {"induce": False})}))
    r.update(arm=arm, push_cell=push)
    r.pop("decisions"); r["close_n"] = len(r.pop("close_to_chaser"))
    return r


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spawn", required=True)
    ap.add_argument("--push-seeds", default="600,760")
    ap.add_argument("--clean-seeds", default="600,640")
    ap.add_argument("--tail-seeds", default=None, help="diagnostic only: pushed seeds, e.g. 552,412,490,409")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    if a.tail_seeds:
        cells = [(True, [int(x) for x in a.tail_seeds.split(",")])]
    else:
        cells = [(True, list(range(*map(int, a.push_seeds.split(","))))), (False, list(range(*map(int, a.clean_seeds.split(",")))))]
    jobs = [(arm, a.spawn, p, e) for arm in ("off", "on") for p, eps in cells for e in eps]
    with ProcessPoolExecutor(16, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(go, jobs, chunksize=2))
    K = {(r["arm"], r["push_cell"], r["ep"]): r for r in R}
    L = [f"Support-spot freeze A/B, spawn {a.spawn} (chaser 0.40, avoidance on, sprint off; FREEZE_D {rl.FREEZE_D} m)"]
    for p, eps in cells:
        L += ["", f"== {'pushes' if p else 'no pushes'}: {len(eps)} paired seeds {eps[0]}..{eps[-1]}" + (" (DIAGNOSTIC, spent seeds)" if a.tail_seeds else "")]
        for arm in ("off", "on"):
            q = [K[arm, p, e] for e in eps]
            t = [r["possession_t"] for r in q if r["possession_t"] is not None]
            ind = sum(sum(x["ev"] == "FALL" and bool(x.get("induced")) for x in r["events"]) for r in q)
            f = sum(sum(r["falls"].values()) for r in q)
            st = sum(r["role_ticks"]["support"] for r in q); si = sum(r["role_ticks"]["support_in_tol"] for r in q)
            fl = [r["lineup_flips_before_possession"] for r in q]
            rel = {}
            for r in q:
                for k, v in r["freeze"]["releases"].items():
                    rel[k] = rel.get(k, 0) + v
            L.append(f"  freeze {arm:3s}: possession {len(t)}/{len(q)}; time median {np.median(t):.2f} p90 {pct(t, 90):.2f} p95 {pct(t, 95):.2f} max {max(t):.2f} s; "
                     f"> 20 s: {sum(x > 20 for x in t)}; line-up flips: {sum(fl)} in {sum(x > 0 for x in fl)} eps; falls {ind} ind + {f - ind} not; "
                     f"ball out {sum(r['end'] == 'ball_out' for r in q)}; contact eps {sum(r['dd_contact_ticks'] > 0 for r in q)}; "
                     f"spacing {100 * si / max(st, 1):.1f}%; freezes {sum(r['freeze']['freezes'] for r in q)}, releases {rel}")
        d = np.array([K["on", p, e]["possession_t"] - K["off", p, e]["possession_t"] for e in eps
                      if K["on", p, e]["possession_t"] is not None and K["off", p, e]["possession_t"] is not None])
        lo, hi = ci(d) if len(d) > 1 else (float("nan"),) * 2
        L.append(f"  PAIRED (on - off) n={len(d)}: median {np.median(d):+.2f} s [{lo:+.2f}, {hi:+.2f}], mean {d.mean():+.2f}; faster/same/slower "
                 f"{(d < -0.05).sum()}/{(abs(d) <= 0.05).sum()}/{(d > 0.05).sum()}; TAIL: on > off + 5 s: {(d > 5).sum()}, on < off - 5 s: {(d < -5).sum()}; "
                 f"worst {d.max():+.2f}, best {d.min():+.2f}")
        if a.tail_seeds:
            L.append("  per seed (off -> on): " + ", ".join(f"{e}: {K['off', p, e]['possession_t']} -> {K['on', p, e]['possession_t']}" for e in eps))
    print("\n".join(L))
    tag = "diag_tail" if a.tail_seeds else a.spawn
    open(os.path.join(a.out, f"FREEZE_{tag}.txt"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.join(a.out, f"freeze_{tag}.json"), "w"), default=str)
