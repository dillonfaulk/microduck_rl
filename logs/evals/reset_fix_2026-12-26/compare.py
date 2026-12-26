"""Reset fix R2: reported battery (pre-fix) vs the same seeds re-run with the fix. Per-episode identical / changed
counts, then the summary lines that differ. Plan: PLAN.md.

  uv run python logs/evals/reset_fix_2026-12-26/compare.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.dirname(HERE)
CASES = [
    ("Stage 1 chain 1.0 m, seeds 100-109", "rung8_2026-12-12/stage2_regression_stage1_1.0m", "R2_stage1_chain_1.0m",
     "chain.json", "CHAIN.txt", lambda r: r.get("ep", r.get("seed"))),
    ("Stage 2 scored, seeds 100-119 (Stage 2 switches)", "rung8_2026-12-12/stage2_scored_seeds100-119", "R2_stage2_seeds100-119",
     "loose.json", "LOOSE.txt", lambda r: r.get("ep", r.get("seed"))),
    ("Stage 3a, seeds 3000-3299", "rung8_2026-12-23/stage3a", "R2_stage3a", "triple_goal.json", "TRIPLE_GOAL.txt",
     lambda r: (r["dist"], r["zone"], r["seed"])),
]


def norm(r, keys=None):
    return json.dumps({k: r[k] for k in (keys or r)}, sort_keys=True, default=str)


L = []
for title, old_dir, new_dir, js, txt, k in CASES:
    old = {str(k(r)): r for r in json.load(open(os.path.join(EV, old_dir, js)))}
    new = {str(k(r)): r for r in json.load(open(os.path.join(HERE, new_dir, js)))}
    same = [e for e in old if e in new and norm(old[e], old[e].keys()) == norm(new[e], old[e].keys())]
    extra = sorted(set().union(*(set(new[e]) - set(old[e]) for e in old if e in new)))
    L += ["", f"== {title}: {len(same)}/{len(old)} episodes identical to the reported run on every field it recorded"
          + (f"  (fields added to the result since, not compared: {', '.join(extra)})" if extra else "")
          + ("" if set(old) == set(new) else f"  (KEY MISMATCH: {len(set(old) ^ set(new))})")]
    if len(same) < len(old):
        L.append("   changed: " + ", ".join(e for e in old if e not in same))
    ot = [x.rstrip() for x in open(os.path.join(EV, old_dir, txt))]
    nt = [x.rstrip() for x in open(os.path.join(HERE, new_dir, txt))]
    diff = [(a, b) for a, b in zip(ot, nt) if a != b and "s wall" not in a]
    L.append(f"   summary lines differing (wall-clock line ignored): {len(diff)} of {len(ot)}" + ("" if len(ot) == len(nt) else f"; LINE COUNT {len(ot)} -> {len(nt)}"))
    for a, b in diff:
        L += [f"   - {a.strip()}", f"   + {b.strip()}"]
print("\n".join(L))
open(os.path.join(HERE, "R2_COMPARE.txt"), "w").write("\n".join(L).lstrip() + "\n")
