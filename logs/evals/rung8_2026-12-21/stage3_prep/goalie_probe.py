"""Stage 3 measure-first (2026-12-21): goalie blocking width, sideways speed, and multi-duck compute.
Frozen VelStand 4250 (neck clip), CPU MuJoCo + BAM, ball drag 0.03 m/s^2, ground truth. Measurement only, no supervisor.

block   one duck stands (2 s at zero twist) at the origin; a ball is rolled at it from 0.6 m with lateral offset y
        (-150..+150 mm, 5 mm steps) at 0.2 / 0.4 m/s; facing the shot (yaw 0) and side-on (yaw 90 deg).
        PASSED = the ball crosses 0.15 m behind the duck's trunk; blocked otherwise. Blocking width = span of blocked y.
side    VelStand sideways twist vy = +-0.10 .. 0.30 m/s from a stand (10 episodes each, decorrelated): achieved vy,
        falls, time to the first 50 mm / 100 mm of sideways travel (the goalie's reaction distance).
compute wall time per 50 Hz control step for worlds of 2, 4 and 6 ducks (one process), i.e. real-time factor.
"""
import contextlib, io, json, math, multiprocessing as mp, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path[:0] = [os.path.join(REPO, "scripts"), os.path.join(REPO, "logs/evals/hack8_sprint_2026-12-18")]
_W = {}
START = 0.30                   # ball start, m in front of the trunk (0.6 m: slow balls stopped short, first run)


def world(n):
    if n not in _W:
        import duo_world as dw, play as pl
        if not getattr(dw, "_probe_mem", False):        # probe only: the clones are built stacked at the origin, and with
            _orig = dw.build_spec                        # 6 of them that overflows MuJoCo's default arena while building
            def build_spec(*a, **k):
                sp = _orig(*a, **k)
                sp.memory = 256 * 1024 * 1024
                return sp
            dw.build_spec, dw._probe_mem = build_spec, True
        with contextlib.redirect_stdout(io.StringIO()):
            w = dw.DuoWorld(n)
        _W[n] = (w, pl.BallDrag(w, 0.03))
    return _W[n]


def block(job):
    yaw_deg, v, y = job
    w, drag = world(1)
    b = w.bodies[0]
    w.reset_clock()
    b.policy.ort_session = b.policy.walking_session
    b.reset(0.0, 0.0, math.radians(yaw_deg))
    w.place_ball(1.5, 1.5)
    b.set_twist((0.0, 0.0, 0.0))
    while w.t < 2.0:
        drag.apply(); w.step()
    (x0, y0, _), _, _ = b.pose()
    w.place_ball(x0 + START, y0 + y, -v, 0.0)
    touched, crossed, t0 = False, False, w.t
    while w.t - t0 < 6.0:
        drag.apply(); w.step()
        bx, bv = w.ball()
        for c in range(w.data.ncon):
            g = {int(w.data.contact[c].geom1), int(w.data.contact[c].geom2)}
            if w.ball_geom in g and g & b.geoms:
                touched = True
        crossed = crossed or bx[0] < x0
        if bx[0] < x0 - 0.10 or (np.linalg.norm(bv) < 0.005 and w.t - t0 > 0.5):
            break
    _, tilt, _ = b.pose()
    out = "BLOCKED" if touched else "passed" if crossed else "stopped_short"
    return {"yaw": yaw_deg, "v": v, "y": y, "outcome": out, "duck_tilt": round(tilt, 1)}


def side(job):
    vy, ep = job
    import admission2 as a2
    sim, acts, rng, ok = a2._episode(910_001 * ep + 7, "vel")
    if not ok:
        return {"vy": vy, "ep": ep, "fell": True}
    (x0, y0, yaw0), _, _ = sim.pose()
    n = np.array([-math.sin(yaw0), math.cos(yaw0)])
    sim.set_twist((0.0, vy, 0.0))
    t0, t50, t100, d, fell = sim.t, None, None, 0.0, False
    while sim.t - t0 < 4.0:
        sim.step()
        if a2._fallen(sim):
            fell = True; break
        d = float((np.array(sim.pose()[0][:2]) - [x0, y0]) @ n) * math.copysign(1, vy)
        if t50 is None and d >= 0.05: t50 = sim.t - t0
        if t100 is None and d >= 0.10: t100 = sim.t - t0
    return {"vy": vy, "ep": ep, "fell": fell, "t50": t50, "t100": t100, "vy_ach": round(d / 4.0, 3) if not fell else None}


def compute(n):
    w, drag = world(n)
    for i, b in enumerate(w.bodies):
        b.reset(-1.0 + 0.8 * (i % 3), -0.6 + 1.2 * (i // 3), 0.0)
    for _ in range(50): drag.apply(); w.step()
    t = time.perf_counter()
    for _ in range(500): drag.apply(); w.step()
    dt = (time.perf_counter() - t) / 500
    return {"n": n, "ms_per_step": round(dt * 1000, 2), "real_time_factor": round(0.02 / dt, 2)}


if __name__ == "__main__":
    ys = [round(-0.15 + 0.005 * k, 3) for k in range(61)]
    with ProcessPoolExecutor(16, mp_context=mp.get_context("spawn")) as ex:
        B = list(ex.map(block, [(yd, v, y) for yd in (0, 90) for v in (0.15, 0.30, 0.45) for y in ys], chunksize=4))
        if os.environ.get("BLOCK_ONLY"):
            L = ["BLOCKING (ball rolled from 0.30 m at a duck standing 2 s; offset of the ball centre, 5 mm steps; B = touched the duck, "
                 "p = passed its line untouched, . = stopped short)"]
            for yd in (0, 90):
                for v in (0.15, 0.30, 0.45):
                    q = sorted([r for r in B if r["yaw"] == yd and r["v"] == v], key=lambda r: r["y"])
                    t = [r["y"] for r in q if r["outcome"] == "BLOCKED"]
                    L.append(f"  {'facing' if yd == 0 else 'side-on'} {v:.2f} m/s: {''.join({'BLOCKED': 'B', 'passed': 'p'}.get(r['outcome'], '.') for r in q)}  "
                             f"blocked {min(t) * 1000:+.0f}..{max(t) * 1000:+.0f} mm = {(max(t) - min(t)) * 1000 + 5:.0f} mm; knocked over {sum(r['duck_tilt'] > 35 for r in q)}"
                             if t else f"  {yd} {v}: none blocked")
            print("\n".join(L)); open(os.path.join(HERE, "BLOCKING.txt"), "w").write("\n".join(L) + "\n")
            json.dump(B, open(os.path.join(HERE, "blocking.json"), "w")); sys.exit(0)
        S = list(ex.map(side, [(vy, e) for vy in (0.10, -0.10, 0.15, -0.15, 0.20, -0.20, 0.30, -0.30) for e in range(10)], chunksize=2))
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as ex:
        C = list(ex.map(compute, (2, 4, 6)))
    L = ["Stage 3 measure-first probe (frozen VelStand 4250 + neck clip, CPU MuJoCo + BAM, ball drag 0.03)", "",
         "BLOCKING: see BLOCKING.txt (run with BLOCK_ONLY=1); B = touched the duck, p = passed untouched, . = stopped short"]
    for yd in (0, 90):
        for v in (0.15, 0.30, 0.45):
            q = sorted([r for r in B if r["yaw"] == yd and r["v"] == v], key=lambda r: r["y"])
            L.append(f"  {'facing' if yd == 0 else 'side-on'} {v:.2f} m/s: " + "".join({"BLOCKED": "B", "passed": "p"}.get(r["outcome"], ".") for r in q))
    L += ["", "SIDEWAYS (VelStand vy from a stand, 10 episodes each, 4 s)"]
    for vy in (0.10, -0.10, 0.15, -0.15, 0.20, -0.20, 0.30, -0.30):
        q = [r for r in S if r["vy"] == vy]
        ok = [r for r in q if not r["fell"]]
        med = lambda k: np.median([r[k] for r in ok if r[k] is not None]) if any(r[k] is not None for r in ok) else float("nan")
        L.append(f"  vy {vy:+.2f}: falls {sum(r['fell'] for r in q)}/10; achieved {med('vy_ach'):.3f} m/s; first 50 mm in {med('t50'):.2f} s, "
                 f"first 100 mm in {med('t100'):.2f} s (reached 100 mm {sum(r['t100'] is not None for r in ok)}/{len(ok)})")
    L += ["", "COMPUTE (one process, 500 control steps)"] + [f"  {c['n']} ducks: {c['ms_per_step']} ms per 20 ms step = {c['real_time_factor']}x real time" for c in C]
    print("\n".join(L))
    open(os.path.join(HERE, "GOALIE_PROBE.txt"), "w").write("\n".join(L) + "\n")
    json.dump({"block": B, "side": S, "compute": C}, open(os.path.join(HERE, "goalie_probe.json"), "w"))
