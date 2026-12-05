"""Rung 7 terrain battery (2026-12-01): VelStand on single steps and a bumpy field, CPU MuJoCo + BAM.

Run from the microduck_rl repo root (needs MICRODUCK_NECK_CLIP=1 for headjam-family policies; the
infer_policy auto-clip also fires when the ONNX name contains 'headjam'):
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/terrain_battery.py <velstand.onnx> \
      [--episodes 50] [--heights 10,15,20] [--vx 0.2,0.3] [--gyro-bias both] [--out DIR]

Every episode: stand 1.5 s, walk straight (wz = 0) for 6 s, stop and stand 1 s. Rows:
  up H    a full-width step face 0.20 m ahead (training solver, 1-step delay)
  down H  start on a platform of height H that ends 0.20 m ahead
  field   0.45 m cells of random height 0-10 mm over the whole walk (seeded per episode)
Per episode: crossed (trunk past the edge + 0.25 m, both feet on the far level, upright), fall
(tilt > 45 deg or trunk < 0.06 m above the local level; trunk/head/arm contact with the terrain is
caught by the same rule), got up after a fall (VelStand, zero twist, within 8 s: tilt < 25 and
trunk > 0.09 above the local level held 1 s), toe stubs (foot on the step's face), peak spin
(non-fall episodes, bar 10.7), heading change at the end of the walk, legs off HOME 1 s after the
stop, achieved walking speed (field row vs flat).
Gyro bias (the drift model's +-0.03 rad/s per axis) ON / OFF are separate rows.
The stage-1 bars (A2A microduck-rung7-stage1-run-plan-2026-12-01.md) are printed as PASS / FAIL.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from hop_battery import LEG_JOINTS  # noqa: E402
ROBOT_DIR = os.path.join(REPO, "src/mjlab_microduck/robot/microduck")
EDGE_X = 0.20
FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")
WALK_S, STOP_S, STAND_S, GETUP_S = 6.0, 1.0, 1.5, 8.0
STAND_RANGE, JOINT_NOISE = (1.0, 3.0), 0.03        # decorrelated starts (STAND_S kept for the header)
BARS_UP = {10: 49, 15: 47, 20: 45}                 # of 50, scaled to --episodes


def _scene_xml(kind, h, seed):
    src = open(os.path.join(ROBOT_DIR, "scene_allcollisions.xml")).read()
    geoms = []
    if kind == "up":
        geoms.append(f'<geom name="step" type="box" size="1.5 2.0 {h / 2}" pos="{EDGE_X + 1.5} 0 {h / 2}" rgba="0.8 0.6 0.3 1"/>')
    elif kind == "down":
        geoms.append(f'<geom name="step" type="box" size="1.5 2.0 {h / 2}" pos="{EDGE_X - 1.5} 0 {h / 2}" rgba="0.8 0.6 0.3 1"/>')
    elif kind == "field":
        rng = np.random.default_rng(seed)
        cell = 0.45
        for i, x in enumerate(np.arange(-0.9, 2.2, cell)):
            for j, y in enumerate(np.arange(-1.35, 1.36, cell)):
                hz = float(rng.uniform(0.0, 0.010))
                if hz > 1e-4:
                    geoms.append(f'<geom name="cell_{i}_{j}" type="box" size="{cell / 2} {cell / 2} {hz / 2}" '
                                 f'pos="{x:.3f} {y:.3f} {hz / 2:.4f}" rgba="0.7 0.6 0.4 1"/>')
    tag = 'type="plane" material="groundplane" />'
    return src.replace(tag, tag + "".join(geoms))


def _scene_path(kind, h, seed):
    path = os.path.join(ROBOT_DIR, f"_tb_{os.getpid()}_{kind}_{int(round(h * 1000))}_{seed}.xml")
    open(path, "w").write(_scene_xml(kind, h, seed))
    return path


def _level(kind, h, x):
    """Local ground level under trunk x (the scenes are known; field cells <= 10 mm count as 0)."""
    if kind == "up":
        return h if x > EDGE_X else 0.0
    if kind == "down":
        return h if x < EDGE_X else 0.0
    return 0.0


_CACHE = {}


def _sim(onnx, kind, h, seed):
    import contextlib, io
    key = (onnx, kind, h, seed if kind == "field" else 0)
    if _CACHE.get("key") != key:
        path = _scene_path(kind, h, key[3])
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                import goto_point as gp
                sim = gp.DuckSim(onnx, scene=path)
        finally:
            os.remove(path)
        _CACHE.update(key=key, sim=sim, raw=sim.policy.get_base_ang_vel)
    return _CACHE["sim"], _CACHE["raw"]


def run(job):
    onnx, kind, h_mm, vx, bias_on, ep = job
    import mujoco as mj
    h = h_mm / 1000.0
    seed = 7919 * ep + 31 * h_mm + int(vx * 100) + (5000 if bias_on else 0) + {"up": 0, "down": 1, "field": 2, "flat": 3}[kind]
    rng = np.random.default_rng(seed)
    sim, raw = _sim(onnx, kind, h, seed)
    m = sim.model
    p = sim.policy
    bias = rng.uniform(-0.03, 0.03, 3).astype(np.float32) if bias_on else np.zeros(3, np.float32)
    p.get_base_ang_vel = lambda: raw() + bias
    feet = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, g) for g in FOOT_GEOMS}
    step = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "step")
    sites = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, s) for s in ("left_foot", "right_foot")]

    # DECORRELATED starts (2026-12-04): the sim is deterministic, so +-5 deg / 5 cm alone made a row's
    # episodes ~one rollout repeated. Every episode also gets joint start noise N(0, 0.03 rad) and a random
    # stand time (gait phase at the walk command); flat rows walk in a random direction.
    yaw0 = math.radians(rng.uniform(-180, 180) if kind == "flat" else rng.uniform(-5, 5))   # field patch lies along +x
    sim.reset(rng.uniform(-0.05, 0.0), 0.0, yaw0)
    for q in p.joint_qpos_indices:
        sim.data.qpos[q] += rng.normal(0.0, JOINT_NOISE)
    stand_s = rng.uniform(*STAND_RANGE)
    if kind == "down":
        sim.data.qpos[sim.qa + 2] += h
    elif kind == "field":
        sim.data.qpos[sim.qa + 2] += 0.010
    mj.mj_forward(m, sim.data)
    sim.set_twist((0.0, 0.0, 0.0))
    while sim.t < stand_s - 1e-9:
        sim.step()
    (x_s, y_s, yaw_s), _, _ = sim.pose()
    sim.set_twist((vx, 0.0, 0.0))
    t0 = sim.t
    stubs, spin, fell, got_up = 0, 0.0, None, None
    while sim.t - t0 < WALK_S - 1e-9:
        sim.step()
        d = sim.data
        if step >= 0:
            for c in range(d.ncon):
                con = d.contact[c]
                if step in (con.geom1, con.geom2) and ({con.geom1, con.geom2} & feet) and abs(con.frame[0]) > 0.7:
                    stubs += 1
        spin = max(spin, float(np.linalg.norm(d.qvel[sim.va + 3:sim.va + 6])))
        (x, y, _), tilt, z = sim.pose()
        if tilt > 45 or z - _level(kind, h, x) < 0.06:
            fell = round(sim.t - t0, 2)
            break
    (x_w, y_w, yaw_w), _, _ = sim.pose()
    walk_t = sim.t - t0
    v_ach = math.hypot(x_w - x_s, y_w - y_s) / max(walk_t, 1e-6)
    dyaw = math.degrees((yaw_w - yaw_s + math.pi) % (2 * math.pi) - math.pi)
    sim.set_twist((0.0, 0.0, 0.0))
    if fell is None:
        while sim.t - t0 < WALK_S + STOP_S - 1e-9:
            sim.step()
        q = np.array([sim.data.qpos[j] for j in p.joint_qpos_indices]) - p.default_pose
        leg_dev = round(math.degrees(float(np.abs(q[LEG_JOINTS]).max())), 1)
    else:
        leg_dev, run_up, t = None, 0, 0.0
        while t < GETUP_S:
            sim.step()
            t += 0.02
            (x, y, _), tilt, z = sim.pose()
            run_up = run_up + 1 if (tilt < 25 and z - _level(kind, h, x) > 0.09) else 0
            if run_up >= 50:
                got_up = round(t, 2)
                break
    (x, _, _), tilt, _ = sim.pose()
    fx = [float(sim.data.site_xpos[s][0]) for s in sites]
    if kind in ("up", "down"):
        crossed = fell is None and x > EDGE_X + 0.25 and all(f > EDGE_X + 0.02 for f in fx) and tilt < 25
    else:
        crossed = fell is None and tilt < 25
    return {"kind": kind, "h_mm": h_mm, "vx": vx, "bias": bias_on, "ep": ep, "crossed": bool(crossed),
            "fell_t": fell, "got_up_t": got_up, "stub_ticks": stubs, "spin_peak": round(spin, 2),
            "dyaw_deg": round(dyaw, 1), "leg_dev_deg": leg_dev, "v_ach": round(v_ach, 3)}


def run_jobs(jobs, workers, job_timeout=180.0, retries=2):
    """Run every job in fresh spawn-context worker processes; a worker that dies or hangs only costs its
    jobs a retry in a new pool. (2026-12-02: forked workers deadlocked -- 49 min at 0 % CPU; with spawn,
    one run still hung and one hit a garbled foot_right mesh parse at worker start-up, file hash stable.
    multiprocessing.Pool waits forever on a dead worker; ProcessPoolExecutor reports it.)"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_EXCEPTION
    from concurrent.futures.process import BrokenProcessPool
    results, todo = {}, list(range(len(jobs)))
    for attempt in range(retries + 1):
        if not todo:
            break
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
        futs = {ex.submit(run, jobs[i]): i for i in todo}
        deadline = job_timeout * (len(todo) / max(workers, 1) + 2)
        done, pending = wait(futs, timeout=deadline)
        failed = []
        for f in done:
            try:
                results[futs[f]] = f.result()
            except (BrokenProcessPool, Exception) as e:   # noqa: B014
                failed.append((futs[f], repr(e)[:120]))
        for f in pending:
            failed.append((futs[f], "timeout"))
        for proc in list(getattr(ex, "_processes", {}).values()):   # don't wait on a hung worker
            proc.kill()
        ex.shutdown(wait=False, cancel_futures=True)
        todo = sorted(i for i, _ in failed)
        if todo:
            print(f"[terrain_battery] attempt {attempt + 1}: {len(todo)} jobs failed "
                  f"(e.g. {failed[0][1]}); retrying in a fresh pool", flush=True)
    if todo:
        raise RuntimeError(f"{len(todo)} jobs failed after {retries + 1} attempts")
    return [results[i] for i in range(len(jobs))]


def summarize(rows, n):
    L = []
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    p90 = lambda v: float(np.percentile(v, 90)) if len(v) else float("nan")
    flat_v = {(r["vx"], r["bias"]): [] for r in rows}
    flat_dy = {(r["vx"], r["bias"]): [] for r in rows}
    for r in rows:
        if r["kind"] == "flat" and r["fell_t"] is None:
            flat_v[(r["vx"], r["bias"])].append(r["v_ach"])
            flat_dy[(r["vx"], r["bias"])].append(abs(r["dyaw_deg"]))
    hdr = f"{'row':16s} {'vx':>4s} {'bias':>4s} {'crossed':>8s} {'falls':>5s} {'up/fell':>7s} {'stubs':>5s} {'spin max':>8s} {'|dyaw| med/p90':>14s} {'legs max':>8s} {'v ach':>6s}"
    L.append(hdr)
    groups = sorted({(r["kind"], r["h_mm"], r["vx"], r["bias"]) for r in rows},
                    key=lambda k: (["flat", "up", "down", "field"].index(k[0]), k[1], k[2], k[3]))
    verdict = []
    for kind, h, vx, b in groups:
        x = [r for r in rows if (r["kind"], r["h_mm"], r["vx"], r["bias"]) == (kind, h, vx, b)]
        ok = [r for r in x if r["fell_t"] is None]
        fl = [r for r in x if r["fell_t"] is not None]
        dy = [abs(r["dyaw_deg"]) for r in ok]
        legs = [r["leg_dev_deg"] for r in ok]
        spin = max([r["spin_peak"] for r in ok], default=0.0)
        v = med([r["v_ach"] for r in ok])
        name = kind if kind in ("flat", "field") else f"{kind} {h} mm"
        L.append(f"{name:16s} {vx:>4.2f} {'on' if b else 'off':>4s} {sum(r['crossed'] for r in x):>4d}/{len(x):<3d} "
                 f"{len(fl):>5d} {sum(r['got_up_t'] is not None for r in fl):>3d}/{len(fl):<3d} "
                 f"{med([r['stub_ticks'] for r in x]):>5.0f} {spin:>8.1f} {med(dy):>6.1f}/{p90(dy):<6.1f} "
                 f"{max(legs, default=float('nan')):>8.1f} {v:>6.3f}")
        # bars
        k = len(x) / 50.0
        if kind == "up" and h in BARS_UP:
            verdict.append((f"1 up {h} mm vx {vx} bias {b}: crossed >= {math.ceil(BARS_UP[h] * k)}", sum(r["crossed"] for r in x) >= math.ceil(BARS_UP[h] * k)))
        if kind == "down" and h in BARS_UP:
            verdict.append((f"2 down {h} mm vx {vx} bias {b}: crossed >= {math.ceil(49 * k)}", sum(r["crossed"] for r in x) >= math.ceil(49 * k)))
        if kind == "field":
            fv = med(flat_v.get((vx, b), []))
            verdict.append((f"3 field vx {vx} bias {b}: >= {math.ceil(49 * k)} and speed within 15% of flat ({v:.3f} vs {fv:.3f})",
                            sum(r["crossed"] for r in x) >= math.ceil(49 * k) and abs(v - fv) <= 0.15 * fv))
        if kind != "flat":
            verdict.append((f"4 {name} vx {vx} bias {b}: every fall got up ({sum(r['got_up_t'] is not None for r in fl)}/{len(fl)})",
                            all(r["got_up_t"] is not None for r in fl)))
            verdict.append((f"5 {name} vx {vx} bias {b}: spin <= 10.7 ({spin:.1f})", spin <= 10.7))
            # heading: RELATIVE to the same policy on flat at the same speed/bias (4250 already drifts
            # ~11 deg in 6 s on flat at 0.3 m/s with wz = 0, so an absolute bar measured the gait, not the step)
            fm, fp = med(flat_dy.get((vx, b), [])), p90(flat_dy.get((vx, b), []))
            verdict.append((f"6 {name} vx {vx} bias {b}: |dyaw| med <= flat+5, p90 <= flat+10 ({med(dy):.1f}/{p90(dy):.1f} vs flat {fm:.1f}/{fp:.1f})",
                            (med(dy) <= fm + 5 and p90(dy) <= fp + 10) if dy else False))
            verdict.append((f"8 {name} vx {vx} bias {b}: legs <= 10 deg off HOME ({max(legs, default=float('nan')):.1f})",
                            bool(legs) and max(legs) <= 10))
    L.append("")
    L.append("STAGE-1 BARS (1-6, 8; bar 7 = non-foot contact is the fall rule; 9-11 run separately)")
    for txt, ok in verdict:
        L.append(f"  {'PASS' if ok else 'FAIL'}  {txt}")
    L.append(f"  => {sum(ok for _, ok in verdict)}/{len(verdict)} pass")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--heights", default="10,15,20")
    ap.add_argument("--vx", default="0.2,0.3")
    ap.add_argument("--gyro-bias", choices=("on", "off", "both"), default="both")
    ap.add_argument("--rows", default="flat,up,down,field")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    onnx = os.path.abspath(a.onnx)
    Hs = [int(v) for v in a.heights.split(",")]
    vxs = [float(v) for v in a.vx.split(",")]
    biases = {"on": [True], "off": [False], "both": [False, True]}[a.gyro_bias]
    kinds = a.rows.split(",")
    jobs = []
    for b in biases:
        for vx in vxs:
            for kind in kinds:
                for h in (Hs if kind in ("up", "down") else [0]):
                    jobs += [(onnx, kind, h, vx, b, ep) for ep in range(a.episodes)]
    rows = run_jobs(jobs, a.workers)
    lines = [f"Rung 7 terrain battery: {a.onnx}", f"  {a.episodes} episodes per row; decorrelated starts (joint noise {JOINT_NOISE} rad, stand {STAND_RANGE[0]}-{STAND_RANGE[1]} s, flat rows random heading); stand-then walk {WALK_S} s (wz 0), stop {STOP_S} s; "
             f"edge {EDGE_X} m ahead; CPU MuJoCo + BAM, 1-step delay", ""] + summarize(rows, a.episodes)
    print("\n".join(lines))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "TERRAIN.txt"), "w").write("\n".join(lines) + "\n")
        json.dump(rows, open(os.path.join(a.out, "terrain.json"), "w"), indent=1)
