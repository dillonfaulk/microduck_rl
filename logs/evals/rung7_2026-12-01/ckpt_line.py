"""One summary line for a rung 7 checkpoint: battery JSON, CPU heading-probe JSON, training-sim warp output."""
import json, re, sys
import numpy as np
r = json.load(open(sys.argv[1]))
c = lambda k, h=None: sum(e["crossed"] for e in r if e["kind"] == k and (h is None or e["h_mm"] == h))
f = [e for e in r if e["fell_t"] is not None]
cpu = json.load(open(sys.argv[2]))["m"]
warp = [float(m.group(1)) for m in re.finditer(r"^\(\+0\.[23]0, \+0\.00, \+0\.00\)\s+\([^,]+, [^,]+, ([+-][0-9.]+)\)", open(sys.argv[3]).read(), re.M)]
turns = int(len(warp) < 2 or max(abs(y) for y in list(cpu.values()) + warp) > 0.05)
v = np.median([e["v_ach"] for e in r if e["kind"] == "flat" and e["vx"] == 0.2])
print(f"up {c('up',10)}/{c('up',15)}/{c('up',20)} down {c('down')} field {c('field')} falls {len(f)} gotup {sum(e['got_up_t'] is not None for e in f)} "
      f"yaw cpu {cpu['0.2']:+.3f}/{cpu['0.3']:+.3f} train {'/'.join(f'{w:+.3f}' for w in warp)} flat_v {v:.3f} turns={turns}")
