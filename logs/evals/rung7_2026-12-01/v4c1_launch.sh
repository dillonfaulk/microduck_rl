#!/bin/bash
# Rung 7 v4 CHUNK 1 (Dillon 2026-12-04): MICRODUCK_RUNG7=4 (v2 + heading hold) from VelStand headjamB 4250,
# +1000 its @2048 envs GPU0, save every 125. Watcher, per saved checkpoint:
#   terrain_battery (20/row, decorrelated starts) -> v4c1/model_N/
#   heading_probe   (CPU sim, 40 decorrelated eps/speed)    -> v4c1/model_N_heading.{txt,json}
#   warp_straight   (training sim, 200 reps ~80 upright)    -> v4c1/model_N_warp.txt
# "Turns" = |median straight-walk yaw| > 0.05 rad/s (~17 deg / 6 s; 4250 <= 0.021) at 0.2 or 0.3 m/s in
# EITHER sim. STOP RULE: turns at two saves in a row -> training killed by PID.
cd ~/microduck_rl
O=logs/evals/rung7_2026-12-01/v4c1; mkdir -p $O
CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 MICRODUCK_RUNG7=4 setsid nohup env -u PYTHONPATH uv run train Mjlab-VelStand-Rough-MicroDuck \
  --env.scene.num-envs 2048 --agent.max-iterations 1000 --agent.save-interval 125 --agent.logger tensorboard --video True \
  --agent.run-name rung7v4_c1 --agent.resume True --agent.load-run 2026-11-22_19-47-54_headjamB --agent.load-checkpoint model_4250.pt \
  > logs/training/velstand/rung7v4_c1.log 2>&1 &
PID=$!
echo "train PID $PID $(date)"
sleep 60
R=$(ls -td logs/rsl_rl/velstand/*_rung7v4_c1 | head -1); echo "run $R"
done_its=""; strikes=0
check() {
  local it=$1
  onnx=$(MICRODUCK_RUNG7=4 MICRODUCK_HEADJAM=1 EXPORT_TASK=Mjlab-VelStand-Rough-MicroDuck bash logs/tools/export_ckpt.sh $R $it) || { echo "export $it failed"; return; }
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/terrain_battery.py $onnx --episodes 20 --out $O/model_$it > $O/model_$it.log 2>&1
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python logs/evals/rung7_2026-12-01/heading_probe.py m=$onnx --n 40 \
    --out $O/model_${it}_heading.txt --json $O/model_${it}_heading.json > /dev/null 2>&1
  CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 env -u PYTHONPATH uv run python logs/evals/rung7_2026-12-01/warp_straight.py $R/model_$it.pt 200 \
    > $O/model_${it}_warp.txt 2>&1
  line=$(python3 - $O/model_$it/terrain.json $O/model_${it}_heading.json $O/model_${it}_warp.txt <<'PY'
import json, re, sys, numpy as np
r = json.load(open(sys.argv[1]))
c = lambda k, h=None: sum(e["crossed"] for e in r if e["kind"] == k and (h is None or e["h_mm"] == h))
f = [e for e in r if e["fell_t"] is not None]
cpu = json.load(open(sys.argv[2]))["m"]
warp = [float(m.group(1)) for m in re.finditer(r"^\(\+0\.[23]0, \+0\.00, \+0\.00\)\s+\([^,]+, [^,]+, ([+-][0-9.]+)\)", open(sys.argv[3]).read(), re.M)]
yaws = list(cpu.values()) + warp
turns = int(len(warp) < 2 or max(abs(y) for y in yaws) > 0.05)
v = np.median([e["v_ach"] for e in r if e["kind"] == "flat" and e["vx"] == 0.2])
print(f"{turns} up {c('up',10)}/{c('up',15)}/{c('up',20)} down {c('down')} field {c('field')} falls {len(f)} gotup {sum(e['got_up_t'] is not None for e in f)} "
      f"yaw cpu {cpu['0.2']:+.3f}/{cpu['0.3']:+.3f} train {'/'.join(f'{w:+.3f}' for w in warp)} flat_v {v:.3f}")
PY
)
  t=${line%% *}
  echo "model_$it: ${line#* } turns=$t $(grep '=>' $O/model_$it/TERRAIN.txt)"
  if [ "$t" = "1" ]; then strikes=$((strikes+1)); else strikes=0; fi
  if [ $strikes -ge 2 ] && kill -0 $PID 2>/dev/null; then echo "STOP RULE hit at model_$it -> killing training PID $PID"; kill $PID; fi
}
while true; do
  for f in $(ls $R 2>/dev/null | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n); do
    [ $f -le 4250 ] && continue
    case " $done_its " in *" $f "*) continue;; esac
    if kill -0 $PID 2>/dev/null; then
      latest=$(ls $R | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1)
      [ $f = $latest ] && sleep 20
    fi
    done_its="$done_its $f"; check $f
  done
  kill -0 $PID 2>/dev/null || { left=$(ls $R | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | awk -v d="$done_its" 'BEGIN{split(d,a," ");for(i in a)s[a[i]]=1}$1>4250&&!s[$1]'); [ -z "$left" ] && break; }
  sleep 30
done
echo "train exit $(date)"; echo ALL_DONE
