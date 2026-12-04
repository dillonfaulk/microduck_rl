#!/bin/bash
# Rung 7 v2 CHUNK 1 (Dillon 2026-12-04, option 1): MICRODUCK_RUNG7=2 from VelStand headjamB 4250, +1000 its
# @2048 envs on GPU0. Watcher: battery (20/row) on every saved checkpoint (4500/4750/5000/final) as it lands.
# STOP RULE: flat heading drift median > 20 deg OR flat speed @0.2 < 0.17 m/s at TWO checkpoints in a row
# -> training killed by PID.
cd ~/microduck_rl
O=logs/evals/rung7_2026-12-01/v2c1; mkdir -p $O
CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 MICRODUCK_RUNG7=2 setsid nohup env -u PYTHONPATH uv run train Mjlab-VelStand-Rough-MicroDuck \
  --env.scene.num-envs 2048 --agent.max-iterations 1000 --agent.logger tensorboard --video True --agent.run-name rung7v2_c1 \
  --agent.resume True --agent.load-run 2026-11-22_19-47-54_headjamB --agent.load-checkpoint model_4250.pt \
  > logs/training/velstand/rung7v2_c1.log 2>&1 &
PID=$!
echo "train PID $PID $(date)"
sleep 60
R=$(ls -td logs/rsl_rl/velstand/*_rung7v2_c1 | head -1); echo "run $R"
done_its=""; strikes=0
check() {   # $1 = iteration
  local it=$1
  onnx=$(MICRODUCK_RUNG7=2 MICRODUCK_HEADJAM=1 EXPORT_TASK=Mjlab-VelStand-Rough-MicroDuck bash logs/tools/export_ckpt.sh $R $it) || { echo "export $it failed"; return; }
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/terrain_battery.py $onnx --episodes 20 --out $O/model_$it > $O/model_$it.log 2>&1
  line=$(python3 - "$O/model_$it/terrain.json" <<'PY'
import json, sys, numpy as np
r = json.load(open(sys.argv[1]))
c = lambda k, h=None: sum(e["crossed"] for e in r if e["kind"] == k and (h is None or e["h_mm"] == h))
dy = np.median([abs(e["dyaw_deg"]) for e in r if e["kind"] == "flat" and e["fell_t"] is None])
v = np.median([e["v_ach"] for e in r if e["kind"] == "flat" and e["vx"] == 0.2])
f = [e for e in r if e["fell_t"] is not None]
bad = int(dy > 20 or v < 0.17)
print(f"{bad} up {c('up',10)}/{c('up',15)}/{c('up',20)} down {c('down')} field {c('field')} falls {len(f)} gotup {sum(e['got_up_t'] is not None for e in f)} flat_dyaw {dy:.1f} flat_v {v:.3f}")
PY
)
  bad=${line%% *}
  echo "model_$it: ${line#* } $(grep '=>' $O/model_$it/TERRAIN.txt)"
  if [ "$bad" = "1" ]; then strikes=$((strikes+1)); else strikes=0; fi
  if [ $strikes -ge 2 ] && kill -0 $PID 2>/dev/null; then echo "STOP RULE hit at model_$it -> killing training PID $PID"; kill $PID; fi
}
while true; do
  for f in $(ls $R 2>/dev/null | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n); do
    [ $f -le 4250 ] && continue
    case " $done_its " in *" $f "*) continue;; esac
    if kill -0 $PID 2>/dev/null; then
      latest=$(ls $R | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1)
      [ $f = $latest ] && sleep 20    # let torch.save finish
    fi
    done_its="$done_its $f"; check $f
  done
  kill -0 $PID 2>/dev/null || { left=$(ls $R | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | awk -v d="$done_its" 'BEGIN{split(d,a," ");for(i in a)s[a[i]]=1}$1>4250&&!s[$1]'); [ -z "$left" ] && break; }
  sleep 30
done
echo "train exit $(date)"; echo ALL_DONE
