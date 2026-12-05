#!/bin/bash
# Rung 7 terrain-type isolation smokes (Dillon 2026-12-05, option 1). v5 + flat control: rough terrain itself
# drives the straight-walk turn. Each smoke = v5 settings (MICRODUCK_RUNG7=5) on flat (20 %) + ONE rough type
# (MICRODUCK_RUNG7_ONLY=stairs|grid|slope), 250 its from headjamB 4250, save every 125, sequential on GPU0.
# Per checkpoint: terrain_battery, CPU heading_probe, training-sim warp_straight (ckpt_line.py summary).
# Compare: v5 (all types) turns both sims; flat control straight. RUN ONLY AFTER the driver reboot + checks.
cd ~/microduck_rl
run_one() {   # $1 = name, $2.. = env assignments
  local name=$1; shift
  local O=logs/evals/rung7_2026-12-01/${name}_smoke; mkdir -p $O
  ( while sleep 5; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 0; done ) > $O/mem.log 2>&1 &
  local MEM=$!
  env CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 "$@" env -u PYTHONPATH uv run train Mjlab-VelStand-Rough-MicroDuck \
    --env.scene.num-envs 2048 --agent.max-iterations 250 --agent.save-interval 125 --agent.logger tensorboard \
    --agent.run-name rung7${name}_smoke --agent.resume True --agent.load-run 2026-11-22_19-47-54_headjamB \
    --agent.load-checkpoint model_4250.pt > logs/training/velstand/rung7${name}_smoke.log 2>&1
  echo "$name train exit $? $(date)"; kill $MEM
  echo "$name peak MiB: $(sort -t, -k2 -n $O/mem.log | tail -1)"
  local R=$(ls -td logs/rsl_rl/velstand/*_rung7${name}_smoke | head -1)
  for IT in $(ls $R | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | awk '$1>4250'); do
    onnx=$(env MICRODUCK_HEADJAM=1 "$@" EXPORT_TASK=Mjlab-VelStand-Rough-MicroDuck bash logs/tools/export_ckpt.sh $R $IT) || { echo "export $IT failed"; continue; }
    env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/terrain_battery.py $onnx --episodes 20 --out $O/model_$IT > $O/model_$IT.log 2>&1
    env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python logs/evals/rung7_2026-12-01/heading_probe.py m=$onnx --n 40 \
      --out $O/model_${IT}_heading.txt --json $O/model_${IT}_heading.json > /dev/null 2>&1
    CUDA_VISIBLE_DEVICES=0 MICRODUCK_HEADJAM=1 env -u PYTHONPATH uv run python logs/evals/rung7_2026-12-01/warp_straight.py $R/model_$IT.pt 200 \
      > $O/model_${IT}_warp.txt 2>&1
    echo "$name model_$IT: $(python3 logs/evals/rung7_2026-12-01/ckpt_line.py $O/model_$IT/terrain.json $O/model_${IT}_heading.json $O/model_${IT}_warp.txt) $(grep '=>' $O/model_$IT/TERRAIN.txt)"
  done
}
run_one stairs MICRODUCK_RUNG7=5 MICRODUCK_RUNG7_ONLY=stairs
run_one grid MICRODUCK_RUNG7=5 MICRODUCK_RUNG7_ONLY=grid
run_one slope MICRODUCK_RUNG7=5 MICRODUCK_RUNG7_ONLY=slope
echo ALL_DONE
